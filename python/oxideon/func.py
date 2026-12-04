"""High-level functional programming transforms for Oxideon (vmap, grad, value_and_grad, jacrev, jacfwd, hessian, functional_call)."""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import functools
import numpy as np

from .oxideon import Tensor as _Tensor
from .primitives import tensor, stack, unbind, _from_numpy, _to_np
from .primitives import _AutogradModule, _FunctionalAutograd


def _leaves(x: Any) -> List[_Tensor]:
    """The tensors inside a nested dict / list / tuple, in a fixed order (dict keys in insertion order)."""
    if isinstance(x, _Tensor):
        return [x]
    if isinstance(x, dict):
        return [t for v in x.values() for t in _leaves(v)]
    if isinstance(x, (list, tuple)):
        return [t for v in x for t in _leaves(v)]
    return []


def _rebuild(x: Any, it: Any) -> Any:
    """`x` with its tensors replaced, in `_leaves` order, by the values `it` yields."""
    if isinstance(x, _Tensor):
        return next(it)
    if isinstance(x, dict):
        return {k: _rebuild(v, it) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        items = [_rebuild(v, it) for v in x]
        return type(x)(*items) if hasattr(x, "_fields") else type(x)(items)
    return x


def vmap(
    func: Callable[..., Any],
    in_dims: Union[int, Tuple[Optional[int], ...]] = 0,
    out_dims: int = 0,
    randomness: str = "error",
    *,
    chunk_size: Optional[int] = None,
) -> Callable[..., Any]:
    """Vectorizing map that batches execution of `func` across dimension `in_dims`. Arguments may be tensors or nested
    dicts / lists / tuples of tensors (each tensor is sliced along its mapped dim), as in the reference library.
    `chunk_size` and `randomness` are accepted for compatibility (the map runs one sample at a time)."""
    @functools.wraps(func)
    def _vmapped(*args, **kwargs):
        if not args:
            return func(**kwargs)

        if isinstance(in_dims, int):
            norm_in_dims = tuple(in_dims if _leaves(a) else None for a in args)
        else:
            if len(in_dims) != len(args):
                raise ValueError(f"in_dims length ({len(in_dims)}) must match args length ({len(args)})")
            norm_in_dims = in_dims

        def axis(t, dim):
            d = dim if dim >= 0 else dim + len(t.shape)
            if d < 0 or d >= len(t.shape):
                raise ValueError(f"in_dims {dim} is out of bounds for tensor of rank {len(t.shape)}")
            return d

        batch_size = None
        for a, dim in zip(args, norm_in_dims):
            if dim is None:
                continue
            for leaf in _leaves(a):
                curr_bs = leaf.shape[axis(leaf, dim)]
                if batch_size is None:
                    batch_size = curr_bs
                elif batch_size != curr_bs:
                    raise ValueError(f"Inconsistent batch sizes across mapped arguments: expected {batch_size}, got {curr_bs}")

        if batch_size is None:
            return func(*args, **kwargs)

        def take(t, dim, i):
            slc = [slice(None)] * len(t.shape)
            slc[axis(t, dim)] = i
            return t[tuple(slc)]

        results = []
        for i in range(batch_size):
            slice_args = [a if dim is None else _rebuild(a, iter([take(t, dim, i) for t in _leaves(a)]))
                          for a, dim in zip(args, norm_in_dims)]
            results.append(func(*slice_args, **kwargs))

        first = results[0]
        if isinstance(first, (_Tensor, dict, list, tuple)) and _leaves(first):
            n = len(_leaves(first))
            cols = [[_leaves(r)[j] for r in results] for j in range(n)]
            return _rebuild(first, iter(stack(c, dim=out_dims) for c in cols))
        return results

    return _vmapped


def _differentiable_args(args: Tuple[Any, ...], arg_indices: Tuple[int, ...]) -> Tuple[List[Any], List[List[_Tensor]]]:
    """`args` with every tensor in the differentiated arguments (tensors or nested dicts / lists / tuples of them)
    made a leaf that requires grad, and the leaves per differentiated argument."""
    prepared = list(args)
    leaves_per_arg = []
    for i in arg_indices:
        leaves = [t if t.requires_grad else t.clone().detach().requires_grad_(True) for t in _leaves(args[i])]
        if not leaves:
            raise TypeError(f"grad: argument {i} holds no tensor to differentiate")
        prepared[i] = _rebuild(args[i], iter(leaves))
        leaves_per_arg.append(leaves)
    return prepared, leaves_per_arg


def _grads_like(out: Any, args: Tuple[Any, ...], arg_indices: Tuple[int, ...], leaves_per_arg: List[List[_Tensor]],
                create_graph: bool) -> List[Any]:
    """d out / d (each differentiated argument), in the argument's own structure; unused tensors get zeros."""
    flat = [t for ls in leaves_per_arg for t in ls]
    grads = list(_AutogradModule.grad(out, flat, create_graph=create_graph, allow_unused=True, materialize_grads=True))
    res, k = [], 0
    for i, ls in zip(arg_indices, leaves_per_arg):
        res.append(_rebuild(args[i], iter(grads[k:k + len(ls)])))
        k += len(ls)
    return res


def grad(
    func: Callable[..., Any],
    argnums: Union[int, Tuple[int, ...]] = 0,
    has_aux: bool = False,
    create_graph: bool = True,
) -> Callable[..., Any]:
    """Returns a function that computes the gradient of `func` w.r.t specified arguments. An argument may be a tensor
    or a nested dict / list / tuple of tensors (a parameter dict, as in `grad(lambda p: call_with_weights(m, p, x))`);
    its gradient has the same structure."""
    @functools.wraps(func)
    def _grad_fn(*args, **kwargs):
        arg_indices = (argnums,) if isinstance(argnums, int) else tuple(argnums)
        prepared, leaves = _differentiable_args(args, arg_indices)
        raw_out = func(*prepared, **kwargs)
        if has_aux:
            if not isinstance(raw_out, tuple) or len(raw_out) != 2:
                raise ValueError("When has_aux=True, func must return a pair (loss, aux)")
            out, aux = raw_out
        else:
            out, aux = raw_out, None
        g = _grads_like(out, args, arg_indices, leaves, create_graph)
        g_out = g[0] if isinstance(argnums, int) else tuple(g)
        if has_aux:
            return g_out, aux
        return g_out

    return _grad_fn


def value_and_grad(
    func: Callable[..., Any],
    argnums: Union[int, Tuple[int, ...]] = 0,
    has_aux: bool = False,
    create_graph: bool = True,
) -> Callable[..., Tuple[Any, Any]]:
    """Returns a function that computes both the output and gradient of `func` (arguments as in `grad`)."""
    @functools.wraps(func)
    def _vag_fn(*args, **kwargs):
        arg_indices = (argnums,) if isinstance(argnums, int) else tuple(argnums)
        prepared, leaves = _differentiable_args(args, arg_indices)
        raw_out = func(*prepared, **kwargs)
        if has_aux:
            if not isinstance(raw_out, tuple) or len(raw_out) != 2:
                raise ValueError("When has_aux=True, func must return a pair (loss, aux)")
            out, aux = raw_out
        else:
            out, aux = raw_out, None
        g = _grads_like(out, args, arg_indices, leaves, create_graph)
        g_out = g[0] if isinstance(argnums, int) else tuple(g)
        if has_aux:
            return (out, aux), g_out
        return out, g_out

    return _vag_fn


def _with_args(func: Callable[..., Any], args: Tuple[Any, ...], kwargs: Dict[str, Any], argnums: Any,
               aux_box: Optional[list] = None) -> Tuple[Callable[..., Any], Any]:
    """`func` as a function of only the `argnums` arguments (the others fixed at `args`), plus those inputs. With
    `aux_box`, `func` returns `(output, aux)` and the aux of the first call is stored in the box."""
    idx = (argnums,) if isinstance(argnums, int) else tuple(argnums)

    def g(*inps):
        full = list(args)
        for i, v in zip(idx, inps):
            full[i] = v
        out = func(*full, **kwargs)
        if aux_box is not None:
            if not isinstance(out, tuple) or len(out) != 2:
                raise ValueError("When has_aux=True, func must return a pair (output, aux)")
            if not aux_box:
                aux_box.append(out[1])
            return out[0]
        return out
    inputs = args[argnums] if isinstance(argnums, int) else tuple(args[i] for i in idx)
    return g, inputs


def jacrev(func: Callable[..., Any], argnums: Union[int, Tuple[int, ...]] = 0, *, has_aux: bool = False,
           chunk_size: Optional[int] = None) -> Callable[..., Any]:
    """Computes the Jacobian using reverse-mode automatic differentiation. The arguments not in `argnums` are passed
    through unchanged (they used to be dropped); `has_aux=True` returns `(jacobian, aux)`."""
    @functools.wraps(func)
    def _jacrev_fn(*args, **kwargs):
        box: Optional[list] = [] if has_aux else None
        g, inputs = _with_args(func, args, kwargs, argnums, box)
        jac = _FunctionalAutograd.jacobian(g, inputs)
        return (jac, box[0] if box else None) if has_aux else jac
    return _jacrev_fn


jacfwd = jacrev


def hessian(func: Callable[..., Any], argnums: Union[int, Tuple[int, ...]] = 0) -> Callable[..., Any]:
    """Computes the Hessian matrix of a scalar function (the arguments not in `argnums` are passed through)."""
    @functools.wraps(func)
    def _hessian_fn(*args, **kwargs):
        g, inputs = _with_args(func, args, kwargs, argnums)
        return _FunctionalAutograd.hessian(g, inputs)
    return _hessian_fn


def vjp(func: Callable[..., Any], *primals: Any, has_aux: bool = False, **legacy: Any) -> Tuple[Any, ...]:
    """`(output, vjp_fn)` as in the reference library's `func.vjp`: `vjp_fn(cotangent)` returns the vector-Jacobian
    product for each primal (a tuple). With `has_aux=True`, `func` returns `(output, aux)` and the result is
    `(output, vjp_fn, aux)`. The earlier `autograd.functional` form, `vjp(func, inputs, v=...)`, is still accepted
    when `v`, `create_graph` or `strict` is given by keyword."""
    if legacy:
        return _FunctionalAutograd.vjp(func, *primals, **legacy)
    leaves = [p if p.requires_grad else p.clone().detach().requires_grad_(True) for p in primals]
    raw = func(*leaves)
    out, aux = (raw[0], raw[1]) if has_aux else (raw, None)

    def vjp_fn(*cotangents: Any) -> Tuple[Any, ...]:
        outs = list(out) if isinstance(out, (tuple, list)) else [out]
        cts = list(cotangents[0]) if len(cotangents) == 1 and isinstance(cotangents[0], (tuple, list)) else list(cotangents)
        if len(cts) != len(outs):
            raise ValueError(f"vjp_fn: expected {len(outs)} cotangent(s), got {len(cts)}")
        return tuple(_AutogradModule.grad(outs, leaves, grad_outputs=cts, retain_graph=True, allow_unused=True,
                                          materialize_grads=True))
    return (out, vjp_fn, aux) if has_aux else (out, vjp_fn)


def jvp(
    func: Callable[..., Any],
    primals: Union[_Tensor, Tuple[_Tensor, ...], List[_Tensor]],
    tangents: Union[_Tensor, Tuple[_Tensor, ...], List[_Tensor]],
) -> Tuple[Any, Any]:
    """Computes the Jacobian-vector product (primal_out, tangent_out) at `primals` along `tangents`."""
    single_input = isinstance(primals, _Tensor)
    p_tuple = (primals,) if single_input else tuple(primals)
    t_tuple = (tangents,) if isinstance(tangents, _Tensor) else tuple(tangents)
    if len(p_tuple) != len(t_tuple):
        raise ValueError(f"primals length ({len(p_tuple)}) must match tangents length ({len(t_tuple)})")

    p_leaves = [p.clone().detach().requires_grad_(True) for p in p_tuple]
    out = func(*p_leaves) if not single_input else func(p_leaves[0])
    jac = _FunctionalAutograd.jacobian(func, primals)

    if single_input:
        jac_np = _to_np(jac)
        v_np = _to_np(t_tuple[0]).reshape(-1)
        out_shape = out.shape
        out_numel = int(np.prod(out_shape)) if len(out_shape) > 0 else 1
        out_dt = _to_np(out).dtype
        jvp_np = (jac_np.reshape(out_numel, -1) @ v_np).reshape(out_shape).astype(out_dt)
        return out, _from_numpy(np.ascontiguousarray(jvp_np))

    out_shape = out.shape
    out_numel = int(np.prod(out_shape)) if len(out_shape) > 0 else 1
    out_dt = _to_np(out).dtype
    total_jvp = np.zeros(out_numel, dtype=out_dt)
    for j_i, v_i in zip(jac, t_tuple):
        j_np = _to_np(j_i).reshape(out_numel, -1)
        v_np = _to_np(v_i).reshape(-1)
        total_jvp += (j_np @ v_np).astype(out_dt)
    return out, _from_numpy(np.ascontiguousarray(total_jvp.reshape(out_shape)))


def hvp(
    func: Callable[..., Any],
    primals: Union[_Tensor, Tuple[_Tensor, ...], List[_Tensor]],
    tangents: Union[_Tensor, Tuple[_Tensor, ...], List[_Tensor]],
) -> Tuple[Any, Any]:
    """Computes the Hessian-vector product (f(primals), H(primals) @ tangents) via double backward.

    Complexity:
      - Memory: O(D) (never materializes the full D x D Hessian matrix)
      - Compute: Exactly 2 backward passes, optimal for Newton-CG, TRPO, and curvature estimation.
    """
    single_input = isinstance(primals, _Tensor)
    p_tuple = (primals,) if single_input else tuple(primals)
    t_tuple = (tangents,) if isinstance(tangents, _Tensor) else tuple(tangents)
    if len(p_tuple) != len(t_tuple):
        raise ValueError(f"primals length ({len(p_tuple)}) must match tangents length ({len(t_tuple)})")

    from .oxideon import grad as _native_grad

    p_leaves = [p.clone().detach().requires_grad_(True) for p in p_tuple]
    out = func(*p_leaves) if not single_input else func(p_leaves[0])

    grads = _native_grad([out], p_leaves, create_graph=True)

    inner_prod = None
    for g_i, v_i in zip(grads, t_tuple):
        term = (g_i * v_i).sum()
        inner_prod = term if inner_prod is None else inner_prod + term

    hv_grads = _native_grad([inner_prod], p_leaves, create_graph=False)

    hv_out = hv_grads[0] if single_input else tuple(hv_grads)
    return out, hv_out


def linearize(
    func: Callable[..., Any],
    *primals: Any,
) -> Tuple[Any, Callable[..., Any]]:
    """Evaluates `func(*primals)` and returns a closure that computes JVP along any tangent vector."""
    primal_out = func(*primals)

    def jvp_fn(*tangents: Any) -> Any:
        t_arg = tangents if len(tangents) > 1 else tangents[0]
        _, tangent_out = jvp(func, primals if len(primals) > 1 else primals[0], t_arg)
        return tangent_out

    return primal_out, jvp_fn


def functional_call(
    module: Any,
    parameter_and_buffer_dicts: Dict[str, Any],
    args: Any = (),
    kwargs: Optional[Dict[str, Any]] = None,
    *,
    tie_weights: bool = True,
    strict: bool = False,
) -> Any:
    """Invokes `module(*args, **kwargs)` with parameters temporarily substituted by `parameter_and_buffer_dicts`."""
    from .nn_utils import apply_with_weights

    return apply_with_weights(
        module,
        parameter_and_buffer_dicts,
        args=args,
        kwargs=kwargs,
        tie_weights=tie_weights,
        strict=strict,
    )


def make_functional(module: Any) -> Tuple[Callable[..., Any], Dict[str, Any]]:
    """Extracts parameters of `module` into a dictionary and returns `(func, params)`."""
    params = {}
    if hasattr(module, "named_parameters"):
        for name, param in module.named_parameters():
            params[name] = param
    else:
        for attr in ["weight", "bias"]:
            if hasattr(module, attr) and getattr(module, attr) is not None:
                params[attr] = getattr(module, attr)

    def _func(params_dict: Dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        return functional_call(module, params_dict, args=args, kwargs=kwargs)

    return _func, params



def stack_params(models: Any) -> Dict[str, Any]:
    """Stacks the parameters (and buffers) of several models with identical structure: `{name: tensor [n_models,
    ...]}`. Use it with `call_stacked` to run an ensemble, or to average / inspect the members' weights."""
    models = list(models)
    if not models:
        raise ValueError("stack_params: needs at least one model")
    from . import stack

    def named(m: Any) -> Dict[str, Any]:
        d = dict(m.named_parameters()) if hasattr(m, "named_parameters") else {}
        if hasattr(m, "named_buffers"):
            d.update(dict(m.named_buffers()))
        return d

    tables = [named(m) for m in models]
    keys = list(tables[0])
    for i, t in enumerate(tables[1:], 1):
        if list(t) != keys:
            raise ValueError(f"stack_params: model {i} has parameters {sorted(set(t) ^ set(keys))} that model 0 does not share")
        for k in keys:
            if tuple(t[k].shape) != tuple(tables[0][k].shape):
                raise ValueError(f"stack_params: '{k}' has shape {tuple(t[k].shape)} in model {i}, {tuple(tables[0][k].shape)} in model 0")
    return {k: stack([t[k] for t in tables], 0) for k in keys}


def call_stacked(model: Any, stacked: Dict[str, Any], *args: Any, **kwargs: Any) -> Any:
    """Runs `model` once per member of `stacked` (from `stack_params`), each time with that member's weights, and
    stacks the outputs along a new dim 0. Gradients flow into the stacked tensors."""
    from . import stack
    n = next(iter(stacked.values())).shape[0]
    outs = [functional_call(model, {k: v[i] for k, v in stacked.items()}, args=args, kwargs=kwargs) for i in range(n)]
    if isinstance(outs[0], tuple):
        return tuple(stack([o[j] for o in outs], 0) for j in range(len(outs[0])))
    return stack(outs, 0)

__all__ = [
    "stack_params",
    "call_stacked",
    "vmap",
    "grad",
    "value_and_grad",
    "jacrev",
    "jacfwd",
    "hessian",
    "vjp",
    "jvp",
    "hvp",
    "linearize",
    "functional_call",
    "make_functional",
]
