"""Activation recomputation and gradient checkpointing for memory-efficient deep learning.

Enables training deep neural network architectures by trading compute for memory:
activations are freed during the forward pass and recomputed on-the-fly during backpropagation.
"""

from typing import Any, Callable, List, Sequence, Tuple, Union
import contextlib
import random
import numpy as np

from .oxideon import Tensor as _Tensor, get_rng_state as _get_ox_rng_state, set_rng_state as _set_ox_rng_state
from .primitives import Function, no_grad, enable_grad, is_grad_enabled


class _CheckpointFunction(Function):
    """Custom autograd Function executing forward without storing internal activations,

    then recomputing the forward pass during the backward pass to generate exact gradients.
    """

    @staticmethod
    def forward(ctx, run_function: Callable[..., Any], preserve_rng_state: bool, n_args: int, *args):
        # args = the call's arguments followed by the parameters `run_function` owns (passed only so the output is
        # part of the graph when no argument requires grad; their gradients are accumulated by the recomputation)
        ctx.run_function = run_function
        ctx.preserve_rng_state = preserve_rng_state
        ctx.n_args = n_args
        ctx.n_extra = len(args) - n_args
        call_args = args[:n_args]

        if preserve_rng_state:
            ctx.py_rng_state = random.getstate()
            ctx.np_rng_state = np.random.get_state()
            ctx.ox_rng_state = _get_ox_rng_state()

        ctx.saved_inputs = tuple(a.detach() if isinstance(a, _Tensor) else a for a in call_args)
        ctx.input_requires_grad = tuple(isinstance(a, _Tensor) and a.requires_grad for a in call_args)

        # Run forward under no_grad to discard intermediate graph activations
        with no_grad():
            outputs = run_function(*call_args)
        return outputs

    @staticmethod
    def backward(ctx, *grad_outputs):
        recompute_inputs = [inp.clone().detach().requires_grad_(True) if rg else inp
                            for inp, rg in zip(ctx.saved_inputs, ctx.input_requires_grad)]

        if getattr(ctx, "preserve_rng_state", False):
            py_state = random.getstate()
            np_state = np.random.get_state()
            ox_state = _get_ox_rng_state()
            random.setstate(ctx.py_rng_state)
            np.random.set_state(ctx.np_rng_state)
            _set_ox_rng_state(ctx.ox_rng_state)

        try:
            with enable_grad():
                outputs = ctx.run_function(*recompute_inputs)
        finally:
            if getattr(ctx, "preserve_rng_state", False):
                random.setstate(py_state)
                np.random.set_state(np_state)
                _set_ox_rng_state(ox_state)
        if not isinstance(outputs, tuple):
            outputs = (outputs,)

        # backward through the recomputed graph, as the reference library's reentrant checkpoint does: the gradients
        # of the inputs land on the recomputed leaves and those of the parameters used inside `run_function` are
        # accumulated on the parameters themselves (a gradient taken only w.r.t. the inputs left them at None)
        from .primitives import autograd
        pairs = [(o, g) for o, g in zip(outputs, grad_outputs)
                 if g is not None and isinstance(o, _Tensor) and o.requires_grad]
        if pairs:
            autograd.backward([o for o, _ in pairs], grad_tensors=[g for _, g in pairs])

        grads = [inp.grad if rg else None for inp, rg in zip(recompute_inputs, ctx.input_requires_grad)]
        return tuple([None, None, None] + grads + [None] * ctx.n_extra)


def _owned_parameters(function: Any) -> List[_Tensor]:
    """The trainable parameters of a module (or a bound method of one) passed to `checkpoint`."""
    owner = function if hasattr(function, "parameters") else getattr(function, "__self__", None)
    if owner is None or not callable(getattr(owner, "parameters", None)):
        return []
    try:
        return [p for p in owner.parameters() if isinstance(p, _Tensor) and p.requires_grad]
    except Exception:
        return []


def checkpoint(
    function: Callable[..., Any],
    *args: Any,
    use_reentrant: bool = True,
    preserve_rng_state: bool = True,
    **kwargs: Any,
) -> Any:
    """Computes a forward pass of `function(*args, **kwargs)` with activation checkpointing: the activations inside
    `function` are not kept and the forward is recomputed during backward. Gradients reach both the arguments and
    the parameters used inside `function`. When `function` is not a module and no argument requires grad, it runs
    without checkpointing (its parameters could not be traced otherwise)."""
    if kwargs:
        def _wrapper(*a):
            return function(*a, **kwargs)
        fn_to_run = _wrapper
    else:
        fn_to_run = function

    extra = _owned_parameters(function)
    if not is_grad_enabled() or not (extra or any(isinstance(a, _Tensor) and a.requires_grad for a in args)):
        return fn_to_run(*args)

    return _CheckpointFunction.apply(fn_to_run, preserve_rng_state, len(args), *args, *extra)


def checkpoint_sequential(
    functions: Any,
    segments: int,
    input: Any,
    use_reentrant: bool = True,
    preserve_rng_state: bool = True,
    **kwargs: Any,
) -> Any:
    """Checkpoints a Sequential container or list of modules across `segments` chunks (every chunk but the last is
    recomputed during backward). `use_reentrant` is accepted for compatibility."""
    if segments < 1:
        raise ValueError(f"segments must be >= 1, got {segments}")
    if hasattr(functions, "_modules") and isinstance(functions._modules, dict) and functions._modules:
        mods = list(functions._modules.values())
    elif hasattr(functions, "layers"):
        mods = list(functions.layers)
    elif isinstance(functions, (list, tuple)):
        mods = list(functions)
    else:
        mods = list(functions)

    if len(mods) == 0:
        return input

    def _run_segment(start: int, end: int):
        def _forward(x):
            for m in mods[start:end]:
                x = m(x)
            return x
        # the segment's parameters, so the first segment is checkpointed even when the input does not require grad
        _forward.parameters = lambda: [p for m in mods[start:end] if callable(getattr(m, "parameters", None))
                                       for p in m.parameters()]
        return _forward

    n = len(mods)
    seg_size = max(1, (n + segments - 1) // segments)
    curr = input
    for start in range(0, n, seg_size):
        end = min(start + seg_size, n)
        if end < n:
            curr = checkpoint(_run_segment(start, end), curr, preserve_rng_state=preserve_rng_state)
        else:
            curr = _run_segment(start, end)(curr)
    return curr


checkpoint.checkpoint = checkpoint
checkpoint.checkpoint_sequential = checkpoint_sequential


__all__ = [
    "checkpoint",
    "checkpoint_sequential",
]
