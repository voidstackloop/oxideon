"""Structured control flow over tensors and nested tuples/lists/dicts of tensors ("state").

- `loop_while(cond, body, state, max_steps=None)`: `while cond(state): state = body(state)`.
- `repeat(n, body, state)`: `for i in range(n): state = body(i, state)`.
- `branch(pred, if_true, if_false, *args)`: calls one of the two functions; `pred` may be a bool or a one-element tensor.
- `switch(index, branches, *args)`: calls `branches[index]` (clamped to the valid range).
- `fold(step, carry, xs)`: runs `carry, y = step(carry, x)` over the leading dimension of `xs` (a tensor or a nested
  structure of tensors with the same leading size) and returns `(carry, ys)` with the `y`s stacked along dim 0.

Everything runs eagerly, so gradients flow through every iteration that was executed.
"""

from typing import Any, Callable, Optional, Sequence, Tuple

from .oxideon import Tensor as _Tensor

__all__ = ["loop_while", "repeat", "branch", "switch", "fold"]


def _truth(p: Any) -> bool:
    if isinstance(p, _Tensor):
        if p.numel() != 1:
            raise ValueError(f"control flow: the predicate must have one element, got shape {tuple(p.shape)}")
        return bool(p.item())
    return bool(p)


def loop_while(cond: Callable[[Any], Any], body: Callable[[Any], Any], state: Any, max_steps: Optional[int] = None) -> Any:
    """Repeats `state = body(state)` while `cond(state)` is true (at most `max_steps` times when given)."""
    steps = 0
    while _truth(cond(state)):
        if max_steps is not None and steps >= max_steps:
            break
        state = body(state)
        steps += 1
    return state


def repeat(n: int, body: Callable[[int, Any], Any], state: Any) -> Any:
    """`state = body(i, state)` for `i = 0 .. n-1`."""
    for i in range(int(n)):
        state = body(i, state)
    return state


def branch(pred: Any, if_true: Callable[..., Any], if_false: Callable[..., Any], *args: Any) -> Any:
    """`if_true(*args)` when `pred` holds, else `if_false(*args)`."""
    return if_true(*args) if _truth(pred) else if_false(*args)


def switch(index: Any, branches: Sequence[Callable[..., Any]], *args: Any) -> Any:
    """`branches[index](*args)`, with `index` clamped into `[0, len(branches) - 1]`."""
    if not branches:
        raise ValueError("switch: needs at least one branch")
    i = int(index.item()) if isinstance(index, _Tensor) else int(index)
    return branches[min(max(i, 0), len(branches) - 1)](*args)


def _leaves(x: Any) -> list:
    if isinstance(x, _Tensor):
        return [x]
    if isinstance(x, dict):
        return [l for k in sorted(x) for l in _leaves(x[k])]
    if isinstance(x, (list, tuple)):
        return [l for v in x for l in _leaves(v)]
    return []


def _rebuild(like: Any, values: Any) -> Any:
    """A list / tuple / namedtuple of the same type as `like` (a namedtuple takes its fields positionally:
    `type(x)(generator)` raised TypeError for one)."""
    values = list(values)
    return type(like)(*values) if hasattr(like, "_fields") else type(like)(values)


def _map(fn: Callable[[_Tensor], Any], x: Any) -> Any:
    if isinstance(x, _Tensor):
        return fn(x)
    if isinstance(x, dict):
        return {k: _map(fn, v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return _rebuild(x, (_map(fn, v) for v in x))
    return x


def _stack_structs(items: list) -> Any:
    from . import stack
    first = items[0]
    if isinstance(first, _Tensor):
        return stack(items, 0)
    if isinstance(first, dict):
        return {k: _stack_structs([it[k] for it in items]) for k in first}
    if isinstance(first, (list, tuple)):
        return _rebuild(first, (_stack_structs([it[i] for it in items]) for i in range(len(first))))
    return items


def fold(step: Callable[[Any, Any], Tuple[Any, Any]], carry: Any, xs: Any) -> Tuple[Any, Any]:
    """Runs `carry, y = step(carry, x_t)` for each slice `x_t` of `xs` along dim 0; returns `(carry, stacked ys)`
    (`ys` is `None` when every `y` is `None`)."""
    leaves = _leaves(xs)
    if not leaves:
        raise ValueError("fold: xs must contain at least one tensor")
    n = leaves[0].shape[0]
    if any(l.shape[0] != n for l in leaves):
        raise ValueError("fold: every tensor in xs needs the same leading size")
    ys = []
    for t in range(n):
        carry, y = step(carry, _map(lambda a: a[t], xs))
        ys.append(y)
    if all(y is None for y in ys):
        return carry, None
    return carry, _stack_structs(ys)
