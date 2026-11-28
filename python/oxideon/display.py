"""How tensors print.

    set_display(precision=2, threshold=50)      # from now on
    with display_style(sci_mode=True): print(x) # only inside the block
    reset_display()

Options: `precision` (digits after the point), `threshold` (more elements than this are summarised with "..."),
`edge_items` (items kept at each end of a summarised dimension), `line_width`, `sci_mode` (True / False / None =
automatic). With every option at its default the built-in formatter is used.
"""

from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

import numpy as np

from .oxideon import Tensor as _Tensor

__all__ = ["set_display", "get_display", "reset_display", "display_style", "format_tensor"]

_DEFAULTS: Dict[str, Any] = {"precision": 4, "threshold": 1000, "edge_items": 3, "line_width": 80, "sci_mode": None}
_opts: Dict[str, Any] = dict(_DEFAULTS)
_native = {"repr": _Tensor.__repr__, "str": _Tensor.__str__}


def format_tensor(x: _Tensor, **overrides: Any) -> str:
    """The tensor's values formatted with the current options (plus `overrides`)."""
    o = {**_opts, **overrides}
    a = x.detach().to_numpy()
    kw: Dict[str, Any] = {"precision": o["precision"], "threshold": o["threshold"], "edgeitems": o["edge_items"],
                          "max_line_width": o["line_width"], "separator": ", "}
    if o["sci_mode"] is not None and np.issubdtype(a.dtype, np.floating):
        kw["floatmode"] = "fixed"
        p = o["precision"]
        kw["formatter"] = {"float_kind": (lambda v: f"{v:.{p}e}") if o["sci_mode"] else (lambda v: f"{v:.{p}f}")}
    body = np.array2string(a, **kw)
    extra = []
    if str(x.dtype) not in ("f32",):
        extra.append(f"dtype={x.dtype}")
    if getattr(x, "requires_grad", False):
        extra.append("requires_grad=True")
    return body if not extra else f"{body} ({', '.join(extra)})"


def _install() -> None:
    if _opts == _DEFAULTS:
        _Tensor.__repr__ = _native["repr"]
        _Tensor.__str__ = _native["str"]
    else:
        _Tensor.__repr__ = lambda self: format_tensor(self)
        _Tensor.__str__ = lambda self: format_tensor(self)


def set_display(precision: Optional[int] = None, threshold: Optional[int] = None, edge_items: Optional[int] = None,
                line_width: Optional[int] = None, sci_mode: Optional[bool] = None) -> None:
    """Changes the given print options (the others keep their current values)."""
    for k, v in (("precision", precision), ("threshold", threshold), ("edge_items", edge_items), ("line_width", line_width)):
        if v is not None:
            if int(v) < 0:
                raise ValueError(f"set_display: {k} must be >= 0")
            _opts[k] = int(v)
    if sci_mode is not None:
        _opts["sci_mode"] = bool(sci_mode)
    _install()


def get_display() -> Dict[str, Any]:
    """The current print options."""
    return dict(_opts)


def reset_display() -> None:
    """Back to the defaults (and the built-in formatter)."""
    _opts.clear()
    _opts.update(_DEFAULTS)
    _install()


@contextmanager
def display_style(**options: Any) -> Iterator[None]:
    """Temporarily applies `set_display(**options)`."""
    saved = dict(_opts)
    try:
        set_display(**options)
        yield
    finally:
        _opts.clear()
        _opts.update(saved)
        _install()
