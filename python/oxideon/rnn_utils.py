"""Packed and padded sequence utilities for recurrent neural networks:
- PackedSequence
- pack_padded_sequence
- pad_packed_sequence
- pad_sequence
- unpad_sequence
- pack_sequence
- unpack_sequence
"""

from typing import Any, List, Optional, Sequence, Tuple, Union
import numpy as np

from . import Tensor, from_numpy


def _as_tensor(x) -> Tensor:
    return x if isinstance(x, Tensor) else from_numpy(np.ascontiguousarray(np.asarray(x)))


def _int_list(v) -> List[int]:
    arr = v.to_numpy() if isinstance(v, Tensor) else np.asarray(v)
    return [int(x) for x in np.asarray(arr).reshape(-1)]


def _batch_first_swap(t: Tensor) -> Tensor:
    return t.transpose(0, 1)


def _filled(shape: Sequence[int], value: float, like: Tensor) -> Tensor:
    # float64 first: a float32 fill rounded padding values such as 0.3 for float64 data
    t = from_numpy(np.full(tuple(int(d) for d in shape), value, dtype=np.float64)).to(like.dtype)
    # and on `like`'s device: a host filler made pad_sequence / pad_packed_sequence (and packed RNN input) fail on CUDA
    return t if str(like.device).startswith("cpu") else t.to(like.device)


class PackedSequence:
    """Holds the data and list of :attr:`batch_sizes` of a packed sequence."""

    def __init__(
        self,
        data: Tensor,
        batch_sizes: Optional[Union[Tensor, Sequence[int]]] = None,
        sorted_indices: Optional[Tensor] = None,
        unsorted_indices: Optional[Tensor] = None,
    ):
        self.data = data
        self.batch_sizes = batch_sizes
        self.sorted_indices = sorted_indices
        self.unsorted_indices = unsorted_indices

    def to_numpy(self) -> np.ndarray:
        return self.data.to_numpy()

    def __repr__(self) -> str:
        return f"PackedSequence(data={self.data}, batch_sizes={self.batch_sizes})"

    # The reference's PackedSequence is a named tuple of these four fields with tensor-like conversions; the
    # conversions change `data` only (index tensors keep their integer dtype). They were missing.
    def __iter__(self):
        return iter((self.data, self.batch_sizes, self.sorted_indices, self.unsorted_indices))

    def __len__(self) -> int:
        return 4

    def __getitem__(self, i: int) -> Any:
        return tuple(self)[i]

    def _with_data(self, data: Tensor) -> "PackedSequence":
        return type(self)(data, self.batch_sizes, self.sorted_indices, self.unsorted_indices)

    def to(self, *args: Any, **kwargs: Any) -> "PackedSequence":
        data = self.data.to(*args, **kwargs)
        return self if data is self.data else self._with_data(data)

    def double(self) -> "PackedSequence":
        return self._with_data(self.data.to_dtype("f64"))

    def float(self) -> "PackedSequence":
        return self._with_data(self.data.to_dtype("f32"))

    def half(self) -> "PackedSequence":
        return self._with_data(self.data.to_dtype("f16"))

    def cpu(self) -> "PackedSequence":
        return self.to("cpu")

    def cuda(self) -> "PackedSequence":
        return self.to("cuda")

    @property
    def is_cuda(self) -> bool:
        return "cpu" not in str(getattr(self.data, "device", "cpu")).lower()

    def is_pinned(self) -> bool:
        return False


def pack_padded_sequence(
    input: Tensor,
    lengths: Union[Tensor, Sequence[int]],
    batch_first: bool = False,
    enforce_sorted: bool = True,
) -> PackedSequence:
    """Packs a Tensor containing padded sequences of variable length.

    With ``enforce_sorted=False`` the batch is sorted by decreasing length first and ``sorted_indices`` /
    ``unsorted_indices`` are recorded (as in PyTorch), so :func:`pad_packed_sequence` restores the original order.
    Differentiable: the packed data is an ``index_select`` of ``input``."""
    len_list = _int_list(lengths)
    x = _as_tensor(input)
    if batch_first:
        x = _batch_first_swap(x)  # [T, B, *D]
    max_len, batch_size = int(x.shape[0]), int(x.shape[1])
    if len(len_list) != batch_size:
        raise ValueError(f"got {len(len_list)} lengths for a batch of {batch_size}")
    if any(l < 1 or l > max_len for l in len_list):
        raise ValueError(f"lengths must be in [1, {max_len}], got {len_list}")

    sorted_indices = unsorted_indices = None
    lens = np.asarray(len_list, dtype=np.int64)
    if enforce_sorted:
        if np.any(np.diff(lens) > 0):
            raise RuntimeError(f"`lengths` must be in decreasing order when `enforce_sorted` is True, got {len_list}")
    else:
        # packing takes the first `active` columns at every step, so the batch MUST be length-sorted first: with
        # unsorted lengths the old code packed the padding of short sequences in place of the long ones
        order = np.argsort(-lens, kind="stable")
        x = x.index_select(1, from_numpy(order.astype(np.int64)))
        lens = lens[order]
        sorted_indices = from_numpy(order.astype(np.int64))
        unsorted_indices = from_numpy(np.argsort(order, kind="stable").astype(np.int64))

    batch_sizes = [int(np.sum(lens > t)) for t in range(int(lens.max()))]
    flat = x.reshape([max_len * batch_size] + list(x.shape[2:]))
    idx = np.concatenate([t * batch_size + np.arange(bs) for t, bs in enumerate(batch_sizes)]).astype(np.int64)
    data = flat.index_select(0, from_numpy(idx))
    # an int64 tensor, as in the reference library (`packed.batch_sizes.max()`, `.tolist()`)
    return PackedSequence(data, batch_sizes=from_numpy(np.asarray(batch_sizes, dtype=np.int64)), sorted_indices=sorted_indices,
                          unsorted_indices=unsorted_indices)


def pad_packed_sequence(
    sequence: PackedSequence,
    batch_first: bool = False,
    padding_value: float = 0.0,
    total_length: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
    """Pads a packed batch of variable length sequences (inverse of :func:`pack_padded_sequence`, original batch
    order restored). Differentiable w.r.t. ``sequence.data``."""
    from . import cat

    batch_sizes = sequence.batch_sizes
    if batch_sizes is None:
        raise ValueError("sequence.batch_sizes cannot be None in pad_packed_sequence")
    bs_list = _int_list(batch_sizes)
    data = sequence.data
    n_rows = int(data.shape[0])
    if sum(bs_list) != n_rows:
        raise ValueError(f"batch_sizes sum to {sum(bs_list)} but data has {n_rows} rows")
    if total_length is not None and total_length < len(bs_list):
        raise ValueError(f"total_length = {total_length} is shorter than the longest sequence ({len(bs_list)})")
    max_len = len(bs_list) if total_length is None else int(total_length)
    batch_size = bs_list[0] if bs_list else 0
    feat = list(data.shape[1:])

    # index map into [data; padding row]: padded[t, b] = data[offset_t + b] for b < bs_t, else the padding row
    idx = np.full((max_len, batch_size), n_rows, dtype=np.int64)
    lengths = np.zeros(batch_size, dtype=np.int64)
    offset = 0
    for step, bs in enumerate(bs_list):
        idx[step, :bs] = offset + np.arange(bs)
        lengths[:bs] = step + 1
        offset += bs
    src = cat([data, _filled([1] + feat, padding_value, data)], 0)
    padded = src.index_select(0, from_numpy(idx.reshape(-1))).reshape([max_len, batch_size] + feat)

    if sequence.unsorted_indices is not None:
        unsorted = np.asarray(_int_list(sequence.unsorted_indices), dtype=np.int64)
        padded = padded.index_select(1, from_numpy(unsorted))
        lengths = lengths[unsorted]
    if batch_first:
        padded = _batch_first_swap(padded)
    return padded, from_numpy(lengths)  # an int64 tensor, as in the reference library


def pad_sequence(
    sequences: Sequence[Tensor],
    batch_first: bool = False,
    padding_value: float = 0.0,
    padding_side: str = "right",
) -> Tensor:
    """Pad a list of variable length Tensors with `padding_value` (`padding_side` in `{'right', 'left'}`).
    Differentiable w.r.t. every sequence."""
    from . import cat

    if padding_side not in ("right", "left"):
        raise ValueError(f"padding_side must be 'right' or 'left', got {padding_side!r}")
    if not sequences:
        return from_numpy(np.empty((0, 0), dtype=np.float32))
    seqs = [_as_tensor(s) for s in sequences]
    feat = list(seqs[0].shape[1:])
    if any(list(s.shape[1:]) != feat for s in seqs):
        raise ValueError("all sequences must share their trailing dimensions")
    max_len = max(int(s.shape[0]) for s in seqs)
    cols = []
    for s in seqs:
        gap = max_len - int(s.shape[0])
        if gap:
            pad = _filled([gap] + feat, padding_value, s)
            s = cat([s, pad], 0) if padding_side == "right" else cat([pad, s], 0)
        cols.append(s.unsqueeze(1))
    out = cat(cols, 1)  # [T, B, *D]
    return _batch_first_swap(out) if batch_first else out


def unpad_sequence(
    padded_sequences: Tensor,
    lengths: Union[Tensor, Sequence[int]],
    batch_first: bool = False,
    padding_side: str = "right",
) -> List[Tensor]:
    """Unpads a padded Tensor into a list of variable-length Tensors (differentiable slices)."""
    if padding_side not in ("right", "left"):
        raise ValueError(f"padding_side must be 'right' or 'left', got {padding_side!r}")
    len_list = _int_list(lengths)
    x = _as_tensor(padded_sequences)
    if not batch_first:
        x = _batch_first_swap(x)  # [B, T, *D]
    if len(len_list) != int(x.shape[0]):
        raise ValueError(
            f"unpad_sequence: lengths count ({len(len_list)}) does not match batch size ({x.shape[0]})"
        )
    max_len = int(x.shape[1])
    rest = list(x.shape[2:])
    out: List[Tensor] = []
    for i, seq_len in enumerate(len_list):
        if seq_len < 0 or seq_len > max_len:
            raise ValueError(f"unpad_sequence: invalid sequence length {seq_len} for max length {max_len}")
        row = x.narrow(0, i, 1).reshape([max_len] + rest)
        start = 0 if padding_side == "right" else max_len - seq_len
        out.append(row.narrow(0, start, seq_len))
    return out


def pack_sequence(
    sequences: Sequence[Tensor],
    enforce_sorted: bool = True,
) -> PackedSequence:
    """Packs a list of variable length Tensors."""
    lengths = [int(s.shape[0]) for s in sequences]
    padded = pad_sequence(sequences)
    return pack_padded_sequence(padded, lengths, batch_first=False, enforce_sorted=enforce_sorted)


def unpack_sequence(packed_sequences: PackedSequence) -> List[Tensor]:
    """Unpacks a `PackedSequence` into a list of variable-length Tensors."""
    padded, lengths = pad_packed_sequence(packed_sequences, batch_first=True)
    return unpad_sequence(padded, _int_list(lengths), batch_first=True)


__all__ = [
    "PackedSequence",
    "pack_padded_sequence",
    "pad_packed_sequence",
    "pad_sequence",
    "unpad_sequence",
    "pack_sequence",
    "unpack_sequence",
]
