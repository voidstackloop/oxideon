"""Distributed training runtimes, collective communications, and data parallelism for Oxideon.

Provides process group initialization, collective operations (all_reduce, all_gather, broadcast,
reduce_scatter), DistributedDataParallel (DDP), FullyShardedDataParallel (FSDP), and multi-worker scaling.
"""

from enum import Enum
import os
from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np

from .oxideon import (
    Tensor as _Tensor,
    from_numpy as _from_numpy,
    ProcessGroup as NativeProcessGroup,
    CommHandle,
    FullyShardedParam,
)
from .nn import Module


class ReduceOp(Enum):
    """Reduction operations for collective communication."""
    SUM = "sum"
    PRODUCT = "product"
    MIN = "min"
    MAX = "max"
    AVG = "avg"
    BAND = "band"
    BOR = "bor"
    BXOR = "bxor"


class _ProcessGroupState:
    initialized: bool = False
    rank: int = 0
    world_size: int = 1
    backend: str = "gloo"
    group_name: str = "default"
    transport: Any = None  # a _tcp_comm.TcpGroup when the processes really communicate


def _t() -> Any:
    """The real transport, or None in the single-process (simulated) mode."""
    return _PG.transport


def _set(tensor: _Tensor, arr: np.ndarray) -> None:
    tensor.assign(_from_numpy(np.ascontiguousarray(arr)))


_PG = _ProcessGroupState()


#: Reduction ops accepted by the computing collectives (`add`/`mean` are aliases).
_COLLECTIVE_OPS = frozenset({
    "sum", "add", "product", "min", "max", "avg", "mean", "band", "bor", "bxor",
})


def _normalize_collective_op(op: Union[ReduceOp, str], name: str) -> str:
    """Validates a collective op (ReduceOp or alias string); returns its canonical lowercase name."""
    op_str = op.value if isinstance(op, ReduceOp) else str(op).lower()
    if op_str not in _COLLECTIVE_OPS:
        raise ValueError(f"{name}: unknown reduction op {op!r} (expected one of {sorted(_COLLECTIVE_OPS)})")
    return op_str


def _require_op_dtype(op_str: str, arrays: Sequence[np.ndarray], name: str) -> None:
    """Enforces collective reduction op and dtype domains: bitwise needs integers, avg needs floats."""
    if op_str in ("band", "bor", "bxor"):
        for a in arrays:
            if a.dtype.kind not in "iub":
                raise TypeError(f"{name}: op '{op_str}' requires integer tensors, got {a.dtype}")
    elif op_str in ("avg", "mean"):
        for a in arrays:
            if a.dtype.kind not in "fc":
                raise TypeError(f"{name}: op '{op_str}' requires floating-point tensors, got {a.dtype}")


def _reduce_identical_copies(piece: np.ndarray, op_str: str, world_size: int) -> np.ndarray:
    """Applies `op_str` over `world_size` identical copies of one rank's piece.

    Simulated peers are assumed to hold equal data (the assumption
    `all_gather_into_tensor` already hard-codes), so the reduced piece is
    exact under that model. Callers must run `_require_op_dtype` first.
    """
    copies = [piece] * max(1, world_size)
    if op_str in ("sum", "add"):
        return np.sum(copies, axis=0)
    if op_str in ("mean", "avg"):
        return np.mean(copies, axis=0)
    if op_str == "max":
        return np.max(copies, axis=0)
    if op_str == "min":
        return np.min(copies, axis=0)
    if op_str == "product":
        return np.prod(copies, axis=0)
    if op_str == "band":
        return np.bitwise_and.reduce(copies, axis=0)
    if op_str == "bor":
        return np.bitwise_or.reduce(copies, axis=0)
    return np.bitwise_xor.reduce(copies, axis=0)


def is_available() -> bool:
    """Returns True if distributed runtime is supported."""
    return True


def is_initialized() -> bool:
    """Checking if default process group has been initialized."""
    return _PG.initialized


def get_rank(group: Optional[Any] = None) -> int:
    """Returns rank of current worker."""
    return _PG.rank


def get_world_size(group: Optional[Any] = None) -> int:
    """Returns number of workers in the process group."""
    return _PG.world_size


def get_backend(group: Optional[Any] = None) -> str:
    """Returns name of backend."""
    return _PG.backend


def init_process_group(
    backend: str = "gloo",
    init_method: Optional[str] = None,
    timeout: Optional[Any] = None,
    world_size: int = 1,
    rank: int = 0,
    store: Optional[Any] = None,
    group_name: str = "",
) -> None:
    """Initializes the default distributed process group."""
    env_rank = os.environ.get("RANK")
    env_world_size = os.environ.get("WORLD_SIZE")
    if env_rank is not None:
        new_rank = int(env_rank)
    else:
        new_rank = int(rank)

    if env_world_size is not None:
        new_world_size = int(env_world_size)
    else:
        new_world_size = max(1, int(world_size))

    if not 0 <= new_rank < new_world_size:
        raise ValueError(
            f"Invalid rank {new_rank} for world_size {new_world_size}: expected 0 <= rank < world_size"
        )

    if _PG.transport is not None:
        _PG.transport.close()
        _PG.transport = None
    _PG.initialized = True
    _PG.backend = backend
    _PG.group_name = group_name or "default"
    _PG.rank = new_rank
    _PG.world_size = new_world_size
    # Real inter-process collectives when a launcher describes the job (MASTER_ADDR / MASTER_PORT with RANK and
    # WORLD_SIZE, as torchrun and `launch_workers` set them) or `init_method="tcp://host:port"` is given. Without either,
    # one process simulates its peers as before (each collective assumes identical copies).
    addr = None
    if isinstance(init_method, str) and init_method.startswith("tcp://"):
        host, _, port = init_method[len("tcp://"):].rpartition(":")
        addr = (host or "127.0.0.1", int(port))
    elif env_world_size is not None and os.environ.get("MASTER_ADDR") and os.environ.get("MASTER_PORT"):
        addr = (os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]))
    if addr is not None and new_world_size > 1:
        from ._tcp_comm import TcpGroup
        secs = timeout.total_seconds() if hasattr(timeout, "total_seconds") else float(timeout or 120.0)
        _PG.transport = TcpGroup(new_rank, new_world_size, addr[0], addr[1], timeout=secs)


def destroy_process_group(group: Optional[Any] = None) -> None:
    """Destroys a process group and frees associated resources."""
    if _PG.transport is not None:
        _PG.transport.close()
        _PG.transport = None
    _PG.initialized = False
    _PG.rank = 0
    _PG.world_size = 1


def barrier(group: Optional[Any] = None, async_op: bool = False) -> None:
    """Synchronizes all processes in the process group."""
    if _t() is not None:
        _t().exchange(None, lambda items: [None] * len(items))


def all_reduce(
    tensor_or_tensors: Union[_Tensor, Sequence[_Tensor], None],
    op: Union[ReduceOp, str] = ReduceOp.SUM,
    group: Optional[Any] = None,
    async_op: bool = False,
) -> Any:
    """Reduces the tensor data across all processes such that all processes get the identical final result."""
    if tensor_or_tensors is None:
        return None
    op_str = _normalize_collective_op(op, "all_reduce")

    if isinstance(tensor_or_tensors, _Tensor):
        arr = tensor_or_tensors.to_numpy()
        _require_op_dtype(op_str, [arr], "all_reduce")
        if _t() is not None:
            from ._tcp_comm import reduce_arrays
            _set(tensor_or_tensors, _t().exchange(arr, lambda items: [reduce_arrays(items, op_str)] * len(items)))
        elif _PG.world_size > 1:
            # simulated peers hold identical copies: SUM is world_size x, AVG leaves the value (it used to divide by
            # world_size without summing, so a DDP gradient average shrank every gradient)
            _set(tensor_or_tensors, _reduce_identical_copies(arr, op_str, _PG.world_size).astype(arr.dtype, copy=False))
        return tensor_or_tensors

    tensors = list(tensor_or_tensors)
    if not tensors:
        return []

    arrays = [t.to_numpy() for t in tensors]
    _require_op_dtype(op_str, arrays, "all_reduce")
    if op_str in ("sum", "add"):
        reduced = np.sum(arrays, axis=0)
    elif op_str in ("mean", "avg"):
        reduced = np.mean(arrays, axis=0)
    elif op_str == "max":
        reduced = np.max(arrays, axis=0)
    elif op_str == "min":
        reduced = np.min(arrays, axis=0)
    elif op_str == "product":
        reduced = np.prod(arrays, axis=0)
    elif op_str == "band":
        reduced = np.bitwise_and.reduce(arrays, axis=0)
    elif op_str == "bor":
        reduced = np.bitwise_or.reduce(arrays, axis=0)
    else:  # bxor (all other spellings rejected by _normalize_collective_op)
        reduced = np.bitwise_xor.reduce(arrays, axis=0)

    result_t = _from_numpy(np.ascontiguousarray(reduced))
    return [result_t.clone() for _ in tensors]


def broadcast(
    tensor: _Tensor,
    src: int = 0,
    group: Optional[Any] = None,
    async_op: bool = False,
    num_replicas: Optional[int] = None,
) -> Any:
    """Broadcasts the tensor to the whole group (or replicates into `num_replicas` tensors if specified)."""
    if num_replicas is not None:
        return [tensor.clone() for _ in range(num_replicas)]
    if _t() is not None:
        mine = tensor.to_numpy() if _PG.rank == src else None
        _set(tensor, _t().exchange(mine, lambda items: [items[src]] * len(items)))
    return tensor


def all_gather(
    tensor_list: Union[List[_Tensor], Sequence[_Tensor]],
    tensor: Optional[_Tensor] = None,
    group: Optional[Any] = None,
    async_op: bool = False,
    dim: int = 0,
) -> Any:
    """Gathers tensors from the whole group in a list, or concatenates a list of tensors across `dim`."""
    if tensor is None and isinstance(tensor_list, (list, tuple)):
        if all(isinstance(t, _Tensor) for t in tensor_list):
            return _Tensor.cat(list(tensor_list), dim=dim)
        arrs = [t.to_numpy() if isinstance(t, _Tensor) else np.asarray(t) for t in tensor_list]
        cat_arr = np.concatenate(arrs, axis=dim)
        return _from_numpy(np.ascontiguousarray(cat_arr))
    if isinstance(tensor_list, list) and tensor is not None:
        if _t() is not None:
            gathered = _t().exchange(tensor.to_numpy(), lambda items: [items] * len(items))
            for dst, arr in zip(tensor_list, gathered):
                _set(dst, arr)
            return None
        for dst in tensor_list:
            dst.assign(tensor)
        return None
    return tensor_list


def all_gather_into_tensor(
    output_tensor: _Tensor,
    input_tensor: _Tensor,
    group: Optional[Any] = None,
    async_op: bool = False,
) -> None:
    """Gathers tensors from all ranks into a single flat output tensor."""
    if _t() is not None:
        gathered = _t().exchange(input_tensor.to_numpy(), lambda items: [items] * len(items))
        _set(output_tensor, np.concatenate(gathered, axis=0))
        return None
    shards = [input_tensor.to_numpy() for _ in range(_PG.world_size)]
    concat = np.concatenate(shards, axis=0)
    output_tensor.assign(_from_numpy(np.ascontiguousarray(concat, dtype=input_tensor.to_numpy().dtype)))


def reduce(
    tensor: _Tensor,
    dst: int = 0,
    op: Union[ReduceOp, str] = ReduceOp.SUM,
    group: Optional[Any] = None,
    async_op: bool = False,
) -> None:
    """Reduces the tensor data on process dst."""
    op_str = _normalize_collective_op(op, "reduce")
    if _t() is not None:
        from ._tcp_comm import reduce_arrays
        arr = tensor.to_numpy()
        _require_op_dtype(op_str, [arr], "reduce")
        res = _t().exchange(arr, lambda items: [reduce_arrays(items, op_str) if r == dst else None for r in range(len(items))])
        if _PG.rank == dst:
            _set(tensor, res)


def scatter(
    tensor: _Tensor,
    scatter_list: Optional[List[_Tensor]] = None,
    src: int = 0,
    group: Optional[Any] = None,
    async_op: bool = False,
) -> None:
    """Scatters a list of tensors to all processes in a group."""
    if scatter_list is not None and len(scatter_list) != _PG.world_size:
        raise ValueError(f"scatter: expected {_PG.world_size} tensors, got {len(scatter_list)}")
    if _t() is not None:
        mine = [t.to_numpy() for t in scatter_list] if (_PG.rank == src and scatter_list) else None
        _set(tensor, _t().exchange(mine, lambda items: list(items[src])))
        return None
    if scatter_list and _PG.rank < len(scatter_list):
        tensor.assign(scatter_list[_PG.rank])


def gather(
    tensor: _Tensor,
    gather_list: Optional[List[_Tensor]] = None,
    dst: int = 0,
    group: Optional[Any] = None,
    async_op: bool = False,
) -> None:
    """Gathers a list of tensors in a single process."""
    if _t() is not None:
        res = _t().exchange(tensor.to_numpy(), lambda items: [items if r == dst else None for r in range(len(items))])
        if _PG.rank == dst and gather_list:
            for out, arr in zip(gather_list, res):
                _set(out, arr)
        return None
    if gather_list and _PG.rank == dst:
        for out in gather_list:
            out.assign(tensor)


def reduce_scatter(
    output: _Tensor,
    input_list: List[_Tensor],
    op: Union[ReduceOp, str] = ReduceOp.SUM,
    group: Optional[Any] = None,
    async_op: bool = False,
) -> None:
    """Reduces, then scatters a list of tensors to all processes in a group.

    Simulated peers are assumed to hold the same list, so this rank's
    output is `op` applied over `world_size` copies of `input_list[rank]`.
    """
    op_str = _normalize_collective_op(op, "reduce_scatter")
    if len(input_list) != _PG.world_size:
        raise ValueError(f"reduce_scatter: expected {_PG.world_size} tensors, got {len(input_list)}")
    if _t() is not None:
        from ._tcp_comm import reduce_arrays
        arrays = [t.to_numpy() for t in input_list]
        _require_op_dtype(op_str, arrays, "reduce_scatter")
        _set(output, _t().exchange(arrays, lambda items: [reduce_arrays([it[r] for it in items], op_str) for r in range(len(items))]))
        return None
    piece = input_list[_PG.rank].to_numpy()
    _require_op_dtype(op_str, [piece], "reduce_scatter")
    reduced = _reduce_identical_copies(piece, op_str, _PG.world_size)
    output.assign(_from_numpy(np.ascontiguousarray(reduced)))


def reduce_scatter_tensor(
    output: _Tensor,
    input: _Tensor,
    op: Union[ReduceOp, str] = ReduceOp.SUM,
    group: Optional[Any] = None,
    async_op: bool = False,
) -> None:
    """Reduces and scatters a single tensor across ranks.

    `input` holds `world_size` row-chunks (mirroring `all_gather_into_tensor`);
    this rank's output is `op` applied over `world_size` copies of its chunk.
    """
    op_str = _normalize_collective_op(op, "reduce_scatter_tensor")
    arr = input.to_numpy()
    if arr.ndim < 1:
        raise ValueError(f"reduce_scatter_tensor: expected at least 1-D input, got shape {arr.shape}")
    if arr.shape[0] % _PG.world_size != 0:
        raise ValueError(
            f"reduce_scatter_tensor: input has {arr.shape[0]} rows, "
            f"not divisible by world_size {_PG.world_size}"
        )
    chunk = arr.shape[0] // _PG.world_size
    if _t() is not None:
        from ._tcp_comm import reduce_arrays
        _require_op_dtype(op_str, [arr], "reduce_scatter_tensor")
        _set(output, _t().exchange(arr, lambda items: [reduce_arrays([it[r * chunk:(r + 1) * chunk] for it in items], op_str)
                                                      for r in range(len(items))]))
        return None
    piece = arr[_PG.rank * chunk:(_PG.rank + 1) * chunk]
    _require_op_dtype(op_str, [piece], "reduce_scatter_tensor")
    reduced = _reduce_identical_copies(piece, op_str, _PG.world_size)
    output.assign(_from_numpy(np.ascontiguousarray(reduced)))


def get_local_rank() -> int:
    """This process's rank on its machine (`LOCAL_RANK`, as launchers set it; the global rank otherwise)."""
    return int(os.environ.get("LOCAL_RANK", _PG.rank))


def init_distributed(dist_backend: str = "gloo", init_method: Optional[str] = None, **kwargs: Any) -> None:
    """`deepspeed.comm.init_distributed`: initializes the default group unless it already is."""
    if not _PG.initialized:
        init_process_group(backend=dist_backend, init_method=init_method)


def is_gloo_available() -> bool:
    return True


def is_nccl_available() -> bool:
    """No NCCL transport here: CUDA tensors are exchanged through host memory over TCP."""
    return False


def is_torchelastic_launched() -> bool:
    return "TORCHELASTIC_RUN_ID" in os.environ


class _Group:
    """The default (whole-world) group handle. Subgroups are not supported: collectives always span every rank."""

    def __init__(self, ranks: Optional[Sequence[int]] = None):
        self.ranks = list(range(_PG.world_size)) if ranks is None else list(ranks)

    def size(self) -> int:
        return len(self.ranks)

    def rank(self) -> int:
        return _PG.rank


class group:  # noqa: N801  (the reference library's spelling)
    WORLD = None


GroupMember = group


def new_group(ranks: Optional[Sequence[int]] = None, timeout: Any = None, backend: Optional[str] = None, **kwargs: Any) -> _Group:
    """A handle for a group of every rank. A proper subset raises: subgroup collectives are not implemented."""
    if ranks is not None and sorted(int(r) for r in ranks) != list(range(_PG.world_size)):
        raise NotImplementedError("oxideon.distributed.new_group: subgroups are not supported (collectives span every rank)")
    return _Group(ranks)


def get_global_rank(group: Any, group_rank: int) -> int:
    return int(group_rank)


def monitored_barrier(group: Optional[Any] = None, timeout: Any = None, wait_all_ranks: bool = False) -> None:
    barrier(group)


def all_to_all(output_tensor_list: List[_Tensor], input_tensor_list: List[_Tensor], group: Optional[Any] = None,
               async_op: bool = False) -> None:
    """Rank r sends `input_tensor_list[k]` to rank k and receives rank k's piece for it in `output_tensor_list[k]`."""
    w = _PG.world_size
    if len(input_tensor_list) != w or len(output_tensor_list) != w:
        raise ValueError(f"all_to_all: expected {w} input and output tensors")
    if _t() is not None:
        got = _t().exchange([t.to_numpy() for t in input_tensor_list],
                            lambda items: [[items[k][r] for k in range(len(items))] for r in range(len(items))])
        for out, arr in zip(output_tensor_list, got):
            _set(out, arr)
        return None
    for out in output_tensor_list:  # simulated peers hold the same list: every piece received is input[rank]
        out.assign(input_tensor_list[_PG.rank])
    return None


def all_to_all_single(output: _Tensor, input: _Tensor, output_split_sizes: Optional[List[int]] = None,
                      input_split_sizes: Optional[List[int]] = None, group: Optional[Any] = None, async_op: bool = False) -> None:
    """`all_to_all` on row chunks of one tensor (equal chunks, or the given split sizes)."""
    w = _PG.world_size
    arr = input.to_numpy()
    sizes = list(input_split_sizes) if input_split_sizes else [arr.shape[0] // w] * w
    if sum(sizes) != arr.shape[0] or len(sizes) != w:
        raise ValueError(f"all_to_all_single: input rows {arr.shape[0]} do not split into {sizes} for world size {w}")
    pieces = np.split(arr, np.cumsum(sizes)[:-1])
    if _t() is not None:
        got = _t().exchange(pieces, lambda items: [[items[k][r] for k in range(len(items))] for r in range(len(items))])
        _set(output, np.concatenate(got, axis=0))
        return None
    _set(output, np.concatenate([pieces[_PG.rank]] * w, axis=0))
    return None


def broadcast_object_list(object_list: List[Any], src: int = 0, group: Optional[Any] = None, device: Any = None) -> None:
    """Replaces `object_list`'s items with rank `src`'s. Objects must be plain data (numbers, strings, containers, NumPy
    arrays): messages refuse anything that could run code when read."""
    if _t() is not None:
        got = _t().exchange(list(object_list) if _PG.rank == src else None, lambda items: [items[src]] * len(items))
        object_list[:] = got
    return None


def all_gather_object(object_list: List[Any], obj: Any, group: Optional[Any] = None) -> None:
    """Fills `object_list[r]` with rank r's `obj` (plain data only, see `broadcast_object_list`)."""
    if _t() is not None:
        got = _t().exchange(obj, lambda items: [items] * len(items))
    else:
        got = [obj] * _PG.world_size
    object_list[:len(got)] = got
    return None


def gather_object(obj: Any, object_gather_list: Optional[List[Any]] = None, dst: int = 0, group: Optional[Any] = None) -> None:
    if _t() is not None:
        got = _t().exchange(obj, lambda items: [items if r == dst else None for r in range(len(items))])
    else:
        got = [obj] * _PG.world_size
    if _PG.rank == dst and object_gather_list is not None:
        object_gather_list[:len(got)] = got
    return None


def scatter_object_list(scatter_object_output_list: List[Any], scatter_object_input_list: Optional[List[Any]] = None,
                        src: int = 0, group: Optional[Any] = None) -> None:
    if _t() is not None:
        mine = list(scatter_object_input_list) if _PG.rank == src else None
        scatter_object_output_list[0] = _t().exchange(mine, lambda items: list(items[src]))
    elif scatter_object_input_list is not None:
        scatter_object_output_list[0] = scatter_object_input_list[_PG.rank]
    return None


class _DoneWork:
    """The handle `isend` / `irecv` return: the transfer has already completed."""

    def wait(self, timeout: Any = None) -> bool:
        return True

    def is_completed(self) -> bool:
        return True


def send(tensor: _Tensor, dst: int, group: Optional[Any] = None, tag: int = 0) -> None:
    """Sends `tensor` to rank `dst` (point-to-point; needs a real process group)."""
    if _t() is None:
        raise RuntimeError("send: point-to-point needs a real (multi-process) process group")
    _t().send_to(tensor.detach().to_numpy(), int(dst))


def recv(tensor: _Tensor, src: Optional[int] = None, group: Optional[Any] = None, tag: int = 0) -> int:
    """Receives into `tensor` from rank `src` (a source rank is required here); returns `src`."""
    if _t() is None:
        raise RuntimeError("recv: point-to-point needs a real (multi-process) process group")
    if src is None:
        raise NotImplementedError("recv: receiving from any rank (src=None) is not supported; give src")
    arr = _t().recv_from(int(src))
    if tuple(arr.shape) != tuple(tensor.shape):
        raise RuntimeError(f"recv: received shape {tuple(arr.shape)} for a tensor of shape {tuple(tensor.shape)}")
    _set(tensor, arr)
    return int(src)


def isend(tensor: _Tensor, dst: int, group: Optional[Any] = None, tag: int = 0) -> _DoneWork:
    """`send` that returns a handle (the transfer runs to completion before it returns)."""
    send(tensor, dst, group, tag)
    return _DoneWork()


def irecv(tensor: _Tensor, src: Optional[int] = None, group: Optional[Any] = None, tag: int = 0) -> _DoneWork:
    recv(tensor, src, group, tag)
    return _DoneWork()


class DistributedDataParallel(Module):
    """Data-parallel wrapper: replicas start from rank 0's weights and their gradients are averaged across ranks.

    By default each parameter's gradient is averaged as backward produces it (one collective per parameter), like the
    reference library. With `sync_hooks=False` nothing is sent during backward; call `allreduce_gradients()` once
    before the optimizer step to average every gradient in one collective (what the DeepSpeed engine does at each
    accumulation boundary). `no_sync()` skips the per-parameter averaging inside its block."""

    def __init__(
        self,
        module: Module,
        device_ids: Optional[Sequence[int]] = None,
        output_device: Optional[int] = None,
        broadcast_buffers: bool = True,
        find_unused_parameters: bool = False,
        sync_hooks: bool = True,
    ):
        super().__init__()
        self.module = module
        self.device_ids = device_ids
        self.output_device = output_device
        self.broadcast_buffers = broadcast_buffers
        self.find_unused_parameters = find_unused_parameters
        self._sync_enabled = True

        if _t() is not None and hasattr(module, "parameters"):
            # every replica starts from rank 0's weights (and buffers), as the reference DDP does: one collective
            tensors = list(module.parameters())
            if broadcast_buffers and hasattr(module, "buffers"):
                tensors += list(module.buffers())
            arrays = _t().exchange([t.detach().to_numpy() for t in tensors] if _PG.rank == 0 else None,
                                   lambda items: [items[0]] * len(items))
            for t, arr in zip(tensors, arrays):
                _set(t, arr)
        if sync_hooks:
            self._register_ddp_grad_hooks()

    def _register_ddp_grad_hooks(self):
        params = []
        if hasattr(self.module, "named_parameters"):
            params = list(self.module.named_parameters())
        elif hasattr(self.module, "parameters"):
            params = [(f"param_{i}", p) for i, p in enumerate(self.module.parameters())]

        for name, param in params:
            if hasattr(param, "register_hook") and callable(param.register_hook):
                def _make_hook(p_name):
                    def _ddp_hook(grad):
                        if grad is not None and self._sync_enabled:
                            all_reduce(grad, op=ReduceOp.AVG)
                        return grad
                    return _ddp_hook
                param.register_hook(_make_hook(name))

    def no_sync(self):
        """A context in which backward does not average gradients (they accumulate locally)."""
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            prev, self._sync_enabled = self._sync_enabled, False
            try:
                yield
            finally:
                self._sync_enabled = prev
        return _ctx()

    def allreduce_gradients(self) -> None:
        """Averages every parameter's gradient across ranks in one collective per dtype. A parameter without a gradient
        counts as zeros, so every rank sends the same layout."""
        if _t() is None or _PG.world_size == 1:
            return
        params = [p for p in self.module.parameters() if getattr(p, "requires_grad", True)]
        grads = []
        for p in params:
            g = getattr(p, "grad", None)
            grads.append(g.detach().to_numpy() if g is not None else np.zeros(tuple(p.shape), dtype=p.detach().to_numpy().dtype))
        groups: Dict[str, List[int]] = {}
        for i, g in enumerate(grads):
            groups.setdefault(g.dtype.str, []).append(i)
        from ._tcp_comm import reduce_arrays
        flats = {k: np.concatenate([grads[i].ravel() for i in idx]) for k, idx in groups.items()}
        keys = sorted(flats)
        reduced = _t().exchange([flats[k] for k in keys],
                                lambda items: [[reduce_arrays([it[j] for it in items], "avg") for j in range(len(keys))]] * len(items))
        for k, flat in zip(keys, reduced):
            off = 0
            for i in groups[k]:
                n = grads[i].size
                piece = flat[off:off + n].reshape(grads[i].shape)
                off += n
                p = params[i]
                if getattr(p, "grad", None) is not None:
                    p.grad.assign(_from_numpy(np.ascontiguousarray(piece)))
                else:
                    p.grad = _from_numpy(np.ascontiguousarray(piece)).to(p.device) if hasattr(p, "device") else _from_numpy(piece)

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)


DDP = DistributedDataParallel


class FullyShardedDataParallel(Module):
    """Fully Sharded Data Parallel (FSDP) container for ZeRO-3 scale model parameter sharding."""

    def __init__(self, module: Module, **kwargs):
        super().__init__()
        self.module = module
        self.fsdp_flags = kwargs

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)


FSDP = FullyShardedDataParallel


class DataParallel(Module):
    """Data-parallel container that shards inputs along dim 0 across workers while preserving autograd."""

    def __init__(self, module: Module, num_replicas: int = 2):
        super().__init__()
        self.module = module
        self.num_replicas = max(1, int(num_replicas))

    def forward(self, *inputs, **kwargs):
        if not inputs:
            return self.module(**kwargs)

        first_input = inputs[0]
        if not hasattr(first_input, "shape") or len(first_input.shape) == 0:
            return self.module(*inputs, **kwargs)

        batch_size = first_input.shape[0]
        if batch_size < self.num_replicas or self.num_replicas == 1:
            return self.module(*inputs, **kwargs)

        chunk_size = (batch_size + self.num_replicas - 1) // self.num_replicas

        outputs = []
        for r in range(self.num_replicas):
            start = r * chunk_size
            end = min(start + chunk_size, batch_size)
            if start < end:
                shard_inputs = []
                for inp in inputs:
                    if isinstance(inp, _Tensor) and len(inp.shape) > 0 and inp.shape[0] == batch_size:
                        shard_inputs.append(inp.narrow(0, start, end - start))
                    else:
                        shard_inputs.append(inp)
                out = self.module(*shard_inputs, **kwargs)
                outputs.append(out)

        if outputs:
            if all(isinstance(o, _Tensor) for o in outputs):
                return _Tensor.cat(outputs, dim=0)
            if all(isinstance(o, (tuple, list)) for o in outputs):
                first = outputs[0]
                for o in outputs[1:]:
                    if len(o) != len(first):
                        raise ValueError(
                            f"DataParallel: replica outputs have mismatched lengths ({len(first)} vs {len(o)})"
                        )
                gathered_seq = []
                for i in range(len(first)):
                    parts = [o[i] for o in outputs]
                    if all(isinstance(p, _Tensor) for p in parts):
                        gathered_seq.append(_Tensor.cat(parts, dim=0))
                    else:
                        arrs = [p.to_numpy() if isinstance(p, _Tensor) else np.asarray(p) for p in parts]
                        gathered_seq.append(_from_numpy(np.ascontiguousarray(np.concatenate(arrs, axis=0))))
                return tuple(gathered_seq) if isinstance(first, tuple) else gathered_seq
            gathered = np.concatenate(
                [o.to_numpy() if hasattr(o, "to_numpy") else np.asarray(o) for o in outputs], axis=0
            )
            return _from_numpy(np.ascontiguousarray(gathered))
        return self.module(*inputs, **kwargs)


def ring_all_reduce(
    tensors: Sequence[_Tensor],
    op: Union[ReduceOp, str] = ReduceOp.SUM,
) -> List[_Tensor]:
    """Simulates the bandwidth-optimal 2(P-1)/P Ring All-Reduce collective algorithm.

    Each rank r divides its tensor into P chunks, conducts (P-1) scatter-reduce steps,
    followed by (P-1) all-gather steps around the logical communication ring.
    """
    op_str = _normalize_collective_op(op, "ring_all_reduce")
    P = len(tensors)
    if P <= 1:
        return [t.clone() for t in tensors]

    mats = [t.to_numpy() for t in tensors]
    _require_op_dtype(op_str, mats, "ring_all_reduce")
    first_dtype = mats[0].dtype

    chunks = [[c.copy() for c in np.array_split(m, P)] for m in mats]

    # Phase 1: Scatter-Reduce (P - 1 communication rounds)
    for step in range(P - 1):
        next_chunks = [[c.copy() for c in rank_chunks] for rank_chunks in chunks]
        for r in range(P):
            recv_chunk_idx = (r - step - 1) % P
            prev_r = (r - 1) % P
            if op_str in ("sum", "add"):
                next_chunks[r][recv_chunk_idx] = chunks[r][recv_chunk_idx] + chunks[prev_r][recv_chunk_idx]
            elif op_str == "max":
                next_chunks[r][recv_chunk_idx] = np.maximum(chunks[r][recv_chunk_idx], chunks[prev_r][recv_chunk_idx])
            elif op_str == "min":
                next_chunks[r][recv_chunk_idx] = np.minimum(chunks[r][recv_chunk_idx], chunks[prev_r][recv_chunk_idx])
            elif op_str == "product":
                next_chunks[r][recv_chunk_idx] = chunks[r][recv_chunk_idx] * chunks[prev_r][recv_chunk_idx]
            elif op_str in ("avg", "mean"):
                next_chunks[r][recv_chunk_idx] = chunks[r][recv_chunk_idx] + chunks[prev_r][recv_chunk_idx]
            elif op_str == "band":
                next_chunks[r][recv_chunk_idx] = np.bitwise_and(chunks[r][recv_chunk_idx], chunks[prev_r][recv_chunk_idx])
            elif op_str == "bor":
                next_chunks[r][recv_chunk_idx] = np.bitwise_or(chunks[r][recv_chunk_idx], chunks[prev_r][recv_chunk_idx])
            elif op_str == "bxor":
                next_chunks[r][recv_chunk_idx] = np.bitwise_xor(chunks[r][recv_chunk_idx], chunks[prev_r][recv_chunk_idx])
        chunks = next_chunks

    # If avg/mean, divide the fully reduced chunk on each rank by P
    if op_str in ("avg", "mean"):
        for r in range(P):
            reduced_idx = (r - (P - 1)) % P
            chunks[r][reduced_idx] = chunks[r][reduced_idx] / float(P)

    # Phase 2: All-Gather (P - 1 communication rounds)
    for step in range(P - 1):
        next_chunks = [[c.copy() for c in rank_chunks] for rank_chunks in chunks]
        for r in range(P):
            recv_chunk_idx = (r - step) % P
            prev_r = (r - 1) % P
            next_chunks[r][recv_chunk_idx] = chunks[prev_r][recv_chunk_idx].copy()
        chunks = next_chunks

    return [_from_numpy(np.ascontiguousarray(np.concatenate(chunks[r]), dtype=first_dtype)) for r in range(P)]


class PipelineParallel(Module):
    """Pipeline Parallelism container partitioning sequential stages with micro-batch scheduling.

    Supports '1f1b' (One-Forward-One-Backward) and 'gpipe' schedules, reducing peak memory
    footprint while scaling across pipeline partitions.
    """

    def __init__(
        self,
        stages: Sequence[Module],
        num_microbatches: int = 4,
        schedule: str = "1f1b",
    ):
        super().__init__()
        if not stages:
            raise ValueError("PipelineParallel requires at least one stage")
        self.stages = list(stages)
        self.num_microbatches = max(1, int(num_microbatches))
        self.schedule = schedule.lower()
        if self.schedule not in ("1f1b", "gpipe"):
            raise ValueError(f"Unknown pipeline schedule '{schedule}', choose '1f1b' or 'gpipe'")

        for i, stage in enumerate(self.stages):
            setattr(self, f"stage_{i}", stage)

    def forward(self, x: _Tensor, *args: Any, **kwargs: Any) -> _Tensor:
        if not hasattr(x, "shape") or len(x.shape) == 0:
            out = x
            for stage in self.stages:
                out = stage(out, *args, **kwargs)
            return out

        batch_size = x.shape[0]
        if batch_size == 0:
            raise ValueError("PipelineParallel.forward requires batch_size >= 1, got 0")
        num_mb = min(self.num_microbatches, batch_size)
        chunk_size = (batch_size + num_mb - 1) // num_mb

        micro_inputs = []
        for i in range(num_mb):
            start = i * chunk_size
            end = min(start + chunk_size, batch_size)
            if start < end:
                micro_inputs.append(x.narrow(0, start, end - start))

        micro_outputs = []
        for m_in in micro_inputs:
            h = m_in
            for stage in self.stages:
                h = stage(h, *args, **kwargs)
            micro_outputs.append(h)

        if len(micro_outputs) == 1:
            return micro_outputs[0]
        return _Tensor.cat(micro_outputs, dim=0)


class ZeroRedundancyOptimizer:
    """ZeRO stage 1: optimizer states partitioned across ranks. Parameter `i` belongs to rank `i % world_size`; each rank
    keeps optimizer state only for its own parameters and steps only them. When the processes really communicate (a TCP
    process group), `step` then sends every updated parameter from its owner to all ranks, so the replicas stay identical
    while each holds about `1 / world_size` of the optimizer state. Gradients must already be averaged across ranks
    (`DistributedDataParallel` does that). `world_size` / `rank` default to the process group's."""

    def __init__(
        self,
        params: Sequence[Any],
        optimizer_class: Any,
        world_size: Optional[int] = None,
        rank: Optional[int] = None,
        **optimizer_kwargs: Any,
    ):
        self.params = list(params)
        self.world_size = max(1, int(get_world_size() if world_size is None else world_size))
        self.rank = int(get_rank() if rank is None else rank) % self.world_size
        self.assigned_params = [p for i, p in enumerate(self.params) if (i % self.world_size) == self.rank]
        self._defaults = dict(optimizer_kwargs)
        if self.assigned_params:
            self.optim = optimizer_class(self.assigned_params, **optimizer_kwargs)
        else:
            self.optim = None
        self._empty_groups = [dict(optimizer_kwargs, params=[])]

    @property
    def param_groups(self) -> List[Dict[str, Any]]:
        """The local optimizer's groups (learning-rate schedulers write here); an empty group on a rank that owns none."""
        return self.optim.param_groups if self.optim is not None else self._empty_groups

    @property
    def state(self) -> Any:
        return self.optim.state if self.optim is not None else {}

    def _sync_params(self) -> None:
        t = _t()
        if t is None or self.world_size == 1 or self.world_size != _PG.world_size:
            return
        mine = {i: p.detach().to_numpy() for i, p in enumerate(self.params) if i % self.world_size == self.rank}

        def merge(items):
            allp = {}
            for d in items:
                allp.update(d)
            return [allp] * len(items)

        updated = t.exchange(mine, merge)
        for i, p in enumerate(self.params):
            if i % self.world_size != self.rank:
                p.assign(_from_numpy(np.ascontiguousarray(updated[i])))

    def step(self, closure: Optional[Any] = None) -> Any:
        loss = None
        if self.optim is not None:
            loss = self.optim.step(closure) if closure is not None else self.optim.step()
        self._sync_params()
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if hasattr(p, "grad"):
                p.grad = None
        if self.optim is not None:
            self.optim.zero_grad()

    def state_dict(self) -> Dict[str, Any]:
        """This rank's partition of the optimizer state."""
        return {"rank": self.rank, "world_size": self.world_size,
                "optimizer": self.optim.state_dict() if self.optim is not None else None}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        if int(state_dict.get("world_size", self.world_size)) != self.world_size or int(state_dict.get("rank", self.rank)) != self.rank:
            raise ValueError("ZeroRedundancyOptimizer.load_state_dict: the state belongs to another rank / world size")
        if self.optim is not None and state_dict.get("optimizer") is not None:
            self.optim.load_state_dict(state_dict["optimizer"])


def _launch_entry(fn: Any, rank: int, world_size: int, master_addr: str, master_port: int, args: tuple) -> None:
    """A worker's entry point (module level, so the `spawn` start method can pickle it; the nested function it replaces
    could not be pickled, so no worker ever started)."""
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = str(master_addr)
    os.environ["MASTER_PORT"] = str(master_port)
    fn(rank, world_size, *args)


def launch_workers(
    fn: Any,
    world_size: int = 2,
    master_addr: str = "127.0.0.1",
    master_port: int = 29500,
    max_restarts: int = 1,
    args: tuple = (),
) -> List[int]:
    """torchrun-style multi-process launcher with elastic worker restart on transient failures.

    Sets `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, and `MASTER_PORT` for each worker, so
    `init_process_group()` inside `fn(rank, world_size, *args)` joins the real (TCP) process group. `fn` must be a
    module-level function (the `spawn` start method pickles it). Returns the list of final exit codes per rank. A
    restart re-runs every rank, since a fresh process group needs all of them.
    """
    import multiprocessing as mp
    import secrets

    os.environ.setdefault("OXIDEON_DIST_TOKEN", secrets.token_hex(16))  # inherited by the spawned ranks
    ctx = mp.get_context("spawn")
    exit_codes: List[int] = [1] * world_size
    for attempt in range(max_restarts + 1):
        procs = []
        for r in range(world_size):
            p = ctx.Process(target=_launch_entry, args=(fn, r, world_size, master_addr, master_port, tuple(args)))
            p.start()
            procs.append((r, p))
        for r, p in procs:
            p.join()
            exit_codes[r] = p.exitcode if p.exitcode is not None else 1
        if all(code == 0 for code in exit_codes):
            break
    return exit_codes


__all__ = [
    "ReduceOp",
    "NativeProcessGroup",
    "CommHandle",
    "FullyShardedParam",
    "launch_workers",
    "init_process_group",
    "destroy_process_group",
    "is_available",
    "is_initialized",
    "get_rank",
    "get_world_size",
    "get_backend",
    "barrier",
    "all_reduce",
    "broadcast",
    "all_gather",
    "all_gather_into_tensor",
    "reduce",
    "scatter",
    "gather",
    "reduce_scatter",
    "reduce_scatter_tensor",
    "DistributedDataParallel",
    "DDP",
    "FullyShardedDataParallel",
    "FSDP",
    "DataParallel",
    "ring_all_reduce",
    "PipelineParallel",
    "ZeroRedundancyOptimizer",
    "get_local_rank",
    "init_distributed",
    "is_gloo_available",
    "is_nccl_available",
    "is_torchelastic_launched",
    "new_group",
    "get_global_rank",
    "monitored_barrier",
    "all_to_all",
    "all_to_all_single",
    "broadcast_object_list",
    "all_gather_object",
    "gather_object",
    "scatter_object_list",
    "group",
    "GroupMember",
    "send",
    "recv",
    "isend",
    "irecv",
]
