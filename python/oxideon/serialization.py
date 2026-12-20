"""Model serialization and checkpointing for Oxideon.

Provides `save_file` and `load_file` functions, sharded `.safetensors`
checkpointing (`save_sharded`, `load_sharded`), full model checkpointing via
`save` and `load`, header metadata inspection, and in-memory buffer serialization.
"""

from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import json
import os
import pickle
import tempfile
import weakref

from .oxideon import (
    Tensor,
    save_safetensors as _save_safetensors_raw,
    load_safetensors as _load_safetensors_raw,
    load_safetensors_metadata as _load_safetensors_metadata_raw,
    from_numpy,
)


# Globals a weights-only checkpoint may reference: containers, numpy array rebuilding and Tensor rebuilding. Anything
# else (os.system, eval, arbitrary classes) is refused, so load(weights_only=True) cannot run code from the file.
_SAFE_GLOBALS = frozenset({
    ("collections", "OrderedDict"),
    ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"), ("builtins", "set"),
    ("builtins", "frozenset"), ("builtins", "int"), ("builtins", "float"), ("builtins", "complex"),
    ("builtins", "str"), ("builtins", "bytes"), ("builtins", "bytearray"), ("builtins", "bool"),
    ("numpy", "dtype"), ("numpy", "ndarray"),
    ("numpy._core.numeric", "_frombuffer"), ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"), ("numpy.core.multiarray", "scalar"),
    ("oxideon.serialization", "_reconstruct_tensor"), ("oxideon", "_reconstruct_tensor"),
    ("oxideon.serialization", "_shared_tensor"),
})


class _WeightsOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _SAFE_GLOBALS:
            raise pickle.UnpicklingError(
                f"weights_only load refused global '{module}.{name}'; pass weights_only=False only for trusted files"
            )
        return super().find_class(module, name)


def _atomic_write_path(final_path: str) -> str:
    """A temp file next to `final_path`; write it fully, then os.replace() so a crash never leaves a torn file."""
    directory = os.path.dirname(final_path) or "."
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=os.path.splitext(final_path)[1], dir=directory)
    os.close(fd)
    return tmp


def _reconstruct_tensor(arr, requires_grad: bool = False, dtype: Optional[str] = None, device: Optional[str] = None):
    """Reconstruct an Oxideon Tensor from pickled NumPy data (`dtype` restores float16 / bfloat16, which NumPy
    carries as float32; `device` puts a GPU tensor back on its device; pickles written without them still load)."""
    t = from_numpy(arr)
    if dtype is not None and str(t.dtype) != dtype:
        t = t.to_dtype(dtype)
    if device is not None:
        try:
            t = t.to_device(device)
        except Exception as e:  # pickled on a GPU this machine does not have: keep the data, on the CPU
            import warnings
            warnings.warn(f"tensor pickled on {device!r} restored on the CPU: {e}", RuntimeWarning, stacklevel=2)
    if requires_grad:
        t = t.requires_grad_(True)
    return t


def _device_tag(t) -> Optional[str]:
    """`cuda:N` / `wgpu` for GPU tensors, None on the CPU."""
    dev = t.device
    kind = str(getattr(dev, "type", dev)).lower()
    if kind.startswith("cuda"):
        idx = getattr(dev, "index", None)
        return f"cuda:{idx if idx is not None else 0}"
    return "wgpu" if kind.startswith("wgpu") else None


class _TensorRecord:
    """One underlying tensor inside a pickle. A native layer hands out a new Python object on every `.weight`, so a
    model pickled with its optimizer (or with tied weights) came back with separate copies; every wrapper of one tensor
    now reduces to the same record, which `pickle` writes once. It reads the data when it is written."""

    __slots__ = ("tensor", "__weakref__")

    def __init__(self, tensor):
        self.tensor = tensor  # keeps the identity below from being reused while the record lives

    def fields(self):
        t = self.tensor
        return [t.detach().numpy(), bool(t.requires_grad), str(t.dtype), _device_tag(t)]

    def __reduce__(self):
        return (list, (self.fields(),))


_RECORDS: "weakref.WeakValueDictionary[int, _TensorRecord]" = weakref.WeakValueDictionary()


def _shared_tensor(record):
    """The tensor of a pickled record, built once and then reused by everything that referred to it."""
    if isinstance(record, _TensorRecord):  # `copy.copy` passes the record itself
        record = record.fields()
    if len(record) == 4:
        record.append(_reconstruct_tensor(*record))
    return record[4]


def _tensor_reduce(self):
    """Pickle support that keeps the exact dtype (the native reduction stored float16 / bfloat16 as float32) and the
    device: copy.deepcopy / copy.copy / pickle of a CUDA or wgpu tensor gave a CPU tensor, so a deep-copied GPU model
    (swa_utils.AveragedModel, EMA copies, target networks) lived on the CPU and failed beside the original."""
    if self.requires_grad:  # parameters: shared references must survive (state dicts hold detached tensors)
        record = _RECORDS.get(self._identity())
        if record is None:
            record = _RECORDS[self._identity()] = _TensorRecord(self)
        return (_shared_tensor, (record,))
    args = (self.detach().numpy(), bool(self.requires_grad), str(self.dtype))
    dev = _device_tag(self)
    return (_reconstruct_tensor, args + ((dev,) if dev else ()))


Tensor.__reduce__ = _tensor_reduce


# --- reading the reference library's zip checkpoints without importing it -------------------------------------
_TORCH_STORAGE_DTYPES = {
    "FloatStorage": "float32", "DoubleStorage": "float64", "HalfStorage": "float16", "BFloat16Storage": "bfloat16",
    "LongStorage": "int64", "IntStorage": "int32", "ShortStorage": "int16", "CharStorage": "int8",
    "ByteStorage": "uint8", "BoolStorage": "bool",
}


class _TorchStorageType:
    def __init__(self, name: str):
        self.dtype = _TORCH_STORAGE_DTYPES[name]


def _torch_rebuild_tensor(storage, storage_offset, size, stride, requires_grad=False, backward_hooks=None, metadata=None):
    import numpy as np
    arr, dtype = storage
    view = np.lib.stride_tricks.as_strided(arr[storage_offset:], shape=tuple(size),
                                           strides=tuple(s * arr.itemsize for s in stride)) if len(size) else arr[storage_offset:storage_offset + 1].reshape(())
    t = from_numpy(np.ascontiguousarray(view))
    if dtype == "bfloat16":  # carried as the top 16 bits of float32
        t = from_numpy(np.ascontiguousarray((np.asarray(view, dtype=np.uint32) << 16).view(np.float32))).to_dtype("bf16")
    if requires_grad:
        t.requires_grad_(True)
    return t


def _torch_rebuild_parameter(data, requires_grad=True, backward_hooks=None):
    if requires_grad:
        data.requires_grad_(True)
    return data


_TORCH_GLOBALS = {
    ("torch._utils", "_rebuild_tensor_v2"): _torch_rebuild_tensor,
    ("torch._utils", "_rebuild_tensor"): _torch_rebuild_tensor,
    ("torch._utils", "_rebuild_parameter"): _torch_rebuild_parameter,
    ("torch.nn.parameter", "Parameter"): _torch_rebuild_parameter,
}


def _is_torch_zip(f: Any) -> bool:
    import zipfile
    try:
        pos = f.tell() if hasattr(f, "tell") else None
        ok = zipfile.is_zipfile(f)
        if pos is not None:
            f.seek(pos)
        return ok
    except Exception:
        return False


def _load_torch_zip(f: Any) -> Any:
    """Reads a checkpoint written by the reference library's `save` (its zip format) into oxideon tensors, without
    importing that library. Only tensors, parameters, containers and plain values are rebuilt (weights only)."""
    import zipfile
    import numpy as np
    zf = zipfile.ZipFile(f)
    names = zf.namelist()
    pkl = [n for n in names if n.endswith("/data.pkl") or n == "data.pkl"]
    if not pkl:
        raise pickle.UnpicklingError("not a reference-library checkpoint (no data.pkl in the archive)")
    prefix = pkl[0][: -len("data.pkl")]
    big_endian = False
    if prefix + "byteorder" in names:
        big_endian = zf.read(prefix + "byteorder").decode().strip() == "big"
    cache: Dict[str, Any] = {}

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if (module, name) in _TORCH_GLOBALS:
                return _TORCH_GLOBALS[(module, name)]
            if module == "torch" and name in _TORCH_STORAGE_DTYPES:
                return _TorchStorageType(name)
            if (module, name) in _SAFE_GLOBALS:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"reference checkpoint: refused global '{module}.{name}' (weights-only reader)")

        def persistent_load(self, pid: Any) -> Any:
            if not (isinstance(pid, tuple) and pid and pid[0] == "storage"):
                raise pickle.UnpicklingError(f"unsupported persistent id {pid!r}")
            storage_type, key = pid[1], str(pid[2])
            dtype = storage_type.dtype
            if key not in cache:
                raw = zf.read(f"{prefix}data/{key}")
                np_dt = np.dtype("uint16") if dtype == "bfloat16" else np.dtype(dtype)
                if big_endian:
                    np_dt = np_dt.newbyteorder(">")
                cache[key] = (np.frombuffer(raw, dtype=np_dt).astype(np_dt.newbyteorder("=")), dtype)
            return cache[key]

    with zf.open(pkl[0]) as fh:
        return _Unpickler(fh).load()


def save_file(
    tensors: Union[Dict[str, Tensor], Sequence[Tuple[str, Tensor]], Any],
    filename: Union[str, os.PathLike],
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """Saves a dictionary or module of tensors to a file in `.safetensors` format."""
    if isinstance(tensors, (str, os.PathLike)) and not isinstance(filename, (str, os.PathLike)):
        tensors, filename = filename, tensors

    raw_path_str = str(filename)
    is_cloud = raw_path_str.startswith("s3://") or raw_path_str.startswith("gs://")

    if not is_cloud:
        path_str = str(Path(filename).expanduser().resolve())
    else:
        path_str = raw_path_str

    if hasattr(tensors, "state_dict") and callable(tensors.state_dict):
        obj_name = type(tensors).__name__
        tensors = tensors.state_dict()
        metadata = {} if metadata is None else dict(metadata)  # never mutate the caller's dict
        metadata.setdefault("oxideon_class", obj_name)
        metadata.setdefault("format", "safetensors")

    if metadata is not None:
        clean_metadata = {str(k): str(v) for k, v in metadata.items()}
    else:
        clean_metadata = None

    if is_cloud:
        suffix = Path(path_str).suffix or ".safetensors"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = tmp.name
        try:
            _save_safetensors_raw(tmp_path, tensors, clean_metadata)
            if path_str.startswith("s3://"):
                from .cloud.aws import s3_upload
                s3_upload(tmp_path, path_str)
            else:
                from .cloud.gcp import gcs_upload
                gcs_upload(tmp_path, path_str)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        return

    tmp_path = _atomic_write_path(path_str)
    try:
        _save_safetensors_raw(tmp_path, tensors, clean_metadata)
        os.replace(tmp_path, path_str)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def load_file(
    filename: Union[str, os.PathLike],
    device: Optional[str] = None,
    model: Optional[Any] = None,
    strict: bool = True,
) -> Union[Dict[str, Tensor], Any]:
    """Loads a `.safetensors` file into an OrderedDict of tensors, or directly into a model."""
    raw_path_str = str(filename)
    if raw_path_str.startswith("s3://") or raw_path_str.startswith("gs://"):
        suffix = Path(raw_path_str).suffix or ".safetensors"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = tmp.name
        try:
            if raw_path_str.startswith("s3://"):
                from .cloud.aws import s3_download
                s3_download(raw_path_str, tmp_path)
            else:
                from .cloud.gcp import gcs_download
                gcs_download(raw_path_str, tmp_path)
            return load_file(tmp_path, device=device, model=model, strict=strict)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    path_str = str(Path(filename).expanduser().resolve())
    if not os.path.exists(path_str):
        raise FileNotFoundError(f"No such file: '{path_str}'")

    raw_pairs = _load_safetensors_raw(path_str)
    result = OrderedDict()
    for k, v in raw_pairs:
        if device is not None and hasattr(v, "to_device"):
            v = v.to_device(device)
        result[k] = v

    if model is not None:
        if hasattr(model, "load_state_dict") and callable(model.load_state_dict):
            model.load_state_dict(result, strict=strict)
            if device is not None and hasattr(model, "to"):
                model.to(device=device)
            return model
        else:
            raise TypeError(f"Target model of type {type(model).__name__} lacks load_state_dict() method.")

    return result


def load_file_metadata(filename: Union[str, os.PathLike]) -> Dict[str, str]:
    """Reads only the header metadata from a `.safetensors` file without loading tensor buffers."""
    raw_path_str = str(filename)
    if raw_path_str.startswith("s3://") or raw_path_str.startswith("gs://"):
        suffix = Path(raw_path_str).suffix or ".safetensors"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = tmp.name
        try:
            if raw_path_str.startswith("s3://"):
                from .cloud.aws import s3_download
                s3_download(raw_path_str, tmp_path)
            else:
                from .cloud.gcp import gcs_download
                gcs_download(raw_path_str, tmp_path)
            return load_file_metadata(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    path_str = str(Path(filename).expanduser().resolve())
    if not os.path.exists(path_str):
        raise FileNotFoundError(f"No such file: '{path_str}'")
    return dict(_load_safetensors_metadata_raw(path_str))


def save_safetensors_bytes(
    tensors: Union[Dict[str, Tensor], Sequence[Tuple[str, Tensor]], Any],
    metadata: Optional[Dict[str, str]] = None,
) -> bytes:
    """Serializes tensors into standard safetensors binary bytes in-memory."""
    with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tmp:
        tmp_name = tmp.name
    try:
        save_file(tensors, tmp_name, metadata=metadata)
        with open(tmp_name, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def load_safetensors_bytes(
    data: bytes,
    device: Optional[str] = None,
) -> Dict[str, Tensor]:
    """Loads an in-memory safetensors byte buffer into an OrderedDict of tensors."""
    with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tmp:
        tmp_name = tmp.name
    try:
        with open(tmp_name, "wb") as f:
            f.write(data)
        return load_file(tmp_name, device=device)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def inspect_safetensors(filename: Union[str, os.PathLike]) -> Dict[str, Any]:
    """Inspects header metadata, tensor shapes, and datatypes without loading weight tensors into memory."""
    path = Path(filename).expanduser().resolve()
    path_str = str(path)
    if not os.path.exists(path_str):
        raise FileNotFoundError(f"No such file: '{path_str}'")

    with open(path_str, "rb") as f:
        header_size_bytes = f.read(8)
        if len(header_size_bytes) < 8:
            raise ValueError(f"Invalid safetensors header in '{path_str}'")
        header_size = int.from_bytes(header_size_bytes, byteorder="little")
        header_json_bytes = f.read(header_size)
        header = json.loads(header_json_bytes.decode("utf-8"))

    metadata = header.pop("__metadata__", {})
    return {
        "filename": path_str,
        "metadata": metadata,
        "tensors": header,
    }


def save(
    obj: Any,
    filename: Union[str, os.PathLike, Any],
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """Saves an object (Module, state dict, Tensor, optimizer, or checkpoint dict) to a file, or pickles it into a
    writable binary file object (`io.BytesIO`, an open file)."""
    if hasattr(filename, "write") and not isinstance(filename, (str, os.PathLike)):
        pickle.dump(obj, filename, protocol=pickle.HIGHEST_PROTOCOL)
        return
    path = Path(filename).expanduser().resolve()
    path_str = str(path)

    if str(path).endswith(".safetensors"):
        save_file(obj, path_str, metadata=metadata)
        return

    if hasattr(obj, "state_dict") and callable(obj.state_dict) and not str(path).endswith((".pt", ".pth", ".pkl", ".ckpt")):
        save_file(obj, path_str, metadata=metadata)
        return

    if path.suffix.lower() not in PICKLE_EXTENSIONS:
        # `load` only unpickles files with a checkpoint extension, so a pickle written under any other name could never
        # be read back: store tensor collections as safetensors, refuse the rest.
        if isinstance(obj, dict) and obj and all(isinstance(v, Tensor) for v in obj.values()):
            save_file(obj, path_str, metadata=metadata)
            return
        raise ValueError(
            f"save: '{path.name}' would be written with pickle, which load() only reads from "
            f"{', '.join(sorted(PICKLE_EXTENSIONS))} files; use one of those extensions (or .safetensors for tensors)")

    tmp_path = _atomic_write_path(path_str)
    try:
        with open(tmp_path, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, path_str)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


#: File extensions that may contain pickled checkpoints (see :func:`save`).
PICKLE_EXTENSIONS = frozenset({".pt", ".pth", ".pkl", ".ckpt", ".ox", ".bin"})


def _unpickle(f: Any, weights_only: Optional[bool], where: str) -> Any:
    """Unpickles `f`. Unless `weights_only=False` is passed, only tensors, containers, NumPy data and plain values
    are rebuilt (as the reference library does since 2.6): a pickle can name any function, so loading an untrusted
    file with the plain unpickler runs whatever code it holds."""
    if weights_only is False:
        return pickle.load(f)
    try:
        return _WeightsOnlyUnpickler(f).load()
    except pickle.UnpicklingError as err:
        hint = "" if weights_only else (" (load now defaults to weights-only reading; pass weights_only=False only "
                                        "for a file you trust, e.g. a whole pickled Module)")
        raise ValueError(f"Refusing to unpickle {where} with weights_only=True: {err}{hint}") from err


def load(
    filename: Union[str, os.PathLike, Any],
    model: Optional[Any] = None,
    device: Optional[str] = None,
    strict: bool = True,
    weights_only: Optional[bool] = None,
    map_location: Any = None,
) -> Any:
    """Loads a saved AI model, tensor collection, or checkpoint from a file or a readable binary file object.
    Pickled checkpoints are read weights-only unless `weights_only=False` is passed (a pickle can run arbitrary code).
    Checkpoints written by the reference library's `save` (zip format) are read too, without importing it.
    `map_location` takes a device string as `device` does; a callable or dict mapping is accepted and leaves tensors
    on the CPU."""
    if device is None and isinstance(map_location, str):
        device = map_location
    if hasattr(filename, "read") and not isinstance(filename, (str, os.PathLike)):
        obj = _load_torch_zip(filename) if _is_torch_zip(filename) else _unpickle(filename, weights_only, "the file object")
        return _apply_loaded(obj, model, device, strict)
    path = Path(filename).expanduser().resolve()
    path_str = str(path)
    if not os.path.exists(path_str):
        raise FileNotFoundError(f"No such file: '{path_str}'")

    # Only PARSE failures fall back to pickle for legacy checkpoint
    # extensions; model-application errors (strict mismatches) raised by
    # `load_file` must propagate, never masquerade as unpickle errors.
    try:
        result = load_file(path_str, device=device)
    except Exception as exc:
        if Path(path_str).suffix.lower() not in PICKLE_EXTENSIONS:
            raise
        with open(path_str, "rb") as f:
            if _is_torch_zip(f):
                obj = _load_torch_zip(f)
            else:
                try:
                    obj = _unpickle(f, weights_only, f"'{path_str}'")
                except ValueError as err:
                    raise err from exc
        return _apply_loaded(obj, model, device, strict)

    if model is not None:
        if hasattr(model, "load_state_dict") and callable(model.load_state_dict):
            model.load_state_dict(result, strict=strict)
            if device is not None and hasattr(model, "to"):
                model.to(device=device)
            return model
        raise TypeError(f"Target model of type {type(model).__name__} lacks load_state_dict() method.")
    return result


def _apply_loaded(obj: Any, model: Optional[Any], device: Optional[str], strict: bool) -> Any:
    """Puts an unpickled checkpoint into `model` (when given) or returns it."""
    if model is None:
        return obj
    if isinstance(obj, dict) and "state_dict" in obj:
        model.load_state_dict(obj["state_dict"], strict=strict)
    elif isinstance(obj, dict):
        model.load_state_dict(obj, strict=strict)
    else:
        raise TypeError(f"Cannot load {type(obj).__name__} into model; expected a state dict.")
    if device is not None and hasattr(model, "to"):
        model.to(device=device)
    return model


_DTYPE_ITEMSIZE = {
    "bool": 1,
    "u8": 1,
    "uint8": 1,
    "i8": 1,
    "int8": 1,
    "f16": 2,
    "float16": 2,
    "bf16": 2,
    "bfloat16": 2,
    "i16": 2,
    "int16": 2,
    "f32": 4,
    "float32": 4,
    "i32": 4,
    "int32": 4,
    "f64": 8,
    "float64": 8,
    "i64": 8,
    "int64": 8,
}


def _parse_byte_size(size: Union[int, str]) -> int:
    if isinstance(size, int) and not isinstance(size, bool):
        if size <= 0:
            raise ValueError(f"max_shard_size must be > 0, got {size}")
        return size
    if not isinstance(size, str):
        raise TypeError(f"max_shard_size must be int or str, got {type(size).__name__}")
    s = size.strip().upper()
    units = [
        ("TIB", 1024**4),
        ("GIB", 1024**3),
        ("MIB", 1024**2),
        ("KIB", 1024),
        ("TB", 1000**4),
        ("GB", 1000**3),
        ("MB", 1000**2),
        ("KB", 1000),
        ("B", 1),
    ]
    for suffix, mult in units:
        if s.endswith(suffix):
            num_str = s[: -len(suffix)].strip()
            val = int(float(num_str) * mult)
            if val <= 0:
                raise ValueError(f"max_shard_size must be > 0, got {size!r}")
            return val
    val = int(float(s))
    if val <= 0:
        raise ValueError(f"max_shard_size must be > 0, got {size!r}")
    return val


def _tensor_nbytes(t: Tensor) -> int:
    numel = 1
    for d in getattr(t, "shape", ()):
        numel *= int(d)
    dtype_str = str(getattr(t, "dtype", "f32")).lower()
    return numel * _DTYPE_ITEMSIZE.get(dtype_str, 4)


def save_sharded(
    tensors: Union[Dict[str, Tensor], Sequence[Tuple[str, Tensor]], Any],
    directory: Union[str, os.PathLike],
    max_shard_size: Union[int, str] = "2GB",
    base_name: str = "model",
    metadata: Optional[Dict[str, str]] = None,
) -> str:
    """Splits a model or tensor dictionary across numbered `.safetensors` shards and writes an `.index.json` manifest.

    Returns the absolute path to `<base_name>.safetensors.index.json`.
    """
    limit_bytes = _parse_byte_size(max_shard_size)
    out_dir = Path(directory).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    extra_meta = dict(metadata) if metadata is not None else {}
    if hasattr(tensors, "state_dict") and callable(tensors.state_dict):
        extra_meta.setdefault("oxideon_class", type(tensors).__name__)
        items = list(tensors.state_dict().items())
    elif isinstance(tensors, dict):
        items = list(tensors.items())
    else:
        items = list(tensors)

    if not items:
        raise ValueError("save_sharded requires at least one tensor")

    shards: List[OrderedDict] = []
    cur_shard: OrderedDict = OrderedDict()
    cur_bytes = 0
    total_bytes = 0

    for key, val in items:
        if not isinstance(val, Tensor):
            raise TypeError(f"save_sharded expects Tensor values, got {type(val).__name__} for key {key!r}")
        nb = _tensor_nbytes(val)
        total_bytes += nb
        if cur_shard and (cur_bytes + nb > limit_bytes):
            shards.append(cur_shard)
            cur_shard = OrderedDict()
            cur_bytes = 0
        cur_shard[str(key)] = val
        cur_bytes += nb

    if cur_shard:
        shards.append(cur_shard)

    num_shards = len(shards)
    weight_map: Dict[str, str] = {}
    for idx, shard_dict in enumerate(shards, start=1):
        shard_fname = f"{base_name}-{idx:05d}-of-{num_shards:05d}.safetensors"
        shard_path = out_dir / shard_fname
        shard_meta = dict(extra_meta)
        shard_meta["format"] = "safetensors"
        shard_meta["shard_index"] = str(idx)
        shard_meta["num_shards"] = str(num_shards)
        save_file(shard_dict, shard_path, metadata=shard_meta)
        for k in shard_dict:
            weight_map[k] = shard_fname

    index_payload = {
        "metadata": {
            "total_size": total_bytes,
            "num_shards": num_shards,
            **extra_meta,
        },
        "weight_map": weight_map,
    }
    index_path = out_dir / f"{base_name}.safetensors.index.json"
    tmp_index = _atomic_write_path(str(index_path))
    try:
        with open(tmp_index, "w", encoding="utf-8") as f:
            json.dump(index_payload, f, indent=2)
        os.replace(tmp_index, index_path)
    finally:
        if os.path.exists(tmp_index):
            os.remove(tmp_index)
    return str(index_path)


def load_sharded(
    directory_or_index: Union[str, os.PathLike],
    device: Optional[str] = None,
    model: Optional[Any] = None,
    strict: bool = True,
) -> Union[Dict[str, Tensor], Any]:
    """Loads a sharded `.safetensors` checkpoint from a directory or `.safetensors.index.json` manifest."""
    target = Path(directory_or_index).expanduser().resolve()
    if target.is_dir():
        candidates = sorted(target.glob("*.safetensors.index.json"))
        if not candidates:
            raise FileNotFoundError(f"No '*.safetensors.index.json' manifest found in '{target}'")
        index_path = candidates[0]
        shard_root = target
    elif target.is_file():
        index_path = target
        shard_root = target.parent
    else:
        raise FileNotFoundError(f"No such file or directory: '{target}'")

    with open(index_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    weight_map = manifest.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid or empty 'weight_map' in '{index_path}'")

    # Load each unique shard file once while validating against path traversal
    loaded_shards: Dict[str, Dict[str, Tensor]] = {}
    for shard_fname in dict.fromkeys(weight_map.values()):
        shard_path = (shard_root / shard_fname).resolve()
        if shard_root not in shard_path.parents and shard_path != shard_root:
            raise ValueError(f"Unsafe shard path outside checkpoint directory blocked: {shard_fname!r}")
        loaded_shards[shard_fname] = load_file(shard_path, device=device)

    combined: OrderedDict = OrderedDict()
    for tensor_name, shard_fname in weight_map.items():
        shard_tensors = loaded_shards[shard_fname]
        if tensor_name not in shard_tensors:
            raise KeyError(f"Tensor {tensor_name!r} listed in index but missing from shard '{shard_fname}'")
        combined[tensor_name] = shard_tensors[tensor_name]

    if model is not None:
        if hasattr(model, "load_state_dict") and callable(model.load_state_dict):
            model.load_state_dict(combined, strict=strict)
            if device is not None and hasattr(model, "to"):
                model.to(device=device)
            return model
        raise TypeError(f"Target model of type {type(model).__name__} lacks load_state_dict() method.")

    return combined


__all__ = [
    "save_file",
    "load_file",
    "load_file_metadata",
    "save_safetensors_bytes",
    "load_safetensors_bytes",
    "inspect_safetensors",
    "save",
    "load",
    "save_sharded",
    "load_sharded",
    "PICKLE_EXTENSIONS",
]
