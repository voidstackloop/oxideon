"""Framework-infrastructure names (mathematical names such as optimizers, activations and losses keep their usual
spelling): `NAMES` maps each earlier spelling to the current one. The earlier spellings keep working
(they stay bound in every module) but are left out of `__all__` and `dir()`."""
import sys
import types

NAMES = {
    "Attribute": "ScriptAttribute", "BatchSampler": "BatchIndexSampler", "Buffer": "StateBuffer",
    "CSVLogger": "CsvRecorder", "Callback": "TrainingHook", "ChainDataset": "ChainedStreams",
    "CompilationUnit": "CompiledUnit", "ConcatDataset": "ConcatSource", "Container": "UnitContainer",
    "DataLoader": "BatchLoader", "DataParallel": "ReplicatedUnit", "Dataset": "DataSource", "Device": "ComputeDevice",
    "DeviceMesh": "DeviceGrid", "DistributedSampler": "ShardSampler", "EarlyStopping": "StopWhenStalled",
    "Event": "DeviceEvent", "Function": "DifferentiableFunction", "GradScaler": "LossScaler", "Graph": "OpGraph",
    "GraphModule": "GraphUnit", "IterableDataset": "StreamSource", "ModelCheckpoint": "CheckpointSaver",
    "Module": "Unit", "ModuleDict": "UnitDict", "ModuleList": "UnitList", "Node": "OpNode", "Optimizer": "Updater",
    "PackedSequence": "PackedBatch", "Parameter": "Weight", "ParameterDict": "WeightDict",
    "ParameterList": "WeightList", "ProcessGroup": "WorkerGroup", "ProfilerAction": "ProfileStep",
    "ProfilerActivity": "ProfileTarget", "Proxy": "TraceProxy", "RandomSampler": "ShuffleSampler",
    "ReduceOp": "ReduceKind", "RemovableHandle": "HookRemover", "Sampler": "IndexSampler",
    "ScriptModule": "ScriptedUnit", "Sequential": "Series", "SequentialSampler": "InOrderSampler", "Size": "Shape",
    "StackDataset": "ZippedSource", "Stream": "DeviceStream", "Subset": "SubsetSource",
    "SubsetRandomSampler": "SubsetShuffleSampler", "Tensor": "NdArray", "TensorDataset": "ArraySource",
    "TerminateOnNaN": "StopOnNan", "Tracer": "GraphTracer", "UninitializedBuffer": "PendingBuffer",
    "UninitializedParameter": "PendingWeight", "WeightedRandomSampler": "WeightedSampler",
    "all_gather": "gather_everywhere", "all_gather_into_tensor": "gather_everywhere_into",
    "all_reduce": "reduce_everywhere", "as_tensor": "as_array", "assert_allclose": "check_allclose",
    "assert_close": "check_close", "autocast": "reduced_precision", "autograd": "autodiff",
    "barrier": "wait_all_workers", "checkpoint": "recompute_in_backward",
    "checkpoint_sequential": "recompute_segments", "current_allocated_memory": "live_allocated_bytes",
    "current_device": "active_device", "default_collate": "stack_samples",
    "destroy_process_group": "stop_worker_group", "detect_anomaly": "trace_bad_gradients", "device": "compute_device",
    "device_count": "count_devices", "download_url_to_file": "download_to_file",
    "driver_allocated_memory": "driver_allocated_bytes", "empty_cache": "release_cached_memory",
    "enable_grad": "gradients_on", "export": "export_program", "freeze": "freeze_compiled",
    "from_numpy": "from_ndarray", "functional_call": "call_with_weights",
    "get_autocast_dtype": "reduced_precision_dtype", "get_backend": "worker_backend",
    "get_default_device": "default_device", "get_device": "device_index_of",
    "get_device_capability": "device_capability", "get_device_name": "device_name",
    "get_device_properties": "device_properties", "get_dir": "cache_dir", "get_logger": "logger_for",
    "get_rank": "worker_rank", "get_rng_state": "random_state", "get_world_size": "worker_count",
    "gradcheck": "check_gradients", "gradgradcheck": "check_second_gradients", "ignore": "script_skip",
    "inference_mode": "inference_only", "init_process_group": "start_worker_group", "initial_seed": "first_seed",
    "ipc_collect": "collect_shared_memory", "is_autocast_enabled": "reduced_precision_enabled",
    "is_available": "available", "is_built": "built_with", "is_grad_enabled": "gradients_enabled",
    "is_initialized": "workers_started", "is_tensor": "is_array", "load_state_dict_from_url": "load_weights_from_url",
    "make_tensor": "make_test_array", "manual_seed": "seed_everything", "manual_seed_all": "seed_every_device",
    "max_memory_allocated": "peak_allocated_bytes", "max_memory_reserved": "peak_reserved_bytes",
    "memory_allocated": "allocated_bytes", "memory_reserved": "reserved_bytes", "nested_tensor": "ragged_batch",
    "no_grad": "gradients_off", "numel": "element_count", "optimize_for_inference": "optimize_compiled",
    "pack_padded_sequence": "pack_padded_batch", "pack_sequence": "pack_variable_batch",
    "pad_packed_sequence": "unpack_to_padded", "pad_sequence": "pad_batch",
    "parameters_to_vector": "weights_to_vector", "profile": "profile_block",
    "quantize_dynamic": "quantize_weights_dynamic", "quantize_per_channel": "quantize_by_channel",
    "quantize_per_tensor": "quantize_whole", "random_split": "split_randomly", "record_function": "profile_region",
    "reduce_scatter": "reduce_and_split", "reduce_scatter_tensor": "reduce_and_split_into",
    "register_kl": "register_divergence", "reset_peak_memory_stats": "reset_peak_bytes",
    "schedule": "profile_schedule", "script": "script_compile", "script_method": "script_compile_method",
    "set_default_device": "set_default_compute_device", "set_device": "use_device", "set_dir": "set_cache_dir",
    "set_grad_enabled": "set_gradients", "set_rng_state": "set_random_state", "stream": "use_stream",
    "symbolic_trace": "trace_to_graph", "synchronize": "wait_for_device", "tensor": "from_data",
    "tensorboard_trace_handler": "trace_file_writer", "to_dlpack": "export_dlpack", "tree_all": "all_leaves",
    "tree_all_only": "all_leaves_of_type", "tree_any": "any_leaf", "tree_any_only": "any_leaf_of_type",
    "tree_flatten": "flatten_tree", "tree_is_leaf": "is_tree_leaf", "tree_leaves": "tree_leaf_list",
    "tree_map": "map_leaves", "tree_map_": "map_leaves_inplace", "tree_map_only": "map_leaves_of_type",
    "tree_unflatten": "unflatten_tree", "unpack_sequence": "unpack_variable_batch", "unpad_sequence": "unpad_batch",
    "vector_to_parameters": "vector_to_weights", "vmap": "vectorize_over",
    # bridges to other tensor libraries
    "to_torch": "to_external_tensor", "from_torch": "from_external_tensor", "to_jax": "to_external_array",
    "from_jax": "from_external_array", "export_torch_state_dict": "export_external_state_dict",
    "load_torch_state_dict": "load_external_state_dict",
}
_EARLIER = {v: k for k, v in NAMES.items()}
# tensor methods: earlier spelling -> current one (the earlier ones keep working, hidden from dir())
METHODS = {"to_torch": "to_external_tensor", "torch": "as_external_tensor", "from_torch": "from_external_tensor"}


def internal_name(cls) -> str:
    """The name the library's own code uses for a class (stable across the public renames)."""
    n = getattr(cls, "__name__", "")
    return _EARLIER.get(n, n)


_WRAPPED = {}


def _named_wrapper(fn, name, package):
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)
    wrapper.__name__ = wrapper.__qualname__ = name
    wrapper.__doc__, wrapper.__module__ = fn.__doc__, package
    wrapper.__text_signature__ = getattr(fn, "__text_signature__", None)
    return wrapper


def apply(package: str = "oxideon") -> None:
    """Binds the current names next to the earlier ones in every loaded module of `package`, renames the objects the
    package defines, hides the earlier spellings from `__all__` / `dir()`, and does the same for the tensor methods
    in `METHODS`."""
    tensor_cls = getattr(sys.modules.get(package), "Tensor", None)
    if tensor_cls is not None:
        apply_methods(tensor_cls)
    for mname, mod in list(sys.modules.items()):
        if mod is None or not (mname == package or mname.startswith(package + ".")) or mname == package + "." + package:
            continue
        if not isinstance(mod, types.ModuleType):  # namespace classes / callables registered as submodules
            for n in [n for n in NAMES if n in getattr(mod, "__dict__", {})]:
                if not hasattr(mod, NAMES[n]):
                    try:
                        setattr(mod, NAMES[n], getattr(mod, n))
                    except (AttributeError, TypeError):
                        pass
            continue
        g = mod.__dict__
        old = [n for n in NAMES if n in g]
        if not old:
            continue
        for n in old:
            new, obj = NAMES[n], g[n]
            if getattr(obj, "__name__", None) == n and str(getattr(obj, "__module__", "") or package).startswith(package):
                try:
                    obj.__name__ = new
                    q = getattr(obj, "__qualname__", n)
                    obj.__qualname__ = new if q == n else q
                except (AttributeError, TypeError):
                    if isinstance(obj, types.BuiltinFunctionType):  # native functions: a thin wrapper carries the name
                        obj = _WRAPPED.setdefault(id(obj), _named_wrapper(obj, new, package))
            g.setdefault(new, _WRAPPED.get(id(obj), obj))
        if isinstance(g.get("__all__"), (list, tuple)):
            seen, out = set(), []
            for n in g["__all__"]:
                n = NAMES.get(n, n)
                if n not in seen:
                    seen.add(n)
                    out.append(n)
            g["__all__"] = out
        hidden = frozenset(old)
        g["__dir__"] = lambda g=g, hidden=hidden: sorted(k for k in g if k not in hidden)


def apply_methods(cls) -> None:
    """Adds the current method names to `cls` and hides the earlier ones from `dir(instance)`."""
    for old, new in METHODS.items():
        raw = cls.__dict__.get(old)
        if raw is not None and new not in cls.__dict__:
            setattr(cls, new, raw)
    hidden = frozenset(METHODS)
    base_dir = cls.__dir__
    cls.__dir__ = lambda self: [n for n in base_dir(self) if n not in hidden]
