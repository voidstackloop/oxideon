# DeepSpeed-style training on oxideon

The upstream `deepspeed` package is built on PyTorch internals (`torch.Tensor` subclasses, `torch.distributed` / NCCL, C++
extensions compiled against libtorch), so it cannot run on oxideon. `oxideon.deepspeed` provides the API that training scripts
use, with the same names and the same JSON config:

```python
import oxideon as ox
import oxideon.deepspeed as deepspeed        # or: deepspeed = ox.deepspeed.install_as_deepspeed()  ->  `import deepspeed`

config = {
    "train_micro_batch_size_per_gpu": 8,
    "gradient_accumulation_steps": 4,        # train_batch_size = micro * accumulation * world_size (derived / validated)
    "gradient_clipping": 1.0,
    "bf16": {"enabled": True},               # or "fp16": {"enabled": True, "loss_scale": 0, "initial_scale_power": 16}
    "optimizer": {"type": "AdamW", "params": {"lr": 3e-4, "weight_decay": 0.01}},
    "scheduler": {"type": "WarmupDecayLR", "params": {"total_num_steps": 10000, "warmup_num_steps": 500, "warmup_max_lr": 3e-4}},
    "zero_optimization": {"stage": 2},
}
engine, optimizer, loader, scheduler = deepspeed.initialize(model=model, config=config, training_data=dataset)
for batch in loader:
    loss = engine(batch)
    engine.backward(loss)
    engine.step()
engine.save_checkpoint("ckpt", client_state={"epoch": 3})
engine.load_checkpoint("ckpt")
```

| Feature | Status |
|---|---|
| Batch-size triple, gradient accumulation, `is_gradient_accumulation_boundary`, `no_sync` | matches a hand-written loop (test) |
| `gradient_clipping` | global-norm clipping after unscaling, once per optimizer step |
| `fp16` (dynamic / static loss scale, `loss_scale_window`, `min_loss_scale`) | overflow steps are skipped and counted in `skipped_steps` |
| `bf16` | autocast |
| Optimizers by name (`Adam` = decoupled weight decay as in DeepSpeed, `AdamW`, `SGD`, `Lamb`, `Lion`, ...), `ops.adam.FusedAdam` / `DeepSpeedCPUAdam` | yes |
| Schedulers `WarmupLR`, `WarmupDecayLR`, `WarmupCosineLR`, or any `oxideon.optim.lr_scheduler` class by name | yes |
| `save_checkpoint` / `load_checkpoint` (module, optimizer, scheduler, loss scale, counters, `client_state`) | exact resume (test) |
| `save_16bit_model` / `save_fp16_model`, `was_step_applied`, `global_rank` / `local_rank` / `world_size` / `device`, `get_global_grad_norm`, `get_loss_scale` | yes |
| Multi-process data parallel (`launch_workers` or a launcher setting `RANK` / `WORLD_SIZE` / `MASTER_ADDR` / `MASTER_PORT`) | the `training_data` loader gives each rank its own shard (`DistributedSampler`; `loader.sampler.set_epoch(e)` reshuffles); real: `DistributedDataParallel` over a TCP process group (rank 0's weights broadcast at start, gradients averaged); a 3-process run matches single-process whole-batch training (test `test_distributed_tcp.py`) |
| `zero_optimization.stage` 1-3 | with several processes and an optimizer from the config: stage-1 partitioning (with fp16 the ranks agree on overflow, so they skip the same steps), each rank keeps optimizer state for and steps only its share of the parameters, then sends the updated ones to all ranks (`ZeroRedundancyOptimizer`); per-rank optimizer checkpoint files. Results equal replicated training (test). Stages 2 / 3 (gradient / parameter sharding) behave as stage 1. With a client optimizer the states stay replicated (a warning says so) |
| `offload_optimizer` / `offload_param`, `zero.Init`, `zero.GatheredParameters` | accepted and recorded; no effect |
| Activation checkpointing | `deepspeed.checkpointing.checkpoint` is `oxideon.checkpoint.checkpoint` |
| Launcher | `python -m oxideon.deepspeed --num_gpus N train.py [args]` starts N ranks on this machine with `RANK` / `LOCAL_RANK` / `WORLD_SIZE` / `MASTER_ADDR` / `MASTER_PORT` and `--local_rank=R` (`--no_local_rank` to omit it); a failing rank stops the others and its exit code is returned |
| Pipeline / tensor / MoE engines, 1-bit and sparse-attention kernels, autotuning, multi-node launch (hostfiles) | not provided |

## Training speed against PyTorch (this machine, 2026-12-02)

CPU, float32, 10 threads, PyTorch 2.15 CPU build (it has no CUDA, so there is no GPU PyTorch number on this machine).

| Workload (forward + backward) | PyTorch | oxideon | oxideon / PyTorch time |
|---|---|---|---|
| Transformer LM, 2.6 M params, 16 x 128 tokens, AdamW, **whole training step** | 96-103 ms | 86-87 ms | **0.84-0.90** (oxideon is faster) |
| MLP 512-1024-1024-10 | 3.05 ms | 2.9 ms | 0.95-0.98 |
| Transformer encoder layer (256 wide, 8 x 128) | 14.6-15.0 ms | 15.1-15.3 ms | 1.01-1.05 |
| GRU (128 -> 256) | 15.3-15.6 ms | 11.0-11.2 ms | 0.71-0.73 |
| Small conv net | 3.4-3.6 ms | 4.5 ms | 1.26-1.33 |
| LayerNorm + Linear | 1.25 ms | 1.64-1.69 ms | 1.31-1.34 |
| 2-layer LSTM (128 -> 256) | 11.8-12.7 ms | 29.8-30.4 ms | 2.4-2.6 (slowest) |

Re-measured on 2026-12-03 after the small-op tuning (thread-pool thresholds, scalar-broadcast and gather / embedding
backward paths): whole Transformer LM step 70.3 ms against PyTorch's 77.2 ms (0.91x); LayerNorm + Linear 1.20x (was 1.31-1.34);
transformer encoder layer 1.11x; MLP 0.96x; GRU 0.74x; conv net 1.39-1.41x; LSTM 2.7x. Later runs on that day were disturbed
by other load on the machine and are not used here.

Re-measured on 2026-12-05 after the CPU work of 2026-12-04 (warm worker threads between ops, fused batch / group norm,
the recurrent step team), one library per process, two interleaved rounds each (the laptop throttles, so absolute times
moved between days; compare within a row):

| Workload (forward + backward) | PyTorch | oxideon | oxideon / PyTorch time |
|---|---|---|---|
| MLP 512-1024-1024-10 | 3.13-3.17 ms | 2.85 ms | 0.90 |
| Small conv net | 3.26-3.72 ms | 2.77-2.83 ms | 0.80 |
| Transformer encoder layer (256 wide, 8 x 128) | 13.8-14.4 ms | 14.3-15.1 ms | 1.04 |
| 2-layer LSTM (128 -> 256) | 12.1 ms | 11.6-12.2 ms | 0.98 |
| GRU (128 -> 256) | 15.0-15.3 ms | 4.5-4.8 ms | 0.31 |
| LayerNorm + Linear | 1.40-1.41 ms | 1.20-1.21 ms | 0.86 |

With the warm threads turned off (`OXIDEON_KEEP_WARM_US=0`) the same oxideon steps took 10-20% longer (transformer
17.4-18.4 ms, MLP 3.4-3.5 ms).

GPU: the same Transformer LM training step on the RTX 4060 Laptop through oxideon's CUDA backend takes 16-18 ms (113-129 k
tokens/s), about 5x the PyTorch CPU step above. `Module.cuda()` now moves to real CUDA like `Tensor.cuda()` (it used to pick the wgpu backend,
which made a module moved with `.cuda()` fail on CUDA data).
