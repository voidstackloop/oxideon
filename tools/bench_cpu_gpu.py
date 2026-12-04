"""CPU vs GPU timing: oxideon on CPU, on the native CUDA backend (`.cuda()`) and on wgpu (`.to("cuda")` / "gpu"),
with torch as a CPU reference (and as a CUDA reference when a CUDA build of torch is installed).

Short by design (a few seconds per device): each case runs `--iters` times after two warm-ups, GPU timings end with a
synchronize (CUDA) or a 1-element read-back (wgpu, which has no explicit sync). Prints a table in microseconds.

    python tools/bench_cpu_gpu.py [--iters 10] [--small]
"""
import argparse
import time

import numpy as np

import oxideon as ox
import oxideon.functional as OF

try:
    import torch
    import torch.nn.functional as TF
except ImportError:  # torch is only a reference
    torch = None


def sync_ox(kind, out):
    if kind == "cuda":
        ox.cuda_synchronize()
    elif kind == "wgpu":
        o = out[0] if isinstance(out, (tuple, list)) else out
        o.reshape([-1])[:1].to("cpu").to_numpy()  # no explicit wgpu sync: a 1-element read-back drains the queue


def timed(fn, sync, iters):
    out = fn()
    sync(out)
    out = fn()
    sync(out)
    t = time.perf_counter()
    for _ in range(iters):
        out = fn()
    sync(out)
    return (time.perf_counter() - t) / iters * 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--small", action="store_true", help="smaller sizes (quicker, less heat)")
    args = ap.parse_args()
    s = 2 if args.small else 1
    rng = np.random.default_rng(0)
    data = {
        "x": rng.normal(size=(2048 // s, 2048)).astype(np.float32),
        "y": rng.normal(size=(2048 // s, 2048)).astype(np.float32),
        "a": rng.normal(size=(2048 // s, 2048 // s)).astype(np.float32),
        "img": rng.normal(size=(16 // s, 64, 56, 56)).astype(np.float32),
        "w": rng.normal(size=(64, 64, 3, 3)).astype(np.float32) * 0.05,
        "seq": rng.normal(size=(8, 8, 512 // s, 64)).astype(np.float32),
    }
    cases = [
        ("add", lambda d, F: d["x"] + d["y"]),
        ("mul scalar", lambda d, F: d["x"] * 1.5),
        ("exp", lambda d, F: d["x"].exp()),
        ("gelu", lambda d, F: F.gelu(d["x"])),
        ("sum", lambda d, F: d["x"].sum()),
        ("sum dim=1", lambda d, F: d["x"].sum(1)),
        ("softmax", lambda d, F: F.softmax(d["x"], -1)),
        ("layer_norm", lambda d, F: F.layer_norm(d["x"], [d["x"].shape[-1]])),
        ("transpose+contig", lambda d, F: d["x"].t().contiguous()),
        ("matmul", lambda d, F: d["a"] @ d["a"]),
        ("conv2d 3x3", lambda d, F: F.conv2d(d["img"], d["w"], padding=1)),
        ("max_pool2d", lambda d, F: F.max_pool2d(d["img"], 2)),
        ("sdpa causal", lambda d, F: F.scaled_dot_product_attention(d["seq"], d["seq"], d["seq"], is_causal=True)),
    ]
    devices = [("ox cpu", "cpu")]
    if ox.cuda_available():
        devices.append(("ox cuda", "cuda"))
    try:
        ox.from_numpy(np.ones(1, np.float32)).to("wgpu")
        devices.append(("ox wgpu", "wgpu"))
    except Exception:
        pass
    tables = {}
    for label, kind in devices:
        put = {"cpu": lambda t: t, "cuda": lambda t: t.cuda(), "wgpu": lambda t: t.to("wgpu")}[kind]
        d = {k: put(ox.from_numpy(v)) for k, v in data.items()}
        col = {}
        if kind != "cpu":
            # an idle GPU runs its first ~0.2 s at low clocks: without this the first case measured ~5x slow
            t_end = time.perf_counter() + 0.3
            while time.perf_counter() < t_end:
                sync_ox(kind, d["x"] * 1.5)
        for name, f in cases:
            try:
                col[name] = timed(lambda: f(d, OF), lambda o: sync_ox(kind, o), args.iters)
            except Exception as e:  # an op the backend lacks
                col[name] = f"err: {str(e)[:40]}"
        # host <-> device copies of the 16 MB x
        if kind != "cpu":
            col["copy H2D 16MB"] = timed(lambda: put(ox.from_numpy(data["x"])), lambda o: sync_ox(kind, o), args.iters)
            col["copy D2H 16MB"] = timed(lambda: d["x"].to("cpu").to_numpy(), lambda o: None, args.iters)
        tables[label] = col
    if torch is not None:
        tdevs = [("torch cpu", "cpu")] + ([("torch cuda", "cuda")] if torch.cuda.is_available() else [])
        for label, dev in tdevs:
            d = {k: torch.tensor(v, device=dev) for k, v in data.items()}
            sync = (lambda o: torch.cuda.synchronize()) if dev == "cuda" else (lambda o: None)
            tables[label] = {name: timed(lambda: f(d, TF), sync, args.iters) for name, f in cases}
    labels = list(tables)
    names = [c[0] for c in cases] + ["copy H2D 16MB", "copy D2H 16MB"]
    print(f"{'op (us)':18s}" + "".join(f"{lab:>13s}" for lab in labels))
    for n in names:
        row = [tables[lab].get(n, "") for lab in labels]
        print(f"{n:18s}" + "".join(f"{v:13.0f}" if isinstance(v, float) else f"{str(v)[:12]:>13s}" for v in row))


if __name__ == "__main__":
    main()
