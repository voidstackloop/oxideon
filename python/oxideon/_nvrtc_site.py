"""Run before the native module loads: lets the CUDA backend find a pip-installed NVRTC / cuBLAS."""


def _nvrtc_site_paths() -> None:
    """Lets the CUDA backend find a pip-installed NVRTC (`nvidia-cuda-nvrtc-cu12` lives in site-packages): the native loader
    reads OXIDEON_NVRTC_SITE when the first CUDA kernel is built. Without NVRTC every `.cu` kernel fell back to the CPU, so
    CUDA tensors ran most operations slower than host ones. An explicit setting is kept and extended, never replaced."""
    import os
    import site
    import sys
    try:
        found = [p for p in [*site.getsitepackages(), site.getusersitepackages(), *sys.path]
                 if isinstance(p, str) and p and any(os.path.isdir(os.path.join(p, "nvidia", d)) for d in ("cuda_nvrtc", "cublas"))]
    except Exception:
        return
    if found:
        sep = ";" if os.name == "nt" else ":"
        have = [p for p in os.environ.get("OXIDEON_NVRTC_SITE", "").split(sep) if p]
        os.environ["OXIDEON_NVRTC_SITE"] = sep.join(have + [p for p in dict.fromkeys(found) if p not in have])


_nvrtc_site_paths()
