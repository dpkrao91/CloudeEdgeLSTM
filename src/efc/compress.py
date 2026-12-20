"""Compression and deployment measurements for EVERY deep model (R1.5, R1.6).

Pipeline: FP32 -> 40 % global unstructured magnitude pruning (+ short fine-tune)
-> INT8 dynamic post-training quantisation (torch.ao.quantization.quantize_dynamic
on nn.Linear / nn.LSTM / nn.GRU; Conv1d layers stay FP32 because PyTorch dynamic
quantisation does not cover them).

Reported separately (never mixed):
* parameters and non-zero parameters,
* serialized file size (torch.save of the state dict) and its zip-compressed size
  (unstructured zeros only save storage once the file is compressed or stored sparsely),
* PEAK RUNTIME MEMORY: max resident set size of a fresh Python process that loads
  the model and runs inference, minus the RSS of the same process just before loading,
* batch-1 CPU latency (median / p95 over ``reps`` runs, after warm-up) at 1 and 4 threads.

Runtime: PyTorch eager mode on CPU (x86: fbgemm/x86 engine; ARM: qnnpack). PyTorch's
dense kernels do NOT exploit unstructured sparsity, so pruning by itself is not
expected to reduce latency.
"""
from __future__ import annotations

import io
import json
import os
import platform
import subprocess
import sys
import zlib
from typing import Dict

import torch
import torch.nn as nn

PRUNABLE = (nn.Linear, nn.Conv1d)


def _prunable_params(model: nn.Module):
    """(name, parameter) for every weight matrix of Linear / Conv1d / LSTM / GRU layers."""
    out = []
    for mname, m in model.named_modules():
        for pname, p in m.named_parameters(recurse=False):
            if isinstance(m, PRUNABLE) and pname == "weight":
                out.append((f"{mname}.{pname}", p))
            elif isinstance(m, (nn.LSTM, nn.GRU)) and pname.startswith("weight_"):
                out.append((f"{mname}.{pname}", p))
    return out


@torch.no_grad()
def global_prune(model: nn.Module, amount: float) -> Dict[str, torch.Tensor]:
    """Global unstructured L1 (magnitude) pruning across all weight matrices.
    Returns the binary masks so they can be re-applied during fine-tuning."""
    params = _prunable_params(model)
    flat = torch.cat([p.detach().abs().flatten().cpu() for _, p in params])
    k = int(amount * flat.numel())
    if k == 0:
        return {n: torch.ones_like(p) for n, p in params}
    thr = flat.kthvalue(k).values.item()
    masks = {}
    for n, p in params:
        masks[n] = (p.detach().abs() > thr).to(p.dtype)
        p.mul_(masks[n])
    return masks


@torch.no_grad()
def apply_masks(model: nn.Module, masks: Dict[str, torch.Tensor]) -> None:
    for n, p in _prunable_params(model):
        if n in masks:
            p.mul_(masks[n].to(p.device))


def quantize_int8(model: nn.Module) -> nn.Module:
    eng = "qnnpack" if platform.machine().lower() in ("aarch64", "arm64", "armv7l") else None
    if eng and eng in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = eng
    model = model.cpu().eval()
    return torch.ao.quantization.quantize_dynamic(model, {nn.Linear, nn.LSTM, nn.GRU}, dtype=torch.qint8)


def count_nonzero(model: nn.Module) -> Dict[str, int]:
    tot = nz = 0
    for t in list(model.state_dict().values()):
        if isinstance(t, torch.Tensor) and t.is_floating_point():
            tot += t.numel()
            nz += int((t != 0).sum())
    return {"params": tot, "nonzero": nz}


def file_sizes(model: nn.Module, path: str) -> Dict[str, float]:
    """Save the full module (needed by the isolated benchmark) and report sizes."""
    torch.save(model, path)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    raw = buf.getvalue()
    return {"file_mb": os.path.getsize(path) / 2 ** 20,
            "state_dict_mb": len(raw) / 2 ** 20,
            "state_dict_zip_mb": len(zlib.compress(raw, 9)) / 2 ** 20}


BENCH_CODE = r"""
import json, sys, time, gc, os, platform
import numpy as np, torch
sys.path.insert(0, {src!r})
torch.set_num_threads({threads})
if platform.machine().lower() in ("aarch64","arm64","armv7l") and "qnnpack" in torch.backends.quantized.supported_engines:
    torch.backends.quantized.engine = "qnnpack"
LINUX = os.path.exists('/proc/self/status')
def status(key):
    with open('/proc/self/status') as fh:
        for line in fh:
            if line.startswith(key):
                return int(line.split()[1]) / 1024
    return float('nan')
def rss():
    if LINUX:
        return status('VmRSS')
    import psutil
    return psutil.Process().memory_info().rss / 2**20
def reset_hwm():
    if not LINUX:
        return False
    try:
        with open('/proc/self/clear_refs', 'w') as fh:
            fh.write('5')
        return True
    except OSError:
        return False
def peak():
    if LINUX:
        return status('VmHWM')
    import psutil
    mi = psutil.Process().memory_info()
    return getattr(mi, 'peak_wset', mi.rss) / 2**20      # Windows: peak working set
x = torch.randn(1, {L}, {F})
torch.nn.functional.linear(x, torch.randn(4, {F}))         # warm runtime so start-up is not billed to the model
gc.collect(); base = rss(); ok = reset_hwm()
peak_before = peak()
m = torch.load({path!r}, weights_only=False, map_location='cpu').eval()
with torch.inference_mode():
    for _ in range(20): m(x)
    ts = []
    for _ in range({reps}):
        t0 = time.perf_counter(); m(x); ts.append((time.perf_counter() - t0) * 1e3)
hwm = peak()
# without a resettable high-water mark, the increment is measured against the peak reached before loading
ref = base if ok else max(base, peak_before)
print(json.dumps({{"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)),
                  "process_peak_rss_mb": hwm, "rss_before_load_mb": base,
                  "peak_increment_mb": max(hwm - ref, rss() - base), "hwm_reset": ok,
                  "platform": platform.platform()}}))
"""


def bench_isolated(path: str, L: int, F: int, threads: int, reps: int) -> Dict:
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = BENCH_CODE.format(src=src, threads=threads, L=L, F=F, path=path, reps=reps)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1800)
    if out.returncode != 0:
        return {"error": out.stderr[-500:]}
    return json.loads(out.stdout.strip().splitlines()[-1])


def host_info() -> Dict:
    info = {"python": sys.version.split()[0], "torch": torch.__version__, "machine": platform.machine(),
            "processor": platform.processor(), "system": platform.system(),
            "quant_engine": torch.backends.quantized.engine, "cpu_count": os.cpu_count()}
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if "model name" in line:
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        info["cpu_model"] = platform.processor() or platform.machine()
    return info
