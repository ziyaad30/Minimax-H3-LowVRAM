"""Direct PyCharm smoke/parity/speed test for the optional H3 cuBLASLt backend."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from studio.kernels import cublaslt_fp32


def timed(fn, repeats=5):
    values=[]
    for _ in range(repeats):
        torch.cuda.synchronize()
        start=time.perf_counter()
        result=fn()
        torch.cuda.synchronize()
        values.append(time.perf_counter()-start)
    return sorted(values)[len(values)//2], result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    print(f"CONFIG | {torch.cuda.get_device_name()} | cuBLASLt FP32")
    cases=((7000,512),(7000,768),(7168,128),(7300,512),(7300,896),(7500,384),(7500,1024),(7700,256),(7700,768),(7900,512),(7900,1792))
    for tokens,rows in cases:
        x=torch.randn(tokens,14336,device="cuda",dtype=torch.float32)
        w=torch.randn(rows,14336,device="cuda",dtype=torch.float32)
        try:
            t_ref,ref=timed(lambda:F.linear(x,w))
            t_new,out=timed(lambda:cublaslt_fp32.linear(x,w))
            torch.cuda.synchronize()
            err=(ref-out).abs()
            max_err=float(err.max().item())
            mean_err=float(err.mean().item())
            speed=t_ref/t_new if t_new else 0.0
            print(f"CASE | tokens={tokens} rows={rows} | linear={t_ref:.3f}s | cublaslt={t_new:.3f}s | speedup={speed:.2f}x | max={max_err:.3g} mean={mean_err:.3g}",flush=True)
            del x,w,ref,out,err
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"CASE | tokens={tokens} rows={rows} | ERROR={type(exc).__name__}: {exc}",flush=True)
            raise
    print("RESULT | cuBLASLt FP32 parity/speed test complete; production unchanged")


if __name__=="__main__":
    main()
