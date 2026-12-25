#!/usr/bin/env python3
"""Pair actual CPU attention decode timings on the same host. PyTorch math
SDPA with native GQA flag; cache already resident for both implementations.
No training/prefill/whole-LM speed comparison is inferred from this."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import time

def main():
    import torch
    import torch.nn.functional as F
    p=argparse.ArgumentParser()
    p.add_argument("--nim",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    rows={}
    with open(a.nim,newline="") as f:
        for r in csv.DictReader(f):
            if r["phase"]!="attention_decode":continue
            key=(r["dtype"],int(r["threads"]),int(r["context"]),int(r["head_width"]),
                 int(r["heads"]),int(r["kv_heads"]))
            rows.setdefault(key,[]).append(float(r["ms"]))
    expected={(dt,th,n,d,4,g) for dt in ("f32","f64") for th in (1,4)
              for n in (128,512,2048,8192) for d,g in ((64,1),(64,2),(64,4),(128,2))}
    assert set(rows)==expected
    results=[]
    for (dtype,threads,n,d,h,g),nim in sorted(rows.items()):
        assert len(nim)==3 and all(math.isfinite(x) and x>0 for x in nim)
        dt=torch.float64 if dtype=="f64" else torch.float32
        torch.set_num_threads(threads)
        def pattern(shape,seed):
            return (((torch.arange(math.prod(shape),dtype=torch.int64)*17+seed*13)%97)-48).to(dt).reshape(shape)/512
        q,k,v=pattern((1,h,1,d),3),pattern((1,g,n,d),1),pattern((1,g,n,d),2)
        samples=[]
        iters=4 if n>=2048 else 8
        with torch.inference_mode(),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            def run():
                # Single query is the last absolute position, so all keys
                # are visible. Math SDPA's GQA handling is timed, not pre-expanded.
                return F.scaled_dot_product_attention(q,k,v,enable_gqa=(g!=h),dropout_p=0.0)
            for _ in range(iters):run()
            for _ in range(3):
                start=time.perf_counter_ns()
                for _ in range(iters):result=run()
                samples.append((time.perf_counter_ns()-start)/1e6/iters)
            assert result.shape==q.shape and torch.isfinite(result).all()
        nm,tm=statistics.median(nim),statistics.median(samples)
        results.append(dict(dtype=dtype,threads=threads,context=n,head_width=d,heads=h,
                            kv_heads=g,nim_ms=nim,torch_ms=samples,nim_median_ms=nm,
                            torch_median_ms=tm,nim_over_torch=nm/tm))
    Path(a.output).write_text(json.dumps(dict(torch=torch.__version__,backend="SDPA math CPU",
        scope="single-query resident KV decode; no compilation or cache construction",rows=results),indent=2)+"\n")
    print("Paired CPU attention decode timing:",len(results),"configurations (no speed gate)")

if __name__=="__main__":main()
