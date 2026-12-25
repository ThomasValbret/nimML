"""Paired CPU timings of the same strict MLP training workload.
Torch's CPU backend is not forced scalar; compare Nim's backendAuto only.
Wall times include each framework's public API overhead, not compilation.
"""
import argparse
import csv
import json
import statistics
import time
from itertools import product
from pathlib import Path

def stats(rows, keys):
    return {k: statistics.median(int(r[k]) for r in rows) for k in keys}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--nim",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    import torch
    torch.set_num_interop_threads(1)
    nim=list(csv.DictReader(args.nim.open()))
    fields=("predict_ns","forward_backward_ns","step_ns")
    rows=[]
    for (batch,ni,nh,no),threads,dt in product(
            [(4,16,16,8),(16,64,64,32),(32,128,128,64),(64,256,256,128)], [1,4], ["F32","F64"]):
        torch.set_num_threads(threads)
        dtype=torch.float32 if dt=="F32" else torch.float64
        def filled(shape,salt):
            n=1
            for d in shape:n*=d
            return torch.tensor([((i*3+salt)%17-8)/64 for i in range(n)],dtype=dtype).reshape(shape)
        w=[filled(shape,s).requires_grad_() for shape,s in
           [((ni,nh),1),((nh,),2),((nh,no),3),((no,),4)]]
        x=filled((batch,ni),5);y=filled((batch,no),6)
        o=torch.optim.AdamW(w,lr=0.001,foreach=False,fused=False)
        def pred():
            return torch.tanh(x@w[0]+w[1])@w[2]+w[3]
        samples=[]
        for i in range(7):
            phase="first" if i==0 else "warmup" if i==1 else "warm"
            t=time.perf_counter_ns()
            with torch.no_grad(): output=pred()
            p=time.perf_counter_ns()-t
            if output.shape!=(batch,no): raise AssertionError("prediction shape")
            t=time.perf_counter_ns()
            loss=((pred()-y)**2).mean()
            loss.backward()
            b=time.perf_counter_ns()-t
            t=time.perf_counter_ns()
            o.step();o.zero_grad(set_to_none=True)
            st=time.perf_counter_ns()-t
            if not torch.isfinite(loss): raise AssertionError("nonfinite benchmark")
            samples.append(dict(phase=phase,repeat=i,predict_ns=p,forward_backward_ns=b,step_ns=st))
        ts=stats([r for r in samples if r["phase"]=="warm"],fields)
        for mode in ("tdmManual","tdmAutograd"):
            n=[r for r in nim if r["backend"]=="backendAuto" and r["mode"]==mode
               and r["dtype"]==dt and int(r["threads"])==threads and r["phase"]=="warm"
               and tuple(int(r[k]) for k in ("batch","in","hidden","out"))==(batch,ni,nh,no)]
            if len(n)!=5: raise AssertionError("Nim warm sample coverage mismatch")
            ns=stats(n,fields)
            rows.append(dict(shape=[batch,ni,nh,no],threads=threads,dtype=dt,
                nim_mode=mode,torch_mode="autograd",nim_last_forward_isa=n[0]["last_forward_isa"],
                nim_median_ns=ns,torch_median_ns=ts,
                nim_to_torch_ratio={k:ns[k]/max(ts[k],1) for k in fields},
                nim_samples=n,torch_samples=samples))
    args.output.write_text(json.dumps({"schema":"nimml-typed-mlp-timing/v1",
        "torch_version":torch.__version__,"results":rows},indent=2)+"\n")
    print("Paired CPU timing groups:",len(rows))
    for row in rows:
        n,t=row["nim_median_ns"],row["torch_median_ns"]
        print("TIMING",row["shape"],row["threads"],row["dtype"],row["nim_mode"],
              "nim_ms",*[round(v/1e6,5) for v in n.values()],
              "torch_ms",*[round(v/1e6,5) for v in t.values()],
              "train_ratio",round((n["forward_backward_ns"]+n["step_ns"])/
                                  max(1,t["forward_backward_ns"]+t["step_ns"]),4))
if __name__=="__main__": main()
