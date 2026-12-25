#!/usr/bin/env python3
"""Check paired benchmark completeness and summarize median speedups.
No hardware-independent performance gate; report fallback and measured ISA.
"""
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path
from collections import defaultdict

def summarize(path):
    groups=defaultdict(dict)
    keys=("phase","dtype","threads","context","head_width","heads","kv_heads","backend")
    with Path(path).open(newline="") as f:
        for r in csv.DictReader(f):
            key=tuple(r[k] for k in keys)
            mode=r["policy"]
            rep=int(r["rep"]); ms=float(r["ms"])
            assert 0<=rep<5 and math.isfinite(ms) and ms>0
            assert int(r["score_vector_keys"])+int(r["score_scalar_keys"])==int(r["heads"])*int(r["context"])
            assert int(r["score_replay_keys"])==0
            if mode=="takScalar":assert r["isa"]=="isaScalar" and int(r["score_vector_keys"])==int(r["value_vector_tiles"])==0
            g=groups[key].setdefault(mode,{})
            assert rep not in g
            g[rep]=r
    expected={(dt,str(t),str(n),str(d),"4",str(g),"backendAuto") for dt in ("f32","f64")
              for t in (1,2,4,8) for n in (128,512,2048,8192) for d,g in ((64,1),(64,2),(64,4),(128,2))}
    assert {k[1:] for k in groups if k[0]=="paired"}==expected
    result=[]
    for key,modes in sorted(groups.items()):
        required={"takScalar","takAuto","takScoreOnly","takValuesOnly"} if key[0]=="ablation" else {"takScalar","takAuto"}
        assert set(modes)==required,(key,modes.keys())
        assert all(set(r)==set(range(5)) for r in modes.values())
        base=statistics.median(float(r["ms"]) for r in modes["takScalar"].values())
        row=dict(zip(keys,key))
        row["modes"]={}
        for policy,reps in modes.items():
            samples=[float(reps[i]["ms"]) for i in range(5)]
            first=reps[0]
            m=statistics.median(samples)
            assert all(r["isa"]==first["isa"] and r["kv_bytes"]==first["kv_bytes"] for r in reps.values())
            assert first["kv_bytes"]==modes["takScalar"][0]["kv_bytes"]
            row["modes"][policy]={"median_ms":m,"min_ms":min(samples),"max_ms":max(samples),
               "scalar_over_mode":base/m,"isa":first["isa"],
               "score_vector_keys":int(first["score_vector_keys"]),
               "value_vector_tiles":int(first["value_vector_tiles"]),
               "worker_chunks":int(first["worker_chunks"]),"estimated_work":float(first["estimated_work"]),
               "kv_bytes":int(first["kv_bytes"]),"context_peak_bytes":int(first["context_peak_bytes"])}
        result.append(row)
    paired=[r for r in result if r["phase"]=="paired"]
    for dt in ("f32","f64"):
        ratios=[r["modes"]["takAuto"]["scalar_over_mode"] for r in paired if r["dtype"]==dt]
        print(dt,"paired median speedup",round(statistics.median(ratios),3),
              "min/max",round(min(ratios),3),round(max(ratios),3),
              "wins",sum(x>1 for x in ratios),"/",len(ratios))
    return {"schema":1,"scope":"resident KV single query, same cache, alternating policies, no setup",
            "groups":result}

def summarize_backward(path):
    keys=("phase","dtype","threads","context","head_width","heads","kv_heads","backend")
    groups=defaultdict(lambda:defaultdict(dict))
    with Path(path).open(newline="") as f:
        for r in csv.DictReader(f):
            key=tuple(r[k] for k in keys)
            mode=r["policy"]+"/"+r["accumulation"]
            rep=int(r["rep"]); ms=float(r["ms"])
            assert 0<=rep<5 and math.isfinite(ms) and ms>0
            n,d,h,g=map(int,(r["context"],r["head_width"],r["heads"],r["kv_heads"]))
            visible=h*n*(n+1)//2
            for phase in ("score","dp"):
                assert int(r[phase+"_vector_keys"])+int(r[phase+"_scalar_keys"])==visible
                assert int(r[phase+"_replay_keys"])==0
            if r["policy"]=="takScalar":
                assert r["isa"]=="isaScalar"
                assert all(int(r[k])==0 for k in ("score_vector_keys","dp_vector_keys","update_vector_tiles"))
            size=4 if r["dtype"]=="f32" else 8
            expected=(h*n*d+g*min(64,n)*2*d)*size if r["accumulation"]=="tgaCompensated" else 0
            assert float(r["correction_bytes"])==expected and float(r["delta_bytes"])==h*n*size
            assert rep not in groups[key][mode]
            groups[key][mode][rep]=r
    expected={(dt,str(t),str(n),str(d),"4",str(g),"backendAuto") for dt in ("f32","f64")
              for t in (1,4) for n in (32,128,256) for d,g in ((64,1),(64,2),(64,4),(128,2))}
    assert {k[1:] for k in groups if k[0]=="backward"}==expected
    result=[]
    required={p+"/"+a for p in ("takScalar","takAuto") for a in ("tgaNative","tgaCompensated")}
    for key,modes in sorted(groups.items()):
        assert set(modes)==required and all(set(r)==set(range(5)) for r in modes.values())
        row=dict(zip(keys,key));row["modes"]={}
        native=statistics.median(float(r["ms"]) for r in modes["takScalar/tgaNative"].values())
        comp=statistics.median(float(r["ms"]) for r in modes["takScalar/tgaCompensated"].values())
        for mode,reps in modes.items():
            samples=[float(reps[i]["ms"]) for i in range(5)]
            first=reps[0];m=statistics.median(samples)
            assert all(r["isa"]==first["isa"] and r["correction_bytes"]==first["correction_bytes"] for r in reps.values())
            row["modes"][mode]={"median_ms":m,"min_ms":min(samples),"max_ms":max(samples),
               "native_scalar_over_mode":native/m,"comp_scalar_over_mode":comp/m,
               "isa":first["isa"],"correction_bytes":float(first["correction_bytes"]),
               "delta_bytes":float(first["delta_bytes"]),"score_vector_keys":int(first["score_vector_keys"]),
               "dp_vector_keys":int(first["dp_vector_keys"]),"update_vector_tiles":int(first["update_vector_tiles"]),
               "worker_chunks":int(first["worker_chunks"])}
        result.append(row)
    for dt in ("f32","f64"):
        rows=[r["modes"] for r in result if r["phase"]=="backward" and r["dtype"]==dt]
        for field in ("native_scalar_over_mode","comp_scalar_over_mode"):
            ratios=[r["takAuto/tgaCompensated"][field] for r in rows]
            print(dt,"compensated auto vs",field,"median",round(statistics.median(ratios),3),
                  "min/max",round(min(ratios),3),round(max(ratios),3),"wins",sum(x>1 for x in ratios),"/",len(ratios))
    return {"schema":1,"scope":"causal full-sequence backward, forward/cache construction excluded, four alternating policies; scalar native is the new tiled reference, not a separately timed old release","groups":result}

def optional_torch_backward(rows):
    # No installation/network access from a benchmark. Same host, inputs,
    # dtype, thread count and cached forward, but the implementations may
    # retain different intermediates. This is backward only, not a complete
    # training-step or peak-memory comparison.
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        return {"status":"unavailable","reason":str(exc)}
    if not hasattr(torch.nn,"attention") or not hasattr(torch.nn.attention,"sdpa_kernel"):
        return {"status":"unavailable","reason":"PyTorch SDPA math backend selector unavailable","torch":torch.__version__}
    results=[]
    for r in rows:
        if r["phase"]!="attention" or r["backend"]!="backendAuto":continue
        dtype=r["dtype"];threads=int(r["threads"]);n=int(r["rows"]);d=int(r["inner"]);g=int(r["kv_heads"]);h=4
        dt=torch.float64 if dtype=="f64" else torch.float32
        torch.set_num_threads(threads)
        def pattern(shape,seed):
            return (((torch.arange(math.prod(shape),dtype=torch.int64)*17+seed*13)%97)-48).to(dt).reshape(shape)/512
        q,k,v=[x.requires_grad_() for x in (pattern((1,h,n,d),3),pattern((1,g,n,d),1),pattern((1,g,n,d),2))]
        dy=pattern((1,h,n,d),4)
        # Native SDPA math/GQA retains its own saved intermediates. No
        # manual head replication or prepare work in the timed region.
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            y=F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=(g!=h),dropout_p=0.0)
            def run():
                return torch.autograd.grad(y,(q,k,v),dy,retain_graph=True)
            out=run()
            assert all(torch.isfinite(x).all() for x in out)
            samples=[]
            for _ in range(5):
                start=time.perf_counter_ns()
                run()
                samples.append((time.perf_counter_ns()-start)/1e6)
        tm=statistics.median(samples)
        results.append(dict(dtype=dtype,threads=threads,context=n,head_width=d,kv_heads=g,
            nim_isa=r["isa"],nim_median_ms=r["median_ms"],torch_ms=samples,torch_median_ms=tm,
            torch_over_nim=tm/r["median_ms"]))
    return {"status":"measured","torch":torch.__version__,"backend":"SDPA math CPU",
            "scope":"backward-only, saved forward; different cache strategies, no total training/memory comparison","groups":results}

def summarize_lot56(path):
    keys=("phase","dtype","threads","rows","inner","cols","kv_heads","backend","policy")
    groups=defaultdict(dict)
    with Path(path).open(newline="") as f:
        for r in csv.DictReader(f):
            key=tuple(r[k] for k in keys)
            rep=int(r["rep"]); ms=float(r["ms"])
            assert 0<=rep<5 and math.isfinite(ms) and ms>0 and rep not in groups[key]
            if r["phase"]=="contraction":
                assert int(r["native_cells"])+int(r["scalar_cells"])==int(r["rows"])*int(r["cols"])
                assert float(r["scratch_payload_bytes"])==0
            else:
                n=int(r["rows"])
                assert int(r["native_cells"])+int(r["scalar_cells"])==4*n*(n+1)//2
            groups[key][rep]=r
    backends={k[-2] for k in groups}
    expected=set()
    for dtype in ("f32","f64"):
        for t in (1,2,4,8):
            for be in backends:
                expected.update(("attention",dtype,str(t),"128",str(d),str(d),str(g),be,"compensated")
                    for d in (64,128) for g in (1,2,4))
                expected.update(("contraction",dtype,str(t),str(m),str(k),str(n),"0",be,p)
                    for m,k,n in ((33,65,129),(128,128,128),(128,256,256)) for p in ("rounded","accurate"))
    assert "backendAuto" in backends and set(groups)==expected
    result=[]
    for key,reps in sorted(groups.items()):
        assert set(reps)==set(range(5))
        samples=[float(reps[i]["ms"]) for i in range(5)]
        r=reps[0]
        assert all(x["isa"]==r["isa"] and x["scratch_payload_bytes"]==r["scratch_payload_bytes"] for x in reps.values())
        result.append(dict(zip(keys,key))|dict(isa=r["isa"],samples_ms=samples,
            median_ms=statistics.median(samples),native_cells=int(r["native_cells"]),
            scalar_cells=int(r["scalar_cells"]),chunks=int(r["chunks"]),
            scratch_payload_bytes=float(r["scratch_payload_bytes"])))
    print("Lot 56 interleaved ISA/product-policy benchmark:",len(result),"groups,",5*len(result),"samples")
    return {"schema":1,"scope":"warm cached backward and complete-cell contractions; alternating backends/policies, no speed gate",
            "groups":result,"torch_backward":optional_torch_backward(result)}

if __name__=="__main__":
    report=(summarize_backward if sys.argv[3:]==["--backward"] else
            summarize_lot56 if sys.argv[3:]==["--lot56"] else summarize)
    Path(sys.argv[2]).write_text(json.dumps(report(sys.argv[1]),indent=2)+"\n")
