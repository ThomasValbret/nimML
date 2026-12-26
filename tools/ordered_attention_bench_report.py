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
    except (ImportError,OSError) as exc:
        return {"status":"unavailable","reason":str(exc)}
    if not hasattr(torch.nn,"attention") or not hasattr(torch.nn.attention,"sdpa_kernel"):
        return {"status":"unavailable","reason":"PyTorch SDPA math backend selector unavailable","torch":torch.__version__}
    results=[]
    unavailable=[]
    for r in rows:
        if r["phase"]!="attention" or r["backend"]!="backendAuto":continue
        dtype=r["dtype"];threads=int(r["threads"]);n=int(r["rows"]);d=int(r["inner"]);g=int(r["kv_heads"]);h=4
        dt=torch.float64 if dtype=="f64" else torch.float32
        torch.set_num_threads(threads)
        def pattern(shape,seed):
            return (((torch.arange(math.prod(shape),dtype=torch.int64)*17+seed*13)%97)-48).to(dt).reshape(shape)/512
        q,k,v=[x.requires_grad_() for x in (pattern((1,h,n,d),3),pattern((1,g,n,d),1),pattern((1,g,n,d),2))]
        dy=pattern((1,h,n,d),4)
        geom=dict(dtype=dtype,threads=threads,context=n,head_width=d,kv_heads=g)
        # Native SDPA math/GQA retains its own saved intermediates. No
        # manual head replication or prepare work in the timed region.
        try:
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                kwargs={"enable_gqa":True} if g!=h else {}
                y=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.0,**kwargs)
                def run():
                    return torch.autograd.grad(y,(q,k,v),dy,retain_graph=True)
                out=run()
                assert all(torch.isfinite(x).all() for x in out)
                samples=[]
                for _ in range(5):
                    start=time.perf_counter_ns()
                    run()
                    samples.append((time.perf_counter_ns()-start)/1e6)
        except (TypeError,NotImplementedError,RuntimeError) as exc:
            # An installed distro build may lack GQA/SDPA kernels. Do not
            # mislabel it as a Nim failure or invent a throughput value.
            unavailable.append(geom|{"reason":str(exc)})
            continue
        tm=statistics.median(samples)
        assert math.isfinite(tm) and tm>0
        results.append(geom|dict(nim_isa=r["isa"],nim_median_ms=r["median_ms"],torch_ms=samples,
            torch_median_ms=tm,torch_over_nim=tm/r["median_ms"]))
    return {"status":("partial" if results else "unavailable") if unavailable else "measured",
            "torch":torch.__version__,"torch_config":torch.__config__.show(),"backend":"SDPA math CPU",
            "scope":"backward-only, saved forward; different cache strategies, no total training/memory comparison",
            "groups":results,"unavailable":unavailable}


def summarize_lot56(path, tuned=False):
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
            if tuned:
                phase=r["tuning_phase"]
                if r["backend"]!="backendAuto":
                    assert phase=="otpBypass"
                if phase=="otpSettled":
                    assert int(r["tuning_completed"])==8
                    assert min(int(r["tuning_avx2_ns"]),int(r["tuning_avx512_ns"]))>0
                    a=[int(r[f"avx2_pair{i}_ns"]) for i in range(3)]
                    b=[int(r[f"avx512_pair{i}_ns"]) for i in range(3)]
                    assert min(a+b)>0
                    assert statistics.median(a)==int(r["tuning_avx2_ns"])
                    assert statistics.median(b)==int(r["tuning_avx512_ns"])
                    narrow=(sum(x*1.05<y for x,y in zip(a,b))>=2 and statistics.median(a)*1.05<statistics.median(b))
                    assert r["isa"]==("isaAvx2Fma" if narrow else "isaAvx512Fma")
                else:
                    assert phase=="otpBypass",(key,phase)
            groups[key][rep]=r
    backends={k[-2] for k in groups}
    if tuned and {"backendAvx2","backendAvx512"}<=backends:
        assert all(r["tuning_phase"]=="otpSettled" for key,reps in groups.items()
                   if key[-2]=="backendAuto" for r in reps.values())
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
        if tuned:
            assert all(x["tuning_phase"]==r["tuning_phase"] and x["tuning_completed"]==r["tuning_completed"]
                       and x["tuning_avx2_ns"]==r["tuning_avx2_ns"] and x["tuning_avx512_ns"]==r["tuning_avx512_ns"]
                       for x in reps.values())
            result[-1]["tuning"]={"phase":r["tuning_phase"],"completed":int(r["tuning_completed"]),
                "avx2_ns":int(r["tuning_avx2_ns"]),"avx512_ns":int(r["tuning_avx512_ns"]),
                "avx2_samples_ns":[int(r[f"avx2_pair{i}_ns"]) for i in range(3)],
                "avx512_samples_ns":[int(r[f"avx512_pair{i}_ns"]) for i in range(3)]}
            assert all(x[f"{isa}_pair{i}_ns"]==r[f"{isa}_pair{i}_ns"]
                       for x in reps.values() for isa in ("avx2","avx512") for i in range(3))
    comparison=[]
    if tuned:
        grouped=defaultdict(dict)
        for r in result:
            grouped[tuple(r[k] for k in keys if k!="backend")][r["backend"]]=r
        for key,rs in grouped.items():
            auto=rs["backendAuto"]
            explicit=[r for b,r in rs.items() if b!="backendAuto"]
            if explicit:
                best=min(explicit,key=lambda r:r["median_ms"])
                comparison.append(dict(zip((k for k in keys if k!="backend"),key))|dict(
                    auto_isa=auto["isa"],best_explicit_isa=best["isa"],
                    auto_over_best=auto["median_ms"]/best["median_ms"],
                    tuning=auto["tuning"]))
    print("Lot",57 if tuned else 56,"interleaved ISA/product-policy benchmark:",len(result),"groups,",5*len(result),"samples")
    return {"schema":2 if tuned else 1,"scope":"warm cached backward and complete-cell contractions; alternating backends/policies, no speed gate",
            "groups":result,"auto_vs_best":comparison,"torch_backward":optional_torch_backward(result)}

def summarize_lm57(path):
    keys=("dtype","threads","d","hidden","tokens","layers","heads","kv_heads","vocab","policy")
    groups=defaultdict(dict)
    for r in csv.DictReader(Path(path).open(newline="")):
        key=tuple(r[k] for k in keys)
        rep=int(r["rep"]); ms=float(r["ms"])
        assert 0<=rep<3 and rep not in groups[key] and math.isfinite(ms) and ms>0
        assert math.isfinite(float(r["sum_loss"])) and int(r["accounted_peak_bytes"])>0
        groups[key][rep]=r
    policies=("tgpRounded","tgpAffineOnly","tgpNormOnly","tgpAccurate","tgpNormResidual","tgpAccurateResidual")
    expected={(dt,str(t),"256","384","32","2","4","2","128",p)
              for dt in ("f32","f64") for t in (1,4) for p in policies}
    assert set(groups)==expected
    result=[]
    for key,reps in sorted(groups.items()):
        assert set(reps)==set(range(3))
        samples=[float(reps[i]["ms"]) for i in range(3)]
        result.append(dict(zip(keys,key))|dict(samples_ms=samples,median_ms=statistics.median(samples),
            sum_loss=float(reps[0]["sum_loss"]),accounted_peak_bytes=max(int(r["accounted_peak_bytes"]) for r in reps.values())))
    rounded={(r["dtype"],r["threads"]):r["median_ms"] for r in result if r["policy"]=="tgpRounded"}
    for r in result:r["relative_to_rounded"]=r["median_ms"]/rounded[r["dtype"],r["threads"]]
    return {"schema":1,"scope":"synthetic two-block LM forward+VJP+gradient commit; two warmups, three alternating samples; excludes optimizer, setup and parameter storage; allocator-accounted peak not RSS; no high-precision oracle", "groups":result}


def summarize_bias_trace(path):
    from decimal import Decimal as D, localcontext
    fixture=Path(__file__).resolve().parents[1]/"tests/fixtures/typed_transformer.json"
    cases={c["name"]:c for c in json.loads(fixture.read_text())}
    fields={"tgpRounded":"grads","tgpAccurate":"accurateGradients","tgpAffineOnly":"affineAccurateGradients",
            "tgpNormOnly":"normAccurateGradients","tgpNormResidual":"normResidualGradients","tgpAccurateResidual":"accurateResidualGradients"}
    rows=[]
    with localcontext() as ctx:
        ctx.prec=85
        for obs in json.loads(Path(path).read_text()):
            if obs["dtype"]!="f64":continue
            for policy,stages in obs["biasAdjoints"].items():
                exact={}
                for stage in stages:
                    key=stage["key"];h,w=stage["shape"];up=stage["upstream"]
                    assert len(up)==h*w and h>0 and w>0
                    sums=[sum((D.from_float(up[i*w+j]) for i in range(h)),D(0)) for j in range(w)]
                    if key in exact:exact[key]=[a+b for a,b in zip(exact[key],sums)]
                    else:exact[key]=sums
                for key,sums in exact.items():
                    for i,frozen in enumerate(sums):
                        got=D.from_float(obs[fields[policy]][key][i])
                        ref=D.from_float(cases[obs["name"]]["oracle"]["grads"][key][i])
                        rows.append(dict(case=obs["name"],policy=policy,key=key,index=i,
                            local_error=str(got-frozen),inherited_vs_rounded_oracle=str(frozen-ref),
                            total_vs_rounded_oracle=str(got-ref),local_correct_round=(float(frozen)==float(got))))
    assert rows
    return {"schema":1,"scope":"Decimal85 sum of exact binary64 frozen adjoints; inherited includes forward and upstream VJP errors plus binary64 rounding of published Decimal oracle; not full stage attribution","rows":rows}


def optional_torch58(groups, repetitions=5, max_context=512):
    """Same saved-forward VJP geometry; default SDPA vs forced math.
    Neither reports the internal selected kernel or equivalent cache memory."""
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        return {"status":"unavailable","reason":str(exc)}
    results,unavailable=[],[]
    for r in groups:
        if r["backend"]!="backendAuto" or r["requested"]!="tbsAuto":continue
        n,d,g,t=map(int,(r["context"],r["head_width"],r["kv_heads"],r["threads"]))
        if n>max_context or t not in (1,4,8):continue
        dt=torch.float64 if r["dtype"]=="f64" else torch.float32
        torch.set_num_threads(t)
        def pattern(shape,seed):
            return (((torch.arange(math.prod(shape),dtype=torch.int64)*17+seed*13)%97)-48).to(dt).reshape(shape)/512
        q,k,v=[x.requires_grad_() for x in (pattern((1,4,n,d),3),pattern((1,g,n,d),1),pattern((1,g,n,d),2))]
        gy=pattern((1,4,n,d),4)
        geom={k:r[k] for k in ("dtype","threads","context","head_width","kv_heads")}
        # Create each saved forward separately; alternate warmed backward
        # calls. Default means framework policy, not a claimed flash kernel.
        runs={}
        from contextlib import nullcontext
        def scope(mode):
            return nullcontext() if mode=="default" else torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
        for mode in ("default","math"):
            try:
                with scope(mode):
                    y=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.0,**({"enable_gqa":True} if g!=4 else {}))
                    for _ in range(2):
                        out=torch.autograd.grad(y,(q,k,v),gy,retain_graph=True)
                    assert all(torch.isfinite(x).all() for x in out)
                    runs[mode]=(y,[])
            except (AttributeError,TypeError,NotImplementedError,RuntimeError) as exc:
                unavailable.append(geom|{"mode":mode,"reason":str(exc)})
        for rep in range(repetitions):
            for mode in list(runs)[::1 if rep%2==0 else -1]:
                y,samples=runs[mode]
                try:
                    with scope(mode):
                        start=time.perf_counter_ns()
                        torch.autograd.grad(y,(q,k,v),gy,retain_graph=True)
                        samples.append((time.perf_counter_ns()-start)/1e6)
                except (AttributeError,TypeError,NotImplementedError,RuntimeError) as exc:
                    unavailable.append(geom|{"mode":mode,"reason":str(exc)})
                    del runs[mode]
        for mode,(_,samples) in runs.items():
            assert len(samples)==repetitions and min(samples)>0
            tm=statistics.median(samples)
            results.append(geom|{"mode":mode,"torch_ms":samples,"torch_median_ms":tm,
                "nim_median_ms":r["median_ms"],"nim_schedule":r["schedule"],"nim_isa":r["isa"],
                "torch_over_nim":tm/r["median_ms"]})
    return {"status":("partial" if results else "unavailable") if unavailable else "measured",
            "torch":torch.__version__,"torch_config":torch.__config__.show(),
            "scope":"CPU cached backward only; different forward caches; default API policy (actual kernel not traced); Nim and Torch runs not interleaved",
            "groups":results,"unavailable":unavailable}

def summarize_lot58(path):
    keys=("dtype","threads","context","head_width","kv_heads","backend","accumulation","requested")
    groups=defaultdict(dict)
    for r in csv.DictReader(Path(path).open(newline="")):
        key=tuple(r[k] for k in keys)
        rep=int(r["rep"]); ms=float(r["ms"])
        assert 0<=rep<5 and math.isfinite(ms) and ms>0 and rep not in groups[key]
        n,d,g,t=map(int,(r["context"],r["head_width"],r["kv_heads"],r["threads"]))
        size=8 if r["dtype"]=="f64" else 4
        stage,waves,qc,kc,ch=map(int,(r["staging_bytes"],r["waves"],r["query_chunks"],r["kv_chunks"],r["chunks"]))
        assert int(r["score_vector_keys"])+int(r["score_scalar_keys"])==4*n*(n+1)//2
        assert int(float(r["delta_bytes"]))==4*n*size
        assert 0<=stage<=4*1024*1024
        correction=int(float(r["correction_bytes"]))
        expected_correction=4*n*d*size if r["accumulation"]=="tgaCompensated" else 0
        if r["schedule"]=="tbsSplit":
            assert r["requested"]!="tbsGroups" and stage>0 and qc>=waves and kc>=waves and ch==qc+kc
            slots=stage//(2*4*n*size)
            assert slots>0 and stage==slots*2*4*n*size and waves==(n+slots-1)//slots
            assert correction==expected_correction and int(r["kv_vector_keys"])==g*n
            assert int(r["query_ns"])>0 and int(r["kv_ns"])>0
        else:
            assert r["schedule"]=="tbsGroups" and stage==waves==qc==kc==0 and 1<=ch<=min(t,g)
            assert int(r["kv_vector_keys"])==int(r["kv_scalar_keys"])==int(r["query_ns"])==int(r["kv_ns"])==0
            if expected_correction:expected_correction+=g*min(64,n)*2*d*size
            assert correction==expected_correction
        phase=r["schedule_phase"]
        if phase=="tspSettled":
            a=[int(r[f"groups_pair{i}_ns"]) for i in range(3)]
            b=[int(r[f"split_pair{i}_ns"]) for i in range(3)]
            assert min(a+b)>0 and int(r["schedule_completed"])==8 and r["requested"]=="tbsAuto"
            choose=sum(y*1.10<x for x,y in zip(a,b))>=2 and statistics.median(b)*1.10<statistics.median(a)
            assert r["schedule_chosen"]==r["schedule"]==("tbsSplit" if choose else "tbsGroups")
        else:assert phase=="tspBypass",(key,phase)
        groups[key][rep]=r
    backends={k[5] for k in groups}
    expected=set()
    for dtype in ("f32","f64"):
        auto=[(t,128,64,g) for t in (1,2,4,8) for g in (1,2,4)]
        auto += [(t,512,64,g) for t in (1,4,8) for g in (1,2)]+[(4,1024,64,1)]
        for t,n,d,g in auto:
            expected.update((dtype,str(t),str(n),str(d),str(g),"backendAuto","tgaCompensated",sc)
                            for sc in ("tbsAuto","tbsGroups","tbsSplit"))
        for be in backends-{"backendAuto"}:
            expected.update((dtype,str(t),"128","128","1",be,p,sc)
                            for t in (1,4) for p in ("tgaNative","tgaCompensated")
                            for sc in ("tbsAuto","tbsGroups","tbsSplit"))
    # Explicit ISA contexts also need 8 real auto-schedule calls to settle.
    assert "backendAuto" in backends and set(groups)==expected
    result=[]
    for key,reps in sorted(groups.items()):
        assert set(reps)==set(range(5))
        r=reps[0];samples=[float(reps[i]["ms"]) for i in range(5)]
        assert all(x["schedule"]==r["schedule"] and x["isa"]==r["isa"] and x["staging_bytes"]==r["staging_bytes"] for x in reps.values())
        result.append(dict(zip(keys,key))|{"schedule":r["schedule"],"isa":r["isa"],
            "samples_ms":samples,"median_ms":statistics.median(samples),"chunks":int(r["chunks"]),
            "query_chunks":int(r["query_chunks"]),"kv_chunks":int(r["kv_chunks"]),"waves":int(r["waves"]),
            "staging_bytes":int(r["staging_bytes"]),"correction_bytes":int(float(r["correction_bytes"])),
            "delta_bytes":int(float(r["delta_bytes"])),
            "query_median_ms":statistics.median(int(x["query_ns"])/1e6 for x in reps.values()),
            "kv_median_ms":statistics.median(int(x["kv_ns"])/1e6 for x in reps.values()),
            "schedule_tuning":{"phase":r["schedule_phase"],"chosen":r["schedule_chosen"],
                "groups_ns":[int(r[f"groups_pair{i}_ns"]) for i in range(3)],
                "split_ns":[int(r[f"split_pair{i}_ns"]) for i in range(3)]}})
    paired=defaultdict(dict)
    for r in result:paired[tuple(r[k] for k in keys[:-1])][r["requested"]]=r
    comparisons=[]
    for key,m in paired.items():
        a,b,c=(m[k] for k in ("tbsGroups","tbsSplit","tbsAuto"))
        comparisons.append(dict(zip(keys[:-1],key))|{"groups_ms":a["median_ms"],"split_ms":b["median_ms"],
            "auto_ms":c["median_ms"],"auto_schedule":c["schedule"],"groups_over_split":a["median_ms"]/b["median_ms"],
            "groups_over_auto":a["median_ms"]/c["median_ms"]})
    print("Lot 58:",len(result),"schedule groups,",len(groups)*5,"validated samples")
    return {"schema":1,"scope":"warm cached backward, interleaved explicit/auto schedules; phase wall times for split only; payload not RSS; no speed gate",
            "groups":result,"comparisons":comparisons,"torch_backward":optional_torch58(result)}

def summarize_lot59(path):
    keys=("dtype","threads","context","head_width","kv_heads","backend","accumulation","arm")
    groups=defaultdict(dict)
    supported={"backendAvx2":"isaAvx2Fma","backendAvx512":"isaAvx512Fma","backendNeon":"isaNeon"}
    for r in csv.DictReader(Path(path).open(newline="")):
        key=tuple(r[k] for k in keys)
        dtype,t,n,d,g,be,mode,arm=key
        t,n,d,g=map(int,(t,n,d,g))
        rep=int(r["rep"]); ms=float(r["ms"])
        assert r["isa"]==supported[be] and 0<=rep<5 and math.isfinite(ms) and ms>0
        assert rep not in groups[key] and dtype in ("f32","f64")
        assert int(r["score_keys"])==int(r["dp_keys"])==4*n*(n+1)//2
        stage,waves,qc,kc,qn,kn,pairs,singles=map(int,(r["staging_bytes"],r["waves"],r["query_chunks"],
            r["kv_chunks"],r["query_ns"],r["kv_ns"],r["kv_pairs"],r["kv_singles"]))
        assert 0<=stage<=4*1024*1024
        size=8 if dtype=="f64" else 4
        if r["schedule"]=="tbsSplit":
            assert arm!="groups" and stage>0 and qc>=waves and kc>=waves and qn>0 and kn>0
            tile=min(64,n)
            slots=min((n+tile-1)//tile,(4*1024*1024)//(2*size*4*n*tile))*tile
            assert stage==2*4*n*slots*size and waves==(n+slots-1)//slots
            assert 2*pairs+singles==g*n
            if r["layout"]=="tblPairs":
                assert arm!="rows" and pairs==g*(n//2) and singles==g*(n%2)
            else:
                assert arm!="pairs" and r["layout"]=="tblRows" and pairs==0 and singles==g*n
        else:
            assert r["schedule"]=="tbsGroups" and r["layout"]=="tblRows" and arm in ("groups","auto")
            assert stage==waves==qc==kc==qn==kn==pairs==singles==0
        a=[int(r[f"groups_pair{i}_ns"]) for i in range(3)]
        b=[int(r[f"split_pair{i}_ns"]) for i in range(3)]
        c=[int(r[f"pair_pair{i}_ns"]) for i in range(3)]
        if r["schedule_phase"]=="tspSettled":
            assert arm=="auto" and int(r["arms"])==3 and int(r["schedule_completed"])==12 and min(a+b+c)>0
            def wins(x,y,ratio):
                return sum(v*ratio<w for v,w in zip(x,y))>=2 and statistics.median(x)*ratio<statistics.median(y)
            chosen="rows" if wins(b,a,1.10) else "groups"
            if wins(c,a,1.10) and (chosen=="groups" or wins(c,b,1.05)):
                chosen="pairs"
            assert r["schedule_chosen"]==r["schedule"]==("tbsGroups" if chosen=="groups" else "tbsSplit")
            assert r["chosen_layout"]==r["layout"]==("tblPairs" if chosen=="pairs" else "tblRows")
        else:
            assert r["schedule_phase"]=="tspBypass" and int(r["arms"])==int(r["schedule_completed"])==0
            assert a==b==c==[0,0,0]
            if arm=="auto":
                assert r["schedule"]=="tbsGroups" and (t<2 or g>t//2)
        groups[key][rep]=r
    backends={k[5] for k in groups}
    expected=set()
    for dtype in ("f32","f64"):
        for be in backends:
            for n,d,g,t in [(128,64,1,1),(128,64,1,4),(128,64,4,8),(512,64,1,4),
                    (512,64,1,8),(512,64,2,8),(1024,64,1,4),(128,128,1,4),(512,128,1,4)]:
                expected.update((dtype,str(t),str(n),str(d),str(g),be,"tgaCompensated",arm)
                    for arm in ("groups","rows","pairs","auto"))
            for n,d,t in [(128,64,1),(128,128,4),(512,64,4)]:
                expected.update((dtype,str(t),str(n),str(d),"1",be,"tgaNative",arm)
                    for arm in ("groups","rows","pairs","auto"))
    assert backends and backends<=set(supported) and set(groups)==expected
    result=[]
    stable=("schedule","layout","isa","staging_bytes","waves","kv_pairs","kv_singles",
            "schedule_phase","schedule_completed","schedule_chosen","chosen_layout","arms",
            *(f"{a}_pair{i}_ns" for a in ("groups","split","pair") for i in range(3)))
    for key,reps in sorted(groups.items()):
        assert set(reps)==set(range(5))
        r=reps[0];samples=[float(reps[i]["ms"]) for i in range(5)]
        assert all(all(x[k]==r[k] for k in stable) for x in reps.values())
        result.append(dict(zip(keys,key))|{"schedule":r["schedule"],"layout":r["layout"],"isa":r["isa"],
            "samples_ms":samples,"median_ms":statistics.median(samples),
            "query_median_ms":statistics.median(int(x["query_ns"])/1e6 for x in reps.values()),
            "kv_median_ms":statistics.median(int(x["kv_ns"])/1e6 for x in reps.values()),
            "staging_bytes":int(r["staging_bytes"]),"waves":int(r["waves"]),
            "kv_pairs":int(r["kv_pairs"]),"kv_singles":int(r["kv_singles"]),
            "calibration":{k:r[k] for k in stable[7:]}})
    paired=defaultdict(dict)
    for r in result:paired[tuple(r[k] for k in keys[:-1])][r["arm"]]=r
    comparisons=[]
    for key,m in sorted(paired.items()):
        a,b,c,z=(m[k] for k in ("groups","rows","pairs","auto"))
        fastest=min((a,b,c),key=lambda x:x["median_ms"])
        comparisons.append(dict(zip(keys[:-1],key))|{
            "groups_ms":a["median_ms"],"rows_ms":b["median_ms"],"pairs_ms":c["median_ms"],
            "rows_over_pairs":b["median_ms"]/c["median_ms"],
            "rows_over_pairs_per_round":[x/y for x,y in zip(b["samples_ms"],c["samples_ms"])],
            "kv_rows_over_pairs":b["kv_median_ms"]/c["kv_median_ms"],
            "producer_rows_over_pairs":b["query_median_ms"]/c["query_median_ms"],
            "auto_ms":z["median_ms"],"auto_schedule":z["schedule"],"auto_layout":z["layout"],
            "best_explicit":fastest["arm"],"auto_over_best":z["median_ms"]/fastest["median_ms"]})
    print("Lot 59:",len(result),"arm groups,",len(groups)*5,"validated samples")
    return {"schema":1,"scope":"same fixed ISA, warmed cached VJP; paired rows vs packed pair layout+kernel (combined effect); phase wall times include barriers; exact gradient parity in executable; no speed gate",
            "groups":result,"comparisons":comparisons}

def summarize_lot60(path, quick=False):
    keys=("dtype","threads","context","head_width","kv_heads")
    data=defaultdict(lambda:defaultdict(dict))
    for row in csv.DictReader(Path(path).open(newline="")):
        geom=tuple(row[k] for k in keys)
        arm=(row["backend"],row["arm"],row["phase"])
        rep=int(row["rep"]); ms=float(row["ms"])
        assert math.isfinite(ms) and ms>0 and rep not in data[geom][arm]
        assert 0<=int(row["staging_bytes"])<=4*1024*1024
        for kind in ("score","dp"):
            assert 0<=int(row[kind+"_tail"])<=int(row[kind+"_scalar"])
        assert int(row["failures"])==0
        assert (int(row["sample_ns"])>0)==(row["joint_phase"] in ("jtpSample","jtpProbeSample"))
        data[geom][arm][rep]=row
    expected=[(31,64,4,1),(65,128,1,4),(127,64,2,4),(128,64,1,4),
              (128,64,4,8),(257,128,1,4),(512,64,1,8),(512,64,2,8),(1024,64,1,4)]
    if quick:expected=[v for v in expected if v[0] in (31,128)]
    assert set(data)=={(dt,str(t),str(n),str(w),str(g)) for dt in ("f32","f64") for n,w,g,t in expected}
    summaries=[];torch_groups=[]
    def stats(rows):
        ms=[float(r["ms"]) for r in rows]
        return dict(samples=len(ms),median_ms=statistics.median(ms),min_ms=min(ms),max_ms=max(ms),
                    schedules=sorted({r["schedule"]+"/"+r["layout"]+"/"+r["isa"] for r in rows}),
                    tail_keys_min=min(int(r["score_tail"]) for r in rows),
                    tail_keys_max=max(int(r["score_tail"]) for r in rows))
    for geom,arms in sorted(data.items()):
        g=dict(zip(keys,geom))
        fixed={};tail_compare={}
        for (backend,arm,phase),reps in arms.items():
            n={"cold":36,"stream":25,"warm":2,"fixed":9}[phase]
            assert set(reps)==set(range(n))
            if phase=="fixed":
                fixed[backend+"/"+arm]=stats(list(reps.values()))
                if arm=="scalar-tail":assert all(int(r["score_tail"])==0 for r in reps.values())
        for backend in {b for b,a,p in arms if p=="fixed"}:
            assert backend+"/groups" in fixed and backend+"/scalar-tail" in fixed
            if int(g["threads"])>1:assert backend+"/rows" in fixed and backend+"/pairs" in fixed
            old=arms[backend,"scalar-tail","fixed"];new=arms[backend,"groups","fixed"]
            tail_compare[backend]=statistics.median(float(old[i]["ms"])/float(new[i]["ms"]) for i in range(9))
        legacy=[arms["backendAuto","legacy","stream"][i] for i in range(25)]
        legacy_native=[arms["backendAuto","legacy-native","stream"][i] for i in range(25)]
        adaptive=[arms["backendAuto","adaptive","stream"][i] for i in range(25)]
        cold=[arms["backendAuto","adaptive","cold"][i] for i in range(36)]
        trace=cold+adaptive
        joint_arms=max(int(r["arms"]) for r in trace)
        settled=[r for r in adaptive if r["joint_phase"] in ("jtpSettled","jtpBypass")]
        probes=[r for r in trace if r["joint_phase"] in ("jtpProbeWarmup","jtpProbeSample")]
        if joint_arms:
            assert joint_arms in (3,6)
            assert all(int(r["arms"])==joint_arms for r in trace)
            initial=[r for r in trace if r["joint_phase"] in ("jtpWarmup","jtpSample")]
            assert len(initial)==6*joint_arms
            for arm in range(joint_arms):
                assert sum(int(r["executed"])==arm for r in initial)==6
            assert len(probes)>=8 and max(int(r["rechecks"]) for r in trace)>=1
            assert settled
        else: assert not probes
        actual=stats(adaptive)
        stable=stats(settled) if settled else actual
        previous=stats(legacy)
        previous_native=stats(legacy_native)
        best=min((v["median_ms"] for k,v in fixed.items() if not k.endswith("scalar-tail")),default=None)
        # Entire stream includes the periodic exploration cost; also
        # report the settled subset without silently discarding probes.
        summaries.append(g|dict(joint_arms=joint_arms,cold=stats(cold),legacy=previous,legacy_native=previous_native,adaptive=actual,
            settled=stable,probe_samples=len(probes),probe=stats(probes) if probes else None,
            rechecks=max(int(r["rechecks"]) for r in trace),fixed=fixed,tail_speedup=tail_compare,
            old_over_new=previous["median_ms"]/actual["median_ms"],
            old_native_over_new=previous_native["median_ms"]/actual["median_ms"],
            paired_old_native_over_new=statistics.median(float(x["ms"])/float(y["ms"]) for x,y in zip(legacy_native,adaptive)),
            auto_over_best_fixed=actual["median_ms"]/best if best else None))
        last=settled[-1] if settled else adaptive[-1]
        torch_groups.append(g|dict(backend="backendAuto",requested="tbsAuto",median_ms=stable["median_ms"],
                                  schedule=last["schedule"],isa=last["isa"]))
    torch={"status":"not requested (quick validation)"} if quick else optional_torch58(torch_groups,repetitions=9,max_context=1024)
    print("Lot 60:",len(summaries),"geometries;",sum(len(v) for a in data.values() for v in a.values()),"validated samples")
    return {"schema":1,"scope":"CPU cached backward, ordered bitwise parity in executable. Nine fixed and 25 auto stream samples; 36 cold calls per auto policy (legacy scalar tails, legacy native tails, joint native tails); diagnostic recheck interval 9 (production 64); stream includes probes. Fixed scalar-tail versus native-tail group control. No speed gate. Torch uses settled auto subset, separately timed.",
            "geometries":summaries,"torch":torch}

def summarize_lot61(path, quick=False):
    keys=("dtype","threads","context","keys","head_width","kv_heads","window","causal")
    data=defaultdict(lambda:defaultdict(dict))
    grid=[(31,31,64,4,1,0,1),(65,65,128,1,4,0,1),(128,128,64,1,4,0,1),
          (128,128,64,4,8,0,1),(257,257,128,1,4,0,1),(512,512,64,1,8,0,1),
          (512,512,64,2,8,0,1),(1024,1024,64,1,4,0,1),(129,513,64,1,4,17,1),
          (65,513,64,2,8,1,1),(65,129,64,2,4,0,0),(17,19,64,2,4,1,1)]
    if quick:grid=[v for v in grid if v[0] in (31,128,17) or (v[0]==65 and v[1]==513)]
    for row in csv.DictReader(Path(path).open(newline="")):
        geom=tuple(row[k] for k in keys)
        arm=(row["backend"],row["arm"],row["phase"])
        rep=int(row["rep"]);ms=float(row["ms"])
        assert math.isfinite(ms) and ms>0 and rep not in data[geom][arm]
        assert 0<=int(row["staging_bytes"])<=4*1024*1024
        assert int(row["failures"])==0
        assert (int(row["sample_ns"])>0)==(row["joint_phase"] in ("jtpSample","jtpProbeSample"))
        data[geom][arm][rep]=row
    expected={(dt,str(t),str(n),str(m),str(w),str(g),str(win),str(c))
              for dt in ("f32","f64") for n,m,w,g,t,win,c in grid}
    assert set(data)==expected
    result=[];torch_groups=[]
    def median(rows,key="ms"):
        return statistics.median(float(r[key]) for r in rows)
    def paired(old,new,key="ms"):
        assert len(old)==len(new)
        return statistics.median(float(a[key])/float(b[key]) for a,b in zip(old,new) if float(b[key])>0)
    def stats(rows):
        return dict(samples=len(rows),median_ms=median(rows),min_ms=min(float(r["ms"]) for r in rows),
                    max_ms=max(float(r["ms"]) for r in rows),
                    schedules=sorted({r["schedule"]+"/"+r["layout"]+"/"+r["isa"] for r in rows}),
                    median_query_ns=median(rows,"query_ns"),median_kv_ns=median(rows,"kv_ns"),
                    probability_writes=sorted({int(r["pwrites"]) for r in rows}),
                    producer_tiles=sorted({int(r["tiles"]) for r in rows}),
                    native_delta_rows=sorted({int(r["delta_native"]) for r in rows}))
    for geom,arms in sorted(data.items()):
        g=dict(zip(keys,geom))
        n,m,w,win,c,t=map(int,(g["context"],g["keys"],g["head_width"],g["window"],g["causal"],g["threads"]))
        auto=n==m and n in (128,512) and w==64 and c==1 and win==0
        spans=[(max(0,m-n+i+1-win) if c and win else 0,m-n+i+1 if c else m) for i in range(n)]
        visible=4*sum(hi-lo for lo,hi in spans)
        packed=4*sum(min(m,((hi+1)//2)*2)-(lo//2)*2 for lo,hi in spans)
        live=4*sum((hi-1)//64-lo//64+1 for lo,hi in spans)
        backends={b for b,a,p in arms if p=="fixed"}
        assert backends and "backendAuto" not in backends
        names=["groups-scalar","groups-native"]+([] if t==1 else ["rows-dense","rows-sparse","pairs-dense","pairs-sparse"])
        expected_arms={(b,a,p) for b in backends for a in names for p in ("warm","fixed")}
        if auto:expected_arms|={("backendAuto",a,p) for a in ("old","cyclic","ranked") for p in ("cold","stream")}
        assert set(arms)==expected_arms
        for (b,a,p),reps in arms.items():
            assert set(reps)==set(range({"warm":2,"fixed":9,"cold":36,"stream":34}[p]))
            for r in reps.values():
                dense=a in ("old","rows-dense","pairs-dense")
                scalar=a in ("old","groups-scalar")
                assert int(r["delta_native"])==(0 if scalar else 4*n)
                if r["schedule"]=="tbsSplit":
                    want=4*n*m+(visible if r["layout"]=="tblRows" else 0) if dense else (visible if r["layout"]=="tblRows" else packed)
                    tile_count=4*n*((m+63)//64) if dense else live
                    assert int(r["pwrites"])==want and int(r["tiles"])==tile_count and int(r["empty_tiles"])==tile_count-live
                else:
                    assert int(r["pwrites"])==int(r["tiles"])==int(r["empty_tiles"])==0
        fixed={};comparisons=[]
        for b in sorted(backends):
            rows={a:[arms[b,a,"fixed"][i] for i in range(9)] for a in names}
            fixed.update({b+"/"+a:stats(v) for a,v in rows.items()})
            for old,new in [("groups-scalar","groups-native")]+([] if t==1 else [("rows-dense","rows-sparse"),("pairs-dense","pairs-sparse")]):
                x,y=rows[old],rows[new]
                item=dict(backend=b,old=old,new=new,speedup=paired(x,y),old_ms=median(x),new_ms=median(y))
                if old!="groups-scalar":
                    item.update(producer_speedup=paired(x,y,"query_ns"),kv_speedup=paired(x,y,"kv_ns"),
                                probability_writes_ratio=int(y[0]["pwrites"])/int(x[0]["pwrites"]),
                                producer_tiles_ratio=int(y[0]["tiles"])/int(x[0]["tiles"]))
                comparisons.append(item)
        modes={}
        if auto:
            streams={}
            for a in ("old","cyclic","ranked"):
                cold=[arms["backendAuto",a,"cold"][i] for i in range(36)]
                stream=[arms["backendAuto",a,"stream"][i] for i in range(34)]
                trace=cold+stream
                count=int(trace[0]["arms"])
                assert count in (3,6)
                initial=[r for r in trace if r["joint_phase"] in ("jtpWarmup","jtpSample")]
                assert len(initial)==6*count
                assert all(sum(int(r["executed"])==i for r in initial)==6 for i in range(count))
                probes=[r for r in trace if r["joint_phase"] in ("jtpProbeWarmup","jtpProbeSample")]
                rechecks=max(int(r["rechecks"]) for r in trace)
                assert rechecks>=2 and len(probes)>=16
                stable=[r for r in stream if r["joint_phase"]=="jtpSettled"]
                assert stable
                if a=="ranked":
                    samples={i:[int(r["sample_ns"]) for r in initial if int(r["executed"])==i and r["joint_phase"]=="jtpSample"] for i in range(count)}
                    incumbent=int(initial[-1]["chosen"])
                    want=min((statistics.median(x/y for x,y in zip(samples[i],samples[0])),i)
                             for i in range(count) if i!=incumbent)[1]
                    assert int(probes[0]["challenger"])==want
                    # At least the first two challengers cannot be repeats
                    # unless the incumbent changes and the cycle exhausts.
                    first_two=[r for r in probes if r["joint_phase"]=="jtpProbeWarmup" and int(r["probe_completed"])==1][:2]
                    assert len(first_two)==2 and first_two[0]["challenger"]!=first_two[1]["challenger"]
                modes[a]=dict(cold=stats(cold),stream=stats(stream),settled=stats(stable),probe=stats(probes),
                              rechecks=rechecks,first_challenger=int(probes[0]["challenger"]))
                streams[a]=stream
                if a=="ranked":
                    last=stable[-1]
                    torch_groups.append(g|dict(backend="backendAuto",requested="tbsAuto",median_ms=median(stable),
                                              schedule=last["schedule"],isa=last["isa"]))
            modes["ranked_over_old_speedup"]=paired(streams["old"],streams["ranked"])
            modes["ranked_over_cyclic_speedup"]=paired(streams["cyclic"],streams["ranked"])
        result.append(g|dict(visible=visible,packed=packed,fixed=fixed,comparisons=comparisons,auto=modes))
    torch={"status":"not requested (quick validation)"} if quick else optional_torch58(torch_groups,repetitions=9,max_context=1024)
    print("Lot 61:",len(result),"geometries;",sum(len(v) for a in data.values() for v in a.values()),"validated samples")
    return {"schema":1,"scope":"Same host paired fixed ISA and layout: scalar/native delta, dense/sparse staging. Probability writes are logical element stores including dense row initialization, not hardware traffic. Producer/consumer timings include barriers. Auto cyclic/ranked share new kernels; diagnostic recheck period 9 (production 64), two rechecks minimum. Torch compares separately timed settled square causal auto subset. No speed gate.",
            "geometries":result,"torch":torch}

def summarize_stage_trace(path):
    from decimal import Decimal as D, localcontext
    from typed_transformer_oracle import scalar_reference
    fixture=Path(__file__).resolve().parents[1]/"tests/fixtures/typed_transformer.json"
    cases={c["name"]:c for c in json.loads(fixture.read_text())}
    refs={}
    for name,c in cases.items():
        trace={};ref=scalar_reference(c,trace=trace)
        assert ref==c["oracle"],"tracing altered the independent reference"
        refs[name]=trace
    stages=[];ce=[]
    def metric(errors):
        return dict(mae=str(sum(map(abs,errors),D(0))/len(errors)),max_abs=str(max(map(abs,errors))),
                    worst_index=max(range(len(errors)),key=lambda i:abs(errors[i])))
    with localcontext() as ctx:
        ctx.prec=85
        for obs in json.loads(Path(path).read_text()):
            if obs["dtype"]!="f64":continue
            name=obs["name"];c=cases[name];ref=refs[name]
            logits=list(map(D.from_float,obs["output"]));width=len(logits)//len(c["labels"])
            frozen=[]
            for i,label in enumerate(c["labels"]):
                row=logits[i*width:(i+1)*width];peak=max(row);ex=[(x-peak).exp() for x in row];den=sum(ex)
                frozen.extend(x/den-D(j==label) for j,x in enumerate(ex))
            for policy,observed in obs["biasAdjoints"].items():
                used=defaultdict(int)
                for stage in observed:
                    key=stage["key"];use=used[key];used[key]+=1
                    actual=list(map(D.from_float,stage["upstream"]))
                    exact=list(map(D,ref["affines"][key][use]))
                    assert len(actual)==len(exact)==math.prod(stage["shape"])
                    err=[a-b for a,b in zip(actual,exact)]
                    stages.append(dict(case=name,policy=policy,key=key,use=use,shape=stage["shape"],**metric(err)))
                    if key==c["head"]["bias"]:
                        assert len(frozen)==len(actual)
                        local=[a-b for a,b in zip(actual,frozen)]
                        inherited=[a-b for a,b in zip(frozen,exact)]
                        ce.append(dict(case=name,policy=policy,local=metric(local),forward_inherited=metric(inherited),
                                       total=metric(err),rows=[dict(index=i,local=str(l),forward_inherited=str(h),total=str(e))
                                        for i,(l,h,e) in enumerate(zip(local,inherited,err))]))
    assert len(ce)==len(cases)*6 and stages
    return {"schema":1,"scope":"Decimal85 unrounded affine output adjoints; CE decomposition uses exact binary64 observed logits and independent Decimal softmax. Other stage errors combine inherited and local contributions, not a local operator attribution.",
            "stages":stages,"cross_entropy":ce}

if __name__=="__main__":
    report=(summarize_lot61 if sys.argv[3:]==["--lot61"] else
            (lambda path:summarize_lot61(path,quick=True)) if sys.argv[3:]==["--lot61-quick"] else
            summarize_lot60 if sys.argv[3:]==["--lot60"] else
            (lambda path:summarize_lot60(path,quick=True)) if sys.argv[3:]==["--lot60-quick"] else
            summarize_stage_trace if sys.argv[3:]==["--stage-trace"] else
            summarize_lot59 if sys.argv[3:]==["--lot59"] else
            summarize_lot58 if sys.argv[3:]==["--lot58"] else
            summarize_bias_trace if sys.argv[3:]==["--bias-trace"] else
            summarize_lm57 if sys.argv[3:]==["--lm57"] else
            (lambda path:summarize_lot56(path,tuned=True)) if sys.argv[3:]==["--lot57"] else
            summarize_backward if sys.argv[3:]==["--backward"] else
            summarize_lot56 if sys.argv[3:]==["--lot56"] else summarize)
    Path(sys.argv[2]).write_text(json.dumps(report(sys.argv[1]),indent=2)+"\n")
