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
        q,k,v=[x.requires_grad_() for x in (pattern((1,h,n,d),3),pattern((1,g,m,d),1),pattern((1,g,m,d),2))]
        dy=pattern((1,h,n,d),4)
        geom=dict(dtype=dtype,threads=threads,context=n,head_width=d,kv_heads=g)
        # Native SDPA math/GQA retains its own saved intermediates. No
        # manual head replication or prepare work in the timed region.
        try:
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                kwargs={"enable_gqa":True} if g!=h else {}
                y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=fast_causal,dropout_p=0.0,**kwargs)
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
        m=int(r.get("keys",n)); win=int(r.get("window",0)); causal=bool(int(r.get("causal",1)))
        if max(n,m)>max_context or t not in (1,4,8):continue
        dt=torch.float64 if r["dtype"]=="f64" else torch.float32
        torch.set_num_threads(t)
        def pattern(shape,seed):
            return (((torch.arange(math.prod(shape),dtype=torch.int64)*17+seed*13)%97)-48).to(dt).reshape(shape)/512
        q,k,v=[x.requires_grad_() for x in (pattern((1,4,n,d),3),pattern((1,g,m,d),1),pattern((1,g,m,d),2))]
        gy=pattern((1,4,n,d),4)
        geom={k:r[k] for k in ("dtype","threads","context","head_width","kv_heads")}
        if "keys" in r:geom.update(keys=m,window=win,causal=int(causal))
        mask=None; fast_causal=causal and m==n and win==0
        if causal and not fast_causal:
            qi=torch.arange(n)[:,None]+m-n; ki=torch.arange(m)[None,:]
            mask=ki<=qi
            if win:mask=mask & (ki>qi-win)
        # Create each saved forward separately; alternate warmed backward
        # calls. Default means framework policy, not a claimed flash kernel.
        runs={}
        from contextlib import nullcontext
        def scope(mode):
            return nullcontext() if mode=="default" else torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
        for mode in ("default","math"):
            try:
                with scope(mode):
                    y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=fast_causal,dropout_p=0.0,**({"enable_gqa":True} if g!=4 else {}))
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

def summarize_lot62(path, dtype, quick=False, lot63=False):
    keys=("dtype","threads","context","keys","head_width","kv_heads","window","causal")
    grid=[(31,31,64,4,1,0,1),(65,65,128,1,4,0,1),(128,128,64,1,4,0,1),
          (128,128,64,4,8,0,1),(257,257,128,1,4,0,1),(512,512,64,1,8,0,1),
          (1024,1024,64,1,4,0,1),(129,513,64,1,4,17,1),(65,513,64,2,8,1,1),
          (513,2049,64,1,8,17,1),(257,1025,128,2,4,65,1),
          (65,129,64,2,4,0,0),(257,513,64,2,8,0,0),(17,19,64,2,4,1,1)]
    if lot63:
        grid=[(31,31,64,4,1,0,1),(512,512,64,1,8,0,1),(1024,1024,64,1,4,0,1),
              (65,129,64,2,4,0,0),(257,513,64,2,8,0,0),
              (129,513,64,1,4,17,1),(65,513,64,2,8,1,1),(513,2049,64,1,8,17,1),
              (257,1025,128,2,4,65,1),(127,513,64,1,4,4,1),(128,513,64,1,4,4,1),
              (65,129,64,1,4,31,1),(65,129,64,1,4,32,1)]
        if quick:grid=[v for v in grid if v[0] in (31,127,128) or v[:2]==(65,129)]
    elif quick:grid=[v for v in grid if v[0] in (31,129,17) or (v[0]==65 and v[1] in (129,513))]
    data=defaultdict(lambda:defaultdict(dict))
    for r in csv.DictReader(Path(path).open(newline="")):
        geom=tuple(r[k] for k in keys);arm=(r["backend"],r["arm"],r["phase"]);rep=int(r["rep"])
        assert rep not in data[geom][arm] and math.isfinite(float(r["ms"])) and float(r["ms"])>0
        data[geom][arm][rep]=r
    assert set(data)=={(dtype,str(t),str(n),str(m),str(w),str(g),str(win),str(c)) for n,m,w,g,t,win,c in grid}
    size=8 if dtype=="f64" else 4
    def med(rows,key="ms"):return statistics.median(float(r[key]) for r in rows)
    def ratio(a,b,key="ms"):
        assert len(a)==len(b) and all(float(r[key])>0 for r in b)
        return statistics.median(float(x[key])/float(y[key]) for x,y in zip(a,b))
    def stats(rows):
        return dict(samples=len(rows),median_ms=med(rows),min_ms=min(float(r["ms"]) for r in rows),
                    max_ms=max(float(r["ms"]) for r in rows),staging_bytes=sorted({int(r["staging_bytes"]) for r in rows}),
                    waves=sorted({int(r["waves"]) for r in rows}),skipped_keys=sorted({int(r["skipped_keys"]) for r in rows}),
                    median_query_ns=med(rows,"query_ns"),median_kv_ns=med(rows,"kv_ns"),
                    schedules=sorted({r["schedule"]+"/"+r["layout"]+"/"+r["isa"] for r in rows}))
    result=[]; torch_groups=[]; native_set=None
    for geom,arms in sorted(data.items()):
        g=dict(zip(keys,geom))
        n,m,w,h,t,win,c=map(int,(g["context"],g["keys"],g["head_width"],g["kv_heads"],g["threads"],g["window"],g["causal"]))
        work=4*n*(win or m)*2*w
        narrow=win>0 and min(n,win+1)<=n//2
        long=t>1 and 4*n>=t*4 and h<=t//2 and (work>=1000000 and
            (not lot63 or not win or win>=32 and win>=m//4) or narrow and work>=262144)
        fixed_reps=12 if lot63 else 9
        stream_reps=(54 if lot63 else 34) if long else fixed_reps
        auto_names=(["legacy","auto","aa"]+([] if c else ["legacy-rect"])) if lot63 else ["old","auto"]
        spans=[(max(0,m-n+i+1-win) if c and win else 0,m-n+i+1 if c else m) for i in range(n)]
        visible=4*sum(hi-lo for lo,hi in spans)
        packed=4*sum(min(m,((hi+1)//2)*2)-(lo//2)*2 for lo,hi in spans)
        live=4*sum((hi-1)//64-lo//64+1 for lo,hi in spans)
        backends={b for b,a,p in arms if p=="fixed"}
        assert backends and backends<={"backendAvx2","backendAvx512","backendNeon"}
        if native_set is None:native_set=backends
        assert backends==native_set
        names=["groups"]+(["groups-repeat"] if lot63 else [])
        if t>1:
            names+=["rows-rect","pairs-rect"]
            if win or not c:names+=["rows-new","pairs-new"]
            if not c:names+=["rows-dense","pairs-dense"]
        expected={(b,a,p) for b in backends for a in names for p in ("warm","fixed")}
        expected|={("backendAuto",a,p) for a in auto_names for p in ("cold","stream")}
        assert set(arms)==expected
        for (b,a,p),reps in arms.items():
            assert set(reps)==set(range({"warm":2,"fixed":fixed_reps,"cold":36 if long else 12,"stream":stream_reps}[p]))
            for r in reps.values():
                stage,waves,pwrites,tiles,empty,dn,compact,full,pairs,singles,skip,fail=map(int,
                    (r[k] for k in ("staging_bytes","waves","pwrites","tiles","empty_tiles","delta_native","compact","full_span","kv_pairs","kv_singles","skipped_keys","failures")))
                assert fail==0 and dn==4*n and 0<=stage<=4*1024*1024
                split=r["schedule"]=="tbsSplit"; pair=r["layout"]=="tblPairs"; dense=a.endswith("-dense")
                if b!="backendAuto":
                    assert split==(a not in ("groups","groups-repeat")) and pair==a.startswith("pairs-")
                if not split:
                    assert stage==waves==pwrites==tiles==empty==compact==full==pairs==singles==skip==0
                    continue
                want_compact=bool(win and (a.endswith("-new") or (a in auto_names and a!="old") and narrow))
                want_full=not c and (a.endswith("-new") or a==("legacy" if lot63 else "auto"))
                assert compact==want_compact and full==int(want_full)
                assert pwrites==(4*n*m+(0 if pair else visible) if dense else packed if pair else visible)
                assert tiles==(4*n*((m+63)//64) if dense else live) and empty==tiles-live
                tile=min(64,m); lo=max(0,m-n+1-win) if compact else 0
                extent=m-(lo//tile)*tile
                panel=4*min(n,win+1) if compact else 4*n
                slots=min((extent+tile-1)//tile,(4*1024*1024//(2*size)//panel)//tile)*tile
                assert slots>0
                assert stage==2*size*panel*(min(slots,extent) if compact else slots)
                assert waves==(extent+slots-1)//slots
                covered=h*(m-((lo//2)*2 if pair else lo))
                assert 2*pairs+singles==covered and skip==h*m-covered
                assert int(r["query_ns"])>0 and int(r["kv_ns"])>0
        fixed={}; comparisons=[];aa_fixed={}
        def noise(x,y):
            assert len(x)==len(y)>0
            r=[abs(math.log(float(a["ms"])/float(b["ms"]))) for a,b in zip(x,y)]
            r.sort()
            return dict(samples=len(r),paired_ratio=ratio(x,y),median_abs_log=statistics.median(r),
                        p90_abs_log=r[math.ceil(0.9*len(r))-1],max_abs_log=r[-1])
        for b in sorted(backends):
            rows={a:[arms[b,a,"fixed"][i] for i in range(fixed_reps)] for a in names}
            if lot63:
                aa_fixed[b]=noise(rows["groups"],rows["groups-repeat"])
            fixed.update({b+"/"+a:stats(v) for a,v in rows.items()})
            for layout in ("rows","pairs"):
                old,new=layout+"-rect",layout+"-new"
                if new in rows:
                    x,y=rows[old],rows[new]
                    comparisons.append(dict(backend=b,old=old,new=new,speedup=ratio(x,y),
                        producer_speedup=ratio(x,y,"query_ns"),kv_speedup=ratio(x,y,"kv_ns"),
                        old_bytes=int(x[0]["staging_bytes"]),new_bytes=int(y[0]["staging_bytes"]),
                        skipped_keys=int(y[0]["skipped_keys"])))
        modes={}; streams={}
        for a in auto_names:
            cold=[arms["backendAuto",a,"cold"][i] for i in range(36 if long else 12)]
            stream=[arms["backendAuto",a,"stream"][i] for i in range(stream_reps)]
            trace=cold+stream; count=int(trace[0]["arms"])
            assert count in (0,3,6)
            assert all(int(r["arms"])==count for r in trace)
            if count:
                initial=[r for r in trace if r["joint_phase"] in ("jtpWarmup","jtpSample")]
                assert len(initial)==6*count and all(sum(int(r["executed"])==i for r in initial)==6 for i in range(count))
                assert max(int(r["rechecks"]) for r in trace)>=(3 if lot63 else 2)
            if lot63:
                assert bool(count)==long,(geom,a,count,long)
                if count:
                    assert [int(r["completed"]) for r in initial]==list(range(1,6*count+1))
                    if a in ("auto","aa"):
                        # The observed execution sequence must reflect the
                        # paired forward/reverse ordering, not just counts.
                        for j,r in enumerate(initial):
                            rnd,i=divmod(j,count); rr=rnd-1
                            want=i if rnd==0 else ((i if rr%2==0 else count-1-i)+rr//2)%count
                            assert int(r["executed"])==want,(geom,a,j)
            stable=[r for r in stream if r["joint_phase"] in ("jtpSettled","jtpBypass")]
            assert stable
            modes[a]=dict(cold=stats(cold),stream=stats(stream),settled=stats(stable),arms=count,
                          rechecks=max(int(r["rechecks"]) for r in trace))
            if lot63:
                phases=("jtpWarmup","jtpSample","jtpProbeWarmup","jtpProbeSample","jtpSettled","jtpBypass")
                modes[a]["phases"]={phase:stats(rows) for phase in phases if
                    (rows:=[r for r in trace if r["joint_phase"]==phase])}
                modes[a]["settled_chosen_arms"]={str(i):sum(int(r["chosen"])==i for r in stable) for i in range(count)}
            streams[a]=stream
            if a=="auto":
                last=stable[-1]
                torch_groups.append(g|dict(backend="backendAuto",requested="tbsAuto",median_ms=med(stable),
                                          schedule=last["schedule"],isa=last["isa"]))
        if lot63:
            def stable_pair(a,b):
                return [(x,y) for x,y in zip(streams[a],streams[b])
                        if x["joint_phase"] in ("jtpSettled","jtpBypass") and y["joint_phase"] in ("jtpSettled","jtpBypass")]
            same=lambda x,y:all(x[k]==y[k] for k in ("isa","layout","schedule","compact","full_span"))
            ab=stable_pair("legacy","auto");aa=stable_pair("auto","aa")
            same_aa=[(a,b) for a,b in aa if same(a,b)]
            modes["paired"]={"legacy_over_auto":ratio(streams["legacy"],streams["auto"]),
                "legacy_over_auto_cold":ratio([arms["backendAuto","legacy","cold"][i] for i in range(36 if long else 12)],
                                              [arms["backendAuto","auto","cold"][i] for i in range(36 if long else 12)]),
                "legacy_over_auto_settled":ratio(*map(list,zip(*ab))) if ab else None,
                "settled_matched_count":len(ab),
                "aa_auto_stream":noise(streams["auto"],streams["aa"]),
                "aa_auto_settled_same_path":noise(*map(list,zip(*same_aa))) if same_aa else None,
                "aa_auto_settled_paths_matched":len(same_aa),"aa_auto_settled_total":len(aa)}
            # Empirical break-even conditional on the paired settled samples;
            # never claim a saving if the estimated steady difference is <=0.
            cold_extra=sum(float(arms["backendAuto","auto","cold"][i]["ms"])-float(arms["backendAuto","legacy","cold"][i]["ms"])
                           for i in range(36 if long else 12))
            savings=statistics.median(float(a["ms"])-float(b["ms"]) for a,b in ab) if ab else None
            modes["paired"].update(cold_extra_ms=cold_extra,settled_savings_ms=savings,
                break_even_settled_calls=math.ceil(max(cold_extra,0)/savings) if savings is not None and savings>0 else None)
            if not c:
                modes["paired"]["legacy_full_span_over_legacy_rect"]=ratio(streams["legacy"],streams["legacy-rect"])
                modes["paired"]["legacy_rect_over_auto"]=ratio(streams["legacy-rect"],streams["auto"])
            result.append(g|dict(visible=visible,packed=packed,fixed=fixed,comparisons=comparisons,auto=modes,aa_fixed=aa_fixed))
        else:
            modes["auto_over_old_speedup"]=ratio(streams["old"],streams["auto"])
            result.append(g|dict(visible=visible,packed=packed,fixed=fixed,comparisons=comparisons,auto=modes))
    torch={"status":"not requested (quick validation)"} if quick else optional_torch58(torch_groups,repetitions=9,max_context=2049)
    print("Lot 63:" if lot63 else "Lot 62:",dtype,len(result),"geometries;",sum(len(v) for a in data.values() for v in a.values()),"validated samples")
    return {"schema":2 if lot63 else 1,"scope":("Lot 63 adds exact lot-62 ranked calibration controls, independent auto replica and same fixed groups A/A; production recheck interval is 64, diagnostic is 9; A/A log dispersion is descriptive noise, not a significance threshold. Break-even is conditional on observed paired timings. " if lot63 else "")+"Paired cached VJP on fixed native ISA; compact/rectangular or full-span/rectangular controls. Timings include barriers. Staging bytes are actual payload, not total working set. Auto traces include calibration and rechecks; settled Torch comparison timed separately. No speed gate.",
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

def summarize_operator_trace(path, extended=False):
    """Decimal85 on frozen binary64 inputs; no claim of global derivatives."""
    from decimal import Decimal as D, localcontext
    fixture=Path("tests/fixtures/typed_transformer.json")
    cases={c["name"]:c for c in json.loads(fixture.read_text())}
    policies={"tgpRounded","tgpAccurate","tgpAffineOnly","tgpNormOnly","tgpNormResidual","tgpAccurateResidual"}
    source=json.loads(Path(path).read_text()); seen=set(); results=[]
    def tensor(t):
        shape=t["shape"]; vals=t["values"]
        assert shape and all(isinstance(n,int) and n>0 for n in shape) and math.prod(shape)==len(vals)
        assert all(math.isfinite(x) for x in vals)
        return shape,[D.from_float(float(x)) for x in vals]
    def metrics(observed,reference):
        assert len(observed)==len(reference)>0
        errors=[abs(a-b) for a,b in zip(observed,reference)]
        return dict(count=len(errors),mae=str(sum(errors)/len(errors)),max_abs=str(max(errors)),
                    correctly_rounded=sum(float(a)==float(b) for a,b in zip(observed,reference)))
    def affine_dot(ins):
        (xs,x),(ws,w)=ins[:2]
        n,d=xs; wd,o=ws; assert d==wd
        return [sum((x[i*d+k]*w[k*o+j] for k in range(d)),D(0)) for i in range(n) for j in range(o)], [n,o]
    def sincos(x):
        # Trace fixtures have short positions. Taylor in Decimal85 without
        # float conversion; refuse a large angle rather than lose accuracy.
        assert abs(x)<=32
        sin,cos=x,D(1); ts,tc=x,D(1); xx=-x*x
        for k in range(1,500):
            ts*=xx/D((2*k)*(2*k+1));tc*=xx/D((2*k-1)*(2*k))
            sin+=ts;cos+=tc
            if max(abs(ts),abs(tc))<D("1e-82"):return sin,cos
        raise AssertionError("Decimal trig failed to converge")
    def rope(ins,conf,case,kind):
        shape,values=ins[0]; base_shape,base=ins[1]
        assert base_shape==[1] and base[0]==D.from_float(float(conf["ropeBase"]))
        if not base[0]:
            assert len(ins)==2
            return values,values
        assert len(ins)==4
        (coeff_shape,coeff),(start_shape,start)=ins[2:]
        b,t=case["b"],case["t"]; ct,pairs,two=coeff_shape
        n,width=shape; assert ct==t and two==2 and n==b*t and width%(2*pairs)==0 and start_shape==[1]
        dh=2*pairs; heads=width//dh
        frozen=[]; fresh=[]; ref_coeff=[]
        for j in range(t):
            for p in range(pairs):
                angle=(start[0]+j)*(-D(2*p)/dh*base[0].ln()).exp()
                si,co=sincos(angle)
                ref_coeff.extend([co,-si if kind=="ropeBackward" else si])
        for i in range(n):
            for h in range(heads):
                for p in range(pairs):
                    at=i*width+h*dh+2*p; a,z=values[at:at+2]; idx=2*((i%t)*pairs+p)
                    co,si=coeff[idx:idx+2]; c0,s0=ref_coeff[idx:idx+2]
                    frozen.extend([a*co-z*si,a*si+z*co])
                    fresh.extend([a*c0-z*s0,a*s0+z*c0])
        return frozen,fresh
    def attention(ins,conf,recompute,output_only=False,mass_only=False):
        assert not (output_only and mass_only) and not (recompute and (output_only or mass_only))
        (qs,q),(ks,k),(vs,v),(ys,y),(ss,stats),(sc,scale),(gs,gy)=ins
        b,h,n,d=qs; bk,g,m,dk=ks; bv,gv,mv,dv=vs
        assert b==bk==bv and g==gv and m==mv and d==dk and h%g==0
        assert ys==gs==[b,h,n,dv] and ss==[b,h,n,2] and sc==[1]
        dq=[D(0)]*len(q);dk=[D(0)]*len(k);dv_grad=[D(0)]*len(v)
        fresh_y=[]; fresh_stats=[]
        def dot(a,b):return sum((x*z for x,z in zip(a,b)),D(0))
        for batch in range(b):
            for head in range(h):
                group=batch*g+head//(h//g)
                for i in range(n):
                    row=(batch*h+head)*n+i; qi=row*d; yi=row*dv
                    hi=m-n+i+1 if conf["causal"] else m
                    lo=max(0,hi-conf["window"]) if conf["causal"] and conf["window"] else 0
                    js=list(range(lo,hi)); assert js
                    scores=[dot(q[qi:qi+d],k[(group*m+j)*d:(group*m+j+1)*d])*scale[0] for j in js]
                    peak=max(scores) if recompute or mass_only else stats[2*row]
                    weights=[(z-peak).exp() for z in scores]
                    mass=sum(weights) if recompute or mass_only else stats[2*row+1]
                    assert mass>0
                    probs=[z/mass for z in weights]
                    fresh_stats.extend([peak,mass])
                    fresh_y.extend(sum((p*v[(group*m+j)*dv+z] for j,p in zip(js,probs)),D(0)) for z in range(dv))
                    upstream=gy[yi:yi+dv]
                    dps=[dot(upstream,v[(group*m+j)*dv:(group*m+j+1)*dv]) for j in js]
                    if recompute:delta=dot(probs,dps)
                    elif output_only:
                        # Keep the actual saved probability normalization in
                        # the VJP, but substitute only the ideal forward Y
                        # in delta = dY dot Y. This is a counterfactual, not
                        # the rounded kernel's internal intermediate.
                        p0=max(scores);w0=[(z-p0).exp() for z in scores];m0=sum(w0)
                        delta=dot([w/m0 for w in w0],dps)
                    else:delta=dot(upstream,y[yi:yi+dv])
                    for j,p,dp in zip(js,probs,dps):
                        ds=p*(dp-delta)*scale[0]; ki=(group*m+j)*d; vi=(group*m+j)*dv
                        for z in range(d):
                            dq[qi+z]+=ds*k[ki+z];dk[ki+z]+=ds*q[qi+z]
                        for z in range(dv):dv_grad[vi+z]+=p*upstream[z]
        return (dq,dk,dv_grad),fresh_y,fresh_stats
    with localcontext() as ctx:
        ctx.prec=85
        for obs in source:
            name,policy=obs["name"],obs["policy"]; tag=(name,policy)
            assert name in cases and policy in policies and tag not in seen;seen.add(tag)
            c=cases[name]; conf=c["config"]
            expected=defaultdict(int)
            expected[(c["finalNorm"]["gamma"],"norm")]+=1
            if extended:
                expected[(c["finalNorm"]["gamma"],"normForward")]+=1
                for kind in ("affineForward","affineDx"):expected[(c["head"]["weight"],kind)]+=1
            for b in c["blocks"]:
                for norm in ("norm1","norm2"):
                    expected[(b[norm]["gamma"],"norm")]+=1
                    expected[(b[norm]["gamma"],"residual2")]+=1
                expected[(b["norm1"]["gamma"],"residual3")]+=1
                expected[(b["ffIn"]["weight"],"tfaGelu" if conf["activation"]=="gelu" else "tfaRelu")]+=1
                expected[(b["outProj"]["weight"],"attention")]+=1
                if extended:
                    for aff in ("q","k","v","outProj","ffIn","ffOut"):
                        for kind in ("affineForward","affineDx"):expected[(b[aff]["weight"],kind)]+=1
                    for aff in ("q","k"):
                        for kind in ("ropeForward","ropeBackward"):expected[(b[aff]["weight"],kind)]+=1
                    for norm in ("norm1","norm2"):expected[(b[norm]["gamma"],"normForward")]+=1
                    for aff in ("outProj","ffOut"):expected[(b[aff]["weight"],"residualForward")]+=1
                    expected[(b["ffIn"]["weight"],"activationForward")]+=1
            actual=defaultdict(int)
            for record in obs["records"]:
                key,kind=record["key"],record["kind"]; actual[(key,kind)]+=1
                ins=[tensor(x) for x in record["inputs"]];outs=[tensor(x) for x in record["outputs"]]
                fresh=None
                if kind.startswith("residual"):
                    assert len(ins)==(2 if kind=="residualForward" else int(kind[-1])) and len(outs)==1 and all(x[0]==outs[0][0] for x in ins)
                    refs=[list(map(sum,zip(*(v for _,v in ins))))]; labels=["sum"]
                elif kind in ("tfaRelu","tfaGelu"):
                    assert len(ins)==2 and len(outs)==1 and ins[0][0]==ins[1][0]==outs[0][0]
                    vals=[]
                    # Exact binary64 constants of Nim's implemented tanh GELU.
                    a=D.from_float(0.79788456080286535588);b=D.from_float(0.044715)
                    for x,dy in zip(ins[0][1],ins[1][1]):
                        if kind=="tfaRelu":f=D(x>0)
                        elif x>=20:f=D(1)
                        elif x<=-20:f=D(0)
                        else:
                            u=a*(x+b*x*x*x);e=(2*u).exp();z=(e-1)/(e+1)
                            f=(1+z)/2+x*(1-z*z)*a*(1+3*b*x*x)/2
                        vals.append(dy*f)
                    refs=[vals];labels=["dx"]
                elif kind in ("affineForward","affineDx"):
                    dot,shape=affine_dot(ins)
                    assert all(s==shape for s,_ in outs)
                    if kind=="affineDx":
                        assert len(ins)==2 and len(outs)==3
                        accurate=policy in ("tgpAccurate","tgpAffineOnly","tgpAccurateResidual")
                        assert outs[0]==outs[2 if accurate else 1]
                        refs=[dot]*3;labels=["actual","rounded","accurate"]
                    else:
                        assert len(ins)==3 and len(outs)==2 and ins[2][0]==[shape[1]]
                        bias=ins[2][1]
                        exact=[d+bias[i%shape[1]] for i,d in enumerate(dot)]
                        refs=[exact]*2;labels=["actual","accurate_candidate"]
                        # Isolate the unavoidable second rounding of the
                        # bias add from errors in dot-product computation.
                        fresh=[D.from_float(float(d))+bias[i%shape[1]] for i,d in enumerate(dot)]
                elif kind in ("ropeForward","ropeBackward"):
                    assert len(outs)==1 and outs[0][0]==ins[0][0]
                    frozen,fresh=rope(ins,conf,c,kind)
                    refs=[frozen];labels=["rotation"]
                elif kind=="normForward":
                    (shape,x),(gsh,gamma),(bsh,beta),(esh,eps)=ins
                    n,w=shape;assert gsh==bsh==[w] and esh==[1] and eps[0]>0
                    assert len(outs)==1 and outs[0][0]==shape
                    vals=[]
                    for i in range(n):
                        row=x[i*w:(i+1)*w];mu=sum(row)/w
                        inv=(sum((a-mu)**2 for a in row)/w+eps[0]).sqrt()**-1
                        vals.extend((a-mu)*inv*gamma[j]+beta[j] for j,a in enumerate(row))
                    refs=[vals];labels=["output"]
                elif kind=="activationForward":
                    assert len(ins)==len(outs)==1 and ins[0][0]==outs[0][0]
                    vals=[]
                    a=D.from_float(0.79788456080286535588);b=D.from_float(0.044715)
                    for x in ins[0][1]:
                        if conf["activation"]=="relu":y=max(D(0),x)
                        elif x>=20:y=x
                        elif x<=-20:y=D(0)
                        else:
                            u=a*(x+b*x*x*x);e=(2*u).exp();y=x*e/(1+e)
                        vals.append(y)
                    refs=[vals];labels=["output"]
                elif kind=="norm":
                    (shape,xhat),(ish,inv),(gsh,gamma),(dsh,dy)=ins
                    n,w=shape;assert dsh==shape and ish==[n] and gsh==[w]
                    assert [x[0] for x in outs]==[shape,[w],[w]]
                    dx=[];dg=[D(0)]*w;db=[D(0)]*w
                    for i in range(n):
                        p=i*w; h=[dy[p+j]*gamma[j] for j in range(w)]
                        mu=sum(h)/w; mhu=sum(h[j]*xhat[p+j] for j in range(w))/w
                        for j in range(w):
                            dx.append((h[j]-mu-xhat[p+j]*mhu)*inv[i])
                            dg[j]+=dy[p+j]*xhat[p+j];db[j]+=dy[p+j]
                    refs=[dx,dg,db];labels=["dx","dgamma","dbeta"]
                else:
                    assert kind=="attention" and len(ins)==7 and len(outs)==3
                    assert [x[0] for x in outs]==[x[0] for x in ins[:3]]
                    refs,_,_=attention(ins,conf,False);labels=["dq","dk","dv"]
                    forward_refs,forward_y,forward_stats=attention(ins,conf,True)
                    if extended:
                        mass_refs,_,_=attention(ins,conf,False,mass_only=True)
                        output_refs,_,_=attention(ins,conf,False,output_only=True)
                        for label,got,ref in [("forward_y",ins[3][1],forward_y),
                            ("forward_peak",ins[4][1][::2],forward_stats[::2]),
                            ("forward_mass",ins[4][1][1::2],forward_stats[1::2])]:
                            results.append(dict(case=name,policy=policy,key=key,kind="attentionForward",
                                                output=label,local=metrics(got,ref)))
                assert len(refs)==len(outs)==len(labels)
                for j,(label,(_,got),ref) in enumerate(zip(labels,outs,refs)):
                    item=dict(case=name,policy=policy,key=key,kind=kind,output=label,
                              local=metrics(got,ref))
                    if kind=="attention":
                        # Signed decomposition per element: observed - fresh =
                        # (observed - frozen cache) + (frozen cache - fresh).
                        fresh=forward_refs[j]
                        item.update(cache_inherited=metrics(ref,fresh),total_frozen_qkv=metrics(got,fresh))
                        if extended:
                            item.update(mass_only_effect=metrics(ref,mass_refs[j]),
                                        output_only_effect=metrics(ref,output_refs[j]),
                                        joint_minus_individual=metrics(fresh,[m+y-r for m,y,r in zip(mass_refs[j],output_refs[j],ref)]))
                    elif kind in ("ropeForward","ropeBackward"):
                        item.update(coefficient_inherited=metrics(ref,fresh),total_frozen_input=metrics(got,fresh))
                    elif kind=="affineForward":
                        item.update(two_step_reference=metrics(got,fresh),
                                    bias_rounding_inherited=metrics(fresh,ref))
                    results.append(item)
            assert actual==expected,(name,policy,actual,expected)
    assert seen=={(n,p) for n in cases for p in policies}
    print("Lot 63 operator trace:" if extended else "Lot 62 operator trace:",len(seen),"case/policy combinations;",len(results),"output tensors")
    return dict(schema=2 if extended else 1,scope=("Lot 63 adds matched rounded/accurate affinity controls, frozen forward normalization/activation/residual/attention, Decimal counterfactuals replacing only cached mass/peak or only output Y, and RoPE with recorded binary64 coefficients vs independent Decimal85 trigonometry. Forward affine dot+bias compared with both exact and two-step dot-rounding reference. " if extended else "")+"Decimal85 on frozen binary64 operator inputs. Norm uses cached xhat/invStd; GELU uses exact binary64 formula constants; attention uses saved y/peak/mass and compares an independent recomputation from frozen Q/K/V. Cache-inherited and local errors are signed components before MAE; their magnitudes need not add. No claim of inherited error from earlier LM layers or end-to-end attribution. See lot60-stage-trace for full-chain affine adjoints.",outputs=results)

def summarize_forward_prototype(path):
    """Entire-model opt-in policy vs the same historical accurate VJP.
    Reference is the binary64-rounded independent Decimal85 fixture.
    """
    from decimal import Decimal as D, localcontext
    source=json.loads(Path(path).read_text())
    suffix=".forward.json"
    assert str(path).endswith(suffix)
    old=json.loads(Path(str(path)[:-len(suffix)]).read_text())
    full_cases={c["name"]:c for c in json.loads(Path("tests/fixtures/typed_transformer.json").read_text())}
    cases={name:c["oracle"] for name,c in full_cases.items()}
    py={};unavailable=[]
    try:
        import torch
        from typed_transformer_oracle import torch_reference
    except ImportError as exc:
        torch_info={"status":"unavailable","reason":str(exc)}
    else:
        torch.set_num_threads(1)
        for name,c in full_cases.items():
            for dtype,dt in (("f32",torch.float32),("f64",torch.float64)):
                try:py[name,dtype]=torch_reference(c,dt)
                except (AttributeError,NotImplementedError,RuntimeError,TypeError) as exc:
                    unavailable.append(dict(case=name,dtype=dtype,reason=str(exc)))
        torch_info=dict(status=("partial" if py else "unavailable") if unavailable else "measured",
                        version=torch.__version__,threads=1,unavailable=unavailable)
    baseline={(o["name"],o["dtype"]):o for o in old}
    assert len(baseline)==len(old)
    seen=set();rows=[]
    def metric(values,ref):
        assert len(values)==len(ref)>0 and all(math.isfinite(x) for x in values)
        errors=[abs(D.from_float(float(a))-D.from_float(float(b))) for a,b in zip(values,ref)]
        return dict(count=len(errors),mae=str(sum(errors)/len(errors)),max_abs=str(max(errors)),
                    worst_index=max(range(len(errors)),key=errors.__getitem__))
    with localcontext() as ctx:
        ctx.prec=85
        for obs in source:
            tag=(obs["name"],obs["dtype"])
            assert tag not in seen and tag in baseline;seen.add(tag)
            base=baseline[tag];ref=cases[tag[0]]
            assert set(obs["grads"])==set(base["accurateResidualGradients"])==set(ref["grads"])
            fields=[("logits",base["output"],obs["logits"],ref["output"]),
                    ("loss",[base["loss"]],[obs["loss"]],[ref["loss"]])]
            for key,values in ref["grads"].items():
                fields.append(("grad:"+key,base["accurateResidualGradients"][key],obs["grads"][key],values))
            pytorch=py.get(tag)
            if pytorch is not None:assert set(pytorch["grads"])==set(ref["grads"])
            for key,a,b,values in fields:
                row=dict(case=tag[0],dtype=tag[1],key=key,baseline=metric(a,values),accurate_forward=metric(b,values))
                if pytorch is not None:
                    actual=pytorch["output"] if key=="logits" else [pytorch["loss"]] if key=="loss" else pytorch["grads"][key[5:]]
                    row["torch"]=metric(actual,values)
                rows.append(row)
    assert seen==set(baseline)=={(k,d) for k in cases for d in ("f32","f64")}
    return dict(schema=1,scope="End-to-end opt-in accurateForwardAffine=true; both arms use tgpAccurateResidual, same fixture inputs, weights and labels. Reference is Decimal85 rounded to binary64 in the immutable fixture. PyTorch, if available, uses the same fixture and reference, with one CPU thread and the independent torch_reference implementation. No change to default; no performance claim.",outputs=rows,torch=torch_info)

def summarize_forward_bench(path):
    groups=defaultdict(lambda:defaultdict(dict))
    for r in csv.DictReader(Path(path).open(newline="")):
        tag=(r["dtype"],int(r["threads"]),r["mode"]);policy=int(r["accurate_forward"]);rep=int(r["rep"])
        assert [int(r[k]) for k in ("d","hidden","context","layers","heads","kv_heads","vocab")]==[256,384,32,2,4,2,128]
        ms=float(r["ms"]);loss=float(r["loss"]);peak=int(r["peak_bytes"])
        assert policy in (0,1) and rep not in groups[tag][policy] and math.isfinite(ms) and ms>0
        assert math.isfinite(loss) and (loss==0 if tag[-1]=="predict" else loss>0) and 0<peak<=128*1024*1024
        groups[tag][policy][rep]=r
    assert set(groups)=={(d,t,m) for d in ("f32","f64") for t in (1,4,8) for m in ("predict","train")}
    rows=[]
    for (dtype,threads,mode),g in sorted(groups.items()):
        assert set(g)=={0,1} and all(set(reps)==set(range(12)) for reps in g.values())
        times=[[float(g[p][i]["ms"]) for i in range(12)] for p in (0,1)]
        assert all(len({float(r["loss"]) for r in reps.values()})==1 for reps in g.values())
        rows.append(dict(dtype=dtype,threads=threads,mode=mode,baseline_ms=times[0],accurate_ms=times[1],
            baseline_median_ms=statistics.median(times[0]),accurate_median_ms=statistics.median(times[1]),
            paired_slowdown=statistics.median(y/x for x,y in zip(*times)),
            peak_bytes_cumulative=max(int(r["peak_bytes"]) for reps in g.values() for r in reps.values())))
    return dict(schema=1,scope="Synthetic two-block d256 GQA LM, n32, forward predict and SUM CE backward, matching tgpAccurateResidual. Four warmups and twelve paired alternating reps. Peak is context-accounted cumulative high-water, not per-policy memory or RSS. No accuracy reference on synthetic model; use fixture prototype report.",geometries=rows)

def summarize_lot64(path,mode):
    import csv
    import json
    import math
    import statistics as stat
    from collections import defaultdict
    from decimal import Decimal as D, localcontext
    from pathlib import Path

    def read(path):
        return json.loads(Path(path).read_text())

    def dec(xs):
        return [D.from_float(float(x)) for x in xs]

    def metric(got, ref):
        assert len(got) == len(ref) > 0
        values = dec(got)
        assert all(x.is_finite() for x in values) and all(x.is_finite() for x in ref)
        err = [abs(a-b) for a,b in zip(values,ref)]
        return dict(count=len(err),mae=str(sum(err)/len(err)),max_abs=str(max(err)),
                    worst_index=max(range(len(err)),key=err.__getitem__))

    def raw_norm(path):
        rows = read(path)
        seen=set()
        out=[]
        with localcontext() as ctx:
            ctx.prec=85
            for r in rows:
                w,n=r["width"],r["rows"]
                tag=(r["dtype"],w)
                assert tag not in seen and n==17 and len(r["x"])==w*n
                seen.add(tag)
                x,g,b=map(dec,(r["x"],r["gamma"],r["beta"]))
                assert len(g)==len(b)==w
                eps=dec([r["epsilon"]])[0]
                ref=[]
                for i in range(n):
                    vals=x[i*w:(i+1)*w]
                    m=sum(vals)/w
                    inv=1/(sum((v-m)**2 for v in vals)/w+eps).sqrt()
                    ref.extend((v-m)*inv*ga+be for v,ga,be in zip(vals,g,b))
                out.append(dict(dtype=tag[0],width=w,
                                standard=metric(r["standard"],ref),precise=metric(r["precise"],ref)))
            assert seen=={(dt,w) for dt in ("f32","f64") for w in (1,3,7,17,65,257,1025)}
            aggregate={}
            for dt in ("f32","f64"):
                subset=[x for x in out if x["dtype"]==dt]
                result={}
                for arm in ("standard","precise"):
                    n=sum(r[arm]["count"] for r in subset)
                    result[arm]=dict(count=n,mae=str(sum(D(r[arm]["mae"])*r[arm]["count"] for r in subset)/n),
                                     max_abs=str(max(D(r[arm]["max_abs"]) for r in subset)))
                # The fixed synthetic suite must not regress in aggregate; no
                # claim that each coefficient or complete network improves.
                assert D(result["precise"]["mae"])<=D(result["standard"]["mae"])
                assert D(result["precise"]["max_abs"])<=D(result["standard"]["max_abs"])
                aggregate[dt]=result
        return dict(schema=1,scope="Decimal85 direct population variance and affine on actual binary inputs; unrounded reference, 17 rows per width",geometries=out,aggregate=aggregate)

    def lm(path):
        fixtures={x["name"]:x for x in read("tests/fixtures/typed_transformer.json")}
        base={(x["name"],x["dtype"]):x for x in read(path)}
        affine={(x["name"],x["dtype"]):x for x in read(path+".forward.json")}
        candidates={}
        for x in read(path+".norm64.json"):
            key=(x["name"],x["dtype"],x["affine"])
            assert key not in candidates
            candidates[key]=x
        expected={(name,dt) for name in fixtures for dt in ("f32","f64")}
        assert set(base)==set(affine)==expected
        assert set(candidates)=={(*k,a) for k in expected for a in (False,True)}
        try:
            import torch
            from typed_transformer_oracle import torch_reference
        except ImportError as exc:
            torch_info={"status":"unavailable","reason":str(exc)}
            py={}
        else:
            torch.set_num_threads(1)
            py={}
            failures=[]
            for name,dt in sorted(expected):
                try:py[name,dt]=torch_reference(fixtures[name],torch.float32 if dt=="f32" else torch.float64)
                except (RuntimeError,NotImplementedError,AttributeError,TypeError) as exc:failures.append(dict(case=name,dtype=dt,reason=str(exc)))
            torch_info=dict(status="measured" if not failures else "partial" if py else "unavailable",version=torch.__version__,threads=1,failures=failures)
        out=[]
        with localcontext() as ctx:
            ctx.prec=85
            for key in sorted(expected):
                name,dt=key
                b=base[key]
                arms={"standard":dict(logits=b["output"],loss=b["loss"],grads=b["accurateResidualGradients"]),
                      "affine":affine[key],"norm":candidates[(*key,False)],"both":candidates[(*key,True)]}
                if key in py:
                    a=py[key]
                    arms["torch"]=dict(logits=a["output"],loss=a["loss"],grads=a["grads"])
                oracle=fixtures[name]["oracle"]
                for a in arms.values():assert set(a["grads"])==set(oracle["grads"])
                for field,values in [("logits",oracle["output"]),("loss",[oracle["loss"]])]+[("grad:"+k,v) for k,v in oracle["grads"].items()]:
                    entry=dict(case=name,dtype=dt,key=field)
                    for label,a in arms.items():
                        got=a["grads"][field[5:]] if field.startswith("grad:") else [a["loss"]] if field=="loss" else a["logits"]
                        entry[label]=metric(got,dec(values))
                    out.append(entry)
        # Independently evaluate SUM CE from the actual frozen logits,
        # separating output-rounding error from upstream model error.
        loss_rows=[]
        if mode=="loss69" or any("wideLoss" in x for x in candidates.values()):
            import struct
            with localcontext() as ctx:
                ctx.prec=85
                for (name,dt,aff),x in sorted(candidates.items()):
                    f=fixtures[name]
                    labs=f["labels"]
                    n=f["vocab"]
                    logits=dec(x["logits"])
                    assert len(logits)==len(labs)*n
                    total=D(0)
                    for i,label in enumerate(labs):
                        row=logits[i*n:(i+1)*n]
                        top=max(row)
                        total+=top-row[label]+sum((v-top).exp() for v in row).ln()
                    got=x["wideLoss"]
                    if dt=="f32":
                        assert got==struct.unpack("!f",struct.pack("!f",float(total)))[0]
                    else:
                        assert got==x["loss"]
                    ref=dec([f["oracle"]["loss"]])
                    loss_rows.append(dict(case=name,dtype=dt,affine=aff,actual_logits_ce=str(total),
                        native=x["loss"],wide=got,native_error=metric([x["loss"]],ref),
                        wide_error=metric([got],ref)))
        site_rows=[]
        seen=set()
        with localcontext() as ctx:
            ctx.prec=85
            for obs in read(path+".sites64.json"):
                name,dt,site=obs["name"],obs["dtype"],obs["site"]
                assert (name,dt) in expected and 1<=site<=2*len(fixtures[name]["blocks"])+1
                assert (name,dt,site) not in seen;seen.add((name,dt,site))
                ref=fixtures[name]["oracle"]
                assert set(obs["grads"])==set(ref["grads"])
                fields=[("logits",obs["logits"],ref["output"]),("loss",[obs["loss"]],[ref["loss"]])]
                fields += [("grad:"+k,obs["grads"][k],v) for k,v in ref["grads"].items()]
                for key,got,values in fields:
                    site_rows.append(dict(case=name,dtype=dt,site=site,key=key,metric=metric(got,dec(values))))
            assert seen=={(name,dt,i) for name,dt in expected for i in range(1,2*len(fixtures[name]["blocks"])+2)}
        return dict(schema=1,scope="Four forward policies and single normalization sites, all Nim arms tgpAccurateResidual, same frozen fixture. Oracle rounded binary64 as lot63. Torch single thread if installed.",torch=torch_info,outputs=out,sites=site_rows,loss_precision=loss_rows)

    def stages(path):
        conf={x["name"]:x["config"] for x in read("tests/fixtures/typed_transformer.json")}
        rows=read(path)
        out=[]
        seen=set()
        with localcontext() as ctx:
            ctx.prec=85
            for x in rows:
                tag=(x["name"],x["policy"],x["key"])
                assert tag not in seen
                seen.add(tag)
                q,k,v,y,stats,scale,dy=x["inputs"]
                b,h,n,w=q["shape"]
                _,g,m,vw=v["shape"]
                _,_,_,kw=k["shape"]
                assert kw==w and dy["shape"]==y["shape"] and h%g==0
                qp,kp,vp,yp,sp,s,gy=[dec(z["values"]) for z in (q,k,v,y,stats,scale,dy)]
                a=x["outputs"][0]
                assert a["shape"][1]==7 and len(a["values"])==a["shape"][0]*7
                actual=defaultdict(list);reference=defaultdict(list)
                coords=set()
                c=conf[x["name"]]
                for i in range(0,len(a["values"]),7):
                    row,j,score,prod,p,delta,ds=a["values"][i:i+7]
                    assert row==int(row) and j==int(j)
                    row,j=int(row),int(j)
                    assert 0<=row<b*h*n and 0<=j<m and (row,j) not in coords
                    coords.add((row,j))
                    batch,head,pos=row//(h*n),(row//n)%h,row%n
                    if c["causal"]:
                        hi=m-n+pos+1
                        lo=max(0,hi-c["window"]) if c["window"] else 0
                        assert lo<=j<hi
                    group=batch*g+head//(h//g)
                    sd,dd,pp,pr,dsd=dec([score,delta,p,prod,ds])
                    exact_score=sum(qp[row*w+z]*kp[(group*m+j)*w+z] for z in range(w))*s[0]
                    exact_delta=sum(gy[row*vw+z]*yp[row*vw+z] for z in range(vw))
                    exact_prod=sum(gy[row*vw+z]*vp[(group*m+j)*vw+z] for z in range(vw))
                    exact_p=(sd-sp[row*2]).exp()/sp[row*2+1]
                    for label,obs,ref in (("score",score,exact_score),("delta",delta,exact_delta),("probability",p,exact_p)):
                        actual[label].append(obs);reference[label].append(ref)
                    if p!=0:
                        actual["dP"].append(prod);reference["dP"].append(exact_prod)
                        actual["dS"].append(ds);reference["dS"].append(pp*(pr-dd)*s[0])
                expected=sum((min(m,m-n+i+1) if not c["window"] else min(c["window"],m-n+i+1)) if c["causal"] else m for i in range(n))*b*h
                assert len(coords)==expected
                for label in actual:
                    out.append(dict(case=tag[0],policy=tag[1],key=tag[2],stage=label,local=metric(actual[label],reference[label])))
        assert len(rows)>0 and all(x["stage"] in ("score","delta","probability","dP","dS") for x in out)
        return dict(schema=1,scope="Diagnostic replay of the actual shared backward helpers, not timing trace. Decimal85 local error on frozen inputs; delta repeated per visible key; dP/dS skipped if p=0.",outputs=out)

    def timings(path,mode):
        groups=defaultdict(dict)
        for r in csv.DictReader(Path(path).open(newline="")):
            if mode=="tuner":
                keys=("dtype","seed","queries","keys","width","groups","threads","window","causal")
                arm=int(r["policy"]);rep=int(r["rep"]);assert 0<=arm<6 and 0<=rep<116
                assert int(r["failures"])==0 and 0<=int(r["staging_bytes"])<=4*1024*1024
                if arm in (2,3) and int(r["arms"]):assert int(r["arms"])==2 and int(r["completed"])<=12
            elif mode=="norm-bench":
                keys=("dtype","rows","width","threads","capture")
                arm=int(r["policy"]);rep=int(r["rep"]);assert arm in (0,1) and 0<=rep<12
            else:
                keys=("dtype","threads","d","hidden","context","layers","heads","kv_heads","vocab","mode")
                arm=int(r["accurate_forward"]);rep=int(r["rep"]);assert 0<=arm<4 and 0<=rep<12
            tag=tuple(r[k] for k in keys)
            assert (arm,rep) not in groups[tag]
            ms=float(r["ms"]);assert math.isfinite(ms) and ms>0
            groups[tag][arm,rep]=r
        result=[]
        for tag,rs in groups.items():
            na,nr=(6,116) if mode=="tuner" else (2,12) if mode=="norm-bench" else (4,12)
            assert set(rs)=={(i,j) for i in range(na) for j in range(nr)}
            ms=lambda i,j:float(rs[i,j]["ms"])
            pairs=lambda a,b,js:stat.median(ms(a,i)/ms(b,i) for i in js) if js else None
            row=dict(zip(keys,tag))
            if mode=="tuner":
                for a in range(4):
                    arms=int(rs[a,0]["arms"])
                    assert arms in ((0,3,6) if a<2 else (0,2))
                    assert all(int(rs[a,i]["arms"])==arms for i in range(nr))
                    if arms:
                        for i in range(6*arms):
                            r=rs[a,i]
                            assert r["phase"]==("jtpWarmup" if i<arms else "jtpSample")
                            assert int(r["completed"])==i+1 and 0<=int(r["executed"])<arms
                        assert all(int(rs[a,i]["completed"])==6*arms for i in range(6*arms,nr))
                        assert int(rs[a,nr-1]["rechecks"])>=1
                    else:assert all(rs[a,i]["phase"]=="jtpBypass" for i in range(nr))
                settled=[i for i in range(nr) if all(rs[a,i]["phase"] in ("jtpSettled","jtpBypass") for a in range(4))]
                row.update(stream_speedup=pairs(0,2,list(range(nr))),cold_12_speedup=pairs(0,2,list(range(12))),
                           settled_speedup=pairs(0,2,settled),settled_count=len(settled),
                           fixed_aa_median_abs_log=stat.median(abs(math.log(ms(4,i)/ms(5,i))) for i in range(nr)),
                           adaptive_aa_median_abs_log=stat.median(abs(math.log(ms(0,i)/ms(1,i))) for i in range(nr)),
                           anchor_aa_median_abs_log=stat.median(abs(math.log(ms(2,i)/ms(3,i))) for i in range(nr)),
                           final=[{k:int(rs[a,nr-1][k]) for k in ("arms","completed","chosen","rechecks","failures")} for a in range(4)])
            else:
                row.update(median_ms=[stat.median(ms(a,i) for i in range(nr)) for a in range(na)],
                           paired_slowdown=[pairs(a,0,list(range(nr))) for a in range(na)],
                           cumulative_peak_bytes=max(int(r["peak_bytes"]) for r in rs.values()))
            result.append(row)
        assert len(result)=={"tuner":16,"norm-bench":108,"lm-bench":12}[mode],len(result)
        return dict(schema=1,mode=mode,scope="Paired alternating order; raw timing, no speed gate. Context peak is cumulative high-water, not RSS or marginal allocation.",geometries=result)

    r={"raw":raw_norm,"lm":lm,"loss69":lm,"stages":stages}.get(mode)
    return r(path) if r else timings(path,mode)

def summarize_lot65(path, mode):
    """Fail closed on missing/repeated pairs and geographies. Performance is
    evidence, not a gate: per-rep mean of independent A/A and B/B replicas."""
    import csv
    import statistics as stat
    from collections import defaultdict
    keys = ("dtype","seed","threads","width","prefix") if mode in ("decode","decode66") else (
        "phase","dtype","seed","rows","width","threads","capture","backend","isa")
    groups=defaultdict(dict)
    for r in csv.DictReader(Path(path).open(newline="")):
        tag=tuple(r[k] for k in keys)
        arm,rep=int(r["arm"]),int(r["rep"])
        ms=float(r["ms"])
        assert 0<=arm<4 and 0<=rep<12 and math.isfinite(ms) and ms>0
        assert (arm,rep) not in groups[tag]
        assert int(r["peak_bytes"])>=0
        if mode in ("small","norm66"):assert 1<=int(r["iters"])<=4096
        groups[tag][arm,rep]=r
    assert groups
    assert len({tag[keys.index("seed")] for tag in groups})==1
    seed=next(iter(groups))[keys.index("seed")]
    assert seed.isdigit()
    if mode in ("decode","decode66"):
        widths=(64,128,256,512) if mode=="decode66" else (64,256)
        want={(dt,seed,str(t),str(w),str(p)) for dt in ("f32","f64")
              for t in (1,4,8) for w in widths
              for p in ((8,32,128) if mode=="decode66" and w<=128 else (8,32))}
        assert set(groups)==want
    elif mode=="norm66":
        api={tag for tag in groups if tag[0]=="api"}
        assert len({tag[-1] for tag in api})==1
        isa=next(iter(api))[-1]
        assert isa in ("isaScalar","isaAvx2Fma","isaAvx512Fma","isaNeon")
        want={("api",dt,seed,str(n),str(w),str(t),str(c),"backendAuto",isa)
              for dt in ("f32","f64") for n in (1,7,8,9,10,16,32,64)
              for w in (3,16,17,65,257,513,1023,1024,1025,1026)
              for t in (1,4,8) for c in (0,1)}
        assert api==want
        want.add(("dispatch","none",seed,"1","0","1","0","backendAuto",isa))
        if isa=="isaAvx512Fma":
            want|={("isa",dt,seed,"1",str(w),"1",str(c),"backendAuto",isa)
                   for dt in ("f32","f64") for w in (16,17,31,32,33,63,64,65,127,128,129,257,513,1023,1024,1025,1026)
                   for c in (0,1)}
        assert set(groups)==want
    else:
        widths=(1,3,4,7,8,15,16,17,31,32,33,63,64,65,127,128,129,257,513,1025)
        api={tag for tag in groups if tag[0]=="api"}
        assert len({tag[-1] for tag in api})==1
        isa=next(iter(api))[-1]
        want={("api",dt,seed,str(n),str(w),str(t),str(c),"backendAuto",isa)
              for dt in ("f32","f64") for n in (1,2,4,8,9) for w in widths
              for t in (1,4,8) for c in (0,1)}
        assert api==want
        native={tag for tag in groups if tag[0]=="kernel"}
        variants={(tag[-2],tag[-1]) for tag in native}
        assert ("backendScalar","isaScalar") in variants and ("backendAuto",isa) in variants
        assert all(b in ("backendScalar","backendAuto","backendAvx2","backendAvx512","backendNeon") for b,i in variants)
        for b,i in variants:
            if b=="backendAvx2":assert i=="isaAvx2Fma"
            if b=="backendAvx512":assert i=="isaAvx512Fma"
            if b=="backendNeon":assert i=="isaNeon"
        if isa=="isaAvx512Fma":assert ("backendAvx2","isaAvx2Fma") in variants and ("backendAvx512","isaAvx512Fma") in variants
        if isa=="isaAvx2Fma":assert ("backendAvx2","isaAvx2Fma") in variants
        if isa=="isaNeon":assert ("backendNeon","isaNeon") in variants
        assert native=={("kernel",dt,seed,"1",str(w),"1",str(c),b,i)
                      for dt in ("f32","f64") for w in widths for c in (0,1) for b,i in variants}
        assert set(groups)==api|native
    rows=[]
    for tag,rs in groups.items():
        assert set(rs)=={(a,r) for a in range(4) for r in range(12)}
        if mode in ("small","norm66"):assert len({r["iters"] for r in rs.values()})==1
        ms=lambda a,r:float(rs[a,r]["ms"])
        old=lambda r:(ms(0,r)+ms(1,r))/2
        new=lambda r:(ms(2,r)+ms(3,r))/2
        ratio=[old(r)/new(r) for r in range(12)]
        rows.append(dict(zip(keys,tag),median_ms=[stat.median(ms(a,r) for r in range(12)) for a in range(4)],
            speedup=stat.median(ratio),wins=sum(x>1 for x in ratio),
            legacy_aa_abs_log=stat.median(abs(math.log(ms(0,r)/ms(1,r))) for r in range(12)),
            small_aa_abs_log=stat.median(abs(math.log(ms(2,r)/ms(3,r))) for r in range(12)),
            cumulative_peak_bytes=max(int(x["peak_bytes"]) for x in rs.values())))
    scope=(
        "API legacy uncached vs generalized precise path (n>8 legacy equals lot65 norm); ISA phase AVX512 vs AVX2 native rows, no dispatch; dispatch phase uncached vs warm cache. Two replicas per arm, exact parity, no speed gate."
        if mode=="norm66" else
        "Decode precise default vs opt-in AVX2 FP32 policy, two replicas each, FP64 unchanged control; no prefill timing or PyTorch comparison."
        if mode=="decode66" else
        "Paired same-input legacy/optimized precise forward, two replicas each; time per raw call or decoded token. Exact parity asserted by executable; high-water memory is cumulative, no speed gate.")
    return dict(schema=1,mode=mode,seed=int(seed),samples=len(rows)*48,scope=scope,geometries=rows)


def summarize_pool(path):
    groups=defaultdict(dict)
    with Path(path).open(newline="") as src:
        for r in csv.DictReader(src):
            t,rep,n,ns=map(int,(r["threads"],r["rep"],r["iters"],r["elapsed_ns"]))
            assert n==64 and ns>0 and rep not in groups[r["seed"],t]
            groups[r["seed"],t][rep]=ns/n
    seeds={k[0] for k in groups}
    assert len(seeds)==1
    seed=next(iter(seeds))
    assert set(groups)=={(seed,t) for t in (1,2,4,8)}
    medians={}
    for (_,t),data in groups.items():
        assert set(data)==set(range(24))
        medians[t]=statistics.median(data.values())
    return dict(schema=1,mode="pool",seed=int(seed),samples=96,median_ns=medians,
                scope="Warm synchronous submission including join and one counter per task. Direct call at one thread.")

ARMS69=("tgvLegacy","adaptive68","tgvBlocked","tgvParallel","tgvAdaptive","tgvAdaptive")

def validate_task_trials(row,stable=False):
    """Replay the bounded vote from actual, unsmoothed warm and sample times."""
    raw=row["trials"]
    if row["schedule"]!="otpSettled":
        assert not raw
        return []
    limit=int(row["limit"])
    budget=list(dict.fromkeys([1,2,min(4,limit),limit]))
    observed=[tuple(map(int,item.split("/"))) for item in raw.split("|")]
    rounds=7 if stable else 4
    assert len(observed)==int(row["completed"])==rounds*len(budget)
    expected=[t for i in range(rounds) for t in (budget if i%2==0 else budget[::-1])]
    assert [t for t,_ in observed]==expected and all(ns>0 for _,ns in observed)
    samples={t:[ns for tasks,ns in observed[len(budget):] if tasks==t] for t in budget}
    work=int(row["k"])*int(row["n"])
    best=min(limit,1 if work<393216 else 2 if work<786432 else 4) if stable else 1
    for t in budget:
        if t==best:continue
        votes=sum(a*1.07<b for a,b in zip(samples[t],samples[best]))
        if votes>=(5 if stable else 2) and all(
            statistics.median(samples[t][j:j+3])*1.07<statistics.median(samples[best][j:j+3])
            for j in range(0,rounds-1,3)):
            best=t
    assert best==int(row["tile_tasks"])
    return [dict(tasks=t,warmup_ns=observed[i][1],samples_ns=samples[t]) for i,t in enumerate(budget)]

def summarize_gemv(path,lot69=False):
    """Fixed-ISA component ablation. Validate actual receipts including tails."""
    grid=((1,127,129,0),(1,128,128,0),(1,256,256,0),(1,512,256,0),
          (1,512,512,0),(1,512,768,0),(1,768,512,0),(1,513,575,0),
          (1,768,768,0),(1,1024,1024,0),(1,1536,1536,0),(1,2048,2048,0),
          (2,256,256,0),(4,256,256,0),(1,512,128,1),(1,512,1025,1),(1,1024,2048,1))
    families={"backendAvx2":("isaAvx2Fma",4,2),"backendAvx512":("isaAvx512Fma",8,4),
              "backendNeon":("isaNeon",2,4),"backendAuto":("isaScalar",0,0)}
    policies=("tgvLegacy","tgvLegacy","tgvBlocked","tgvParallel","tgvAdaptive","tgvAdaptive")
    if lot69:
        policies=ARMS69
        grid=((1,127,64,0),(1,128,63,0),(1,128,64,0),(1,128,65,0),(1,129,64,0),
              (1,64,128,0),(1,127,129,0),(1,128,128,0),(1,256,256,0),
              (1,512,255,0),(1,512,256,0),(1,512,257,0),(1,512,512,0),
              (1,512,768,0),(1,768,512,0),(1,513,575,0),(1,768,768,0),
              (1,1024,1024,0),(1,2048,2048,0),(2,256,256,0),(4,256,256,0),
              (1,128,64,1),(1,512,1025,1))
    keys=("dtype","seed","threads","backend","m","k","n","transposed","accurate")
    groups=defaultdict(dict)
    available=set()
    with Path(path).open(newline="") as src:
        for r in csv.DictReader(src):
            dt,seed,t,be,m,k,n,tr,acc=tag=tuple(r[key] if key in ("dtype","backend") else int(r[key]) for key in keys)
            arm,rep,iters,ns=map(int,(r["arm"],r["rep"],r["iters"],r["elapsed_ns"]))
            assert 0<=arm<6 and 0<=rep<6 and (arm,rep) not in groups[tag]
            assert ns>0 and iters==max(1,131072//(m*k*n)) and int(r["allocations"])==iters
            assert int(r["peak_bytes"])>0 and r["policy"]==policies[arm]
            available.add(r["available"])
            isa,doubles,vectors=families[be]
            assert isa==r["requested_isa"] and r["isa"] in ("isaScalar",isa)
            cells,scalar,tasks,blocked=map(int,(r["native_cells"],r["scalar_cells"],r["tile_tasks"],r["blocked_cells"]))
            assert cells+scalar==m*n and min(cells,scalar,tasks,blocked)>=0
            assert int(r["replayed_cells"])==0 and tasks<=t
            small=lot69 and m==1 and not tr and k*n>=8192 and arm in (2,4,5)
            if lot69:
                limit,steps,kv=map(int,(r["limit"],r["completed"],r["kv64_cells"]))
                assert kv==(64 if doubles and small and acc and (k,n)==(128,64) else 0)
                assert r["schedule"] in ("otpBypass","otpSettled")
                if arm not in (3,4) or rep!=0:assert r["trials"]==""
                if r["schedule"]=="otpSettled":
                    assert m==1 and arm in (3,4,5) and 1<limit<=t and k*n>131072
                    assert steps==(8 if limit==2 else 12 if limit<=4 else 16)
                    assert tasks in {1,2,min(4,limit),limit}
                else:
                    assert steps==0
                if m==1 and arm in (3,4,5) and k*n<=131072:assert tasks<=1
                if doubles and k==n==512 and t>1 and arm in (3,4,5):
                    assert r["schedule"]=="otpSettled"
            if doubles and (m*k*n>=16384 or small):
                lanes=doubles*(2 if dt=="f32" and not acc else 1)
                width=lanes*vectors
                assert r["isa"]==isa and scalar==m*(n%lanes) and tasks>=1
                eligible=m==1 and not tr and (arm in (2,4,5) or (lot69 and arm==1))
                assert blocked==(n-n%width if eligible else 0)
                if m==1 and (arm==1 if lot69 else arm in (3,4,5)) and k==n==512 and t>1:
                    assert tasks>1
                if m*k*n<1048576 and (arm in (0,2) or (not lot69 and arm==1) or m!=1):
                    assert tasks==1
            else:
                assert blocked==tasks==0
                if not doubles:assert cells==0
            groups[tag][arm,rep]=r
    backends={k[3] for k in groups}
    seeds={k[1] for k in groups}
    assert len(seeds)==1 and backends and ("backendAuto" not in backends or len(backends)==1)
    assert len(available)==1 and set(available.pop().split("|"))==backends
    seed=next(iter(seeds))
    want={(dt,seed,t,be,m,k,n,tr,acc) for dt in ("f32","f64") for t in (1,2,4,8)
          for be in backends for m,k,n,tr in grid for acc in (0,1)}
    assert set(groups)==want
    rows=[]
    for tag,data in groups.items():
        assert set(data)=={(a,r) for a in range(6) for r in range(6)}
        row=dict(zip(keys,tag))
        def ns(a,r):
            s=data[a,r]
            return int(s["elapsed_ns"])/int(s["iters"])
        def paired(a,b):
            return statistics.median(sum(ns(i,r) for i in a)*len(b)/(sum(ns(i,r) for i in b)*len(a))
                                     for r in range(6))
        def noise(a,b):
            return statistics.median(abs(math.log(ns(a,r)/ns(b,r))) for r in range(6))
        times=[statistics.median(ns(a,r) for r in range(6)) for a in range(6)]
        receipts=[]
        for a in range(6):
            fields=("native_cells","scalar_cells","tile_tasks","blocked_cells")
            if lot69:fields+=("kv64_cells","completed","limit")
            observed={tuple(int(data[a,r][name]) for name in fields) for r in range(6)}
            assert len(observed)==1
            receipts.append(dict(zip(fields,observed.pop())))
            if lot69:
                schedules={data[a,r]["schedule"] for r in range(6)}
                assert len(schedules)==1
                receipts[-1]["schedule"]=schedules.pop()
        assert (lot69 or receipts[0]==receipts[1]) and receipts[4]==receipts[5]
        if lot69:
            row["task_trials"]={policies[a]:validate_task_trials(data[a,0]) for a in (3,4)}
        baseline=[0] if lot69 else [0,1]
        logical=row["k"]*row["n"]*(4 if row["dtype"]=="f32" else 8)
        row.update(isa=data[0,0]["isa"],median_ns=times,receipts=receipts,
                   logical_weight_GB_s=[logical/x for x in times],
                   speedup=paired(baseline,[4,5]),blocked_speedup=paired(baseline,[2]),
                   parallel_speedup=paired(baseline,[3]),pool_over_blocked=paired([2],[4,5]),
                   legacy_aa_abs_log=noise(0,1),adaptive_bb_abs_log=noise(4,5),
                   peak_bytes=max(int(s["peak_bytes"]) for s in data.values()))
        if lot69:
            del row["legacy_aa_abs_log"]
            row["over_lot68"]=paired([1],[4,5])
        rows.append(row)
    return dict(schema=2 if lot69 else 1,mode="gemv",seed=seed,arms=policies,samples=len(rows)*36,geometries=rows,
                scope="Fixed supported backends. Allocating API, group medians and paired ratios. Logical weight bytes per ns, not DRAM traffic. Peak covers context tensor buffers only.")

def summarize_lot67(path, mode, gemv=False, lot69=False):
    """Lot66 vs extended row admission, or lot67 vs adaptive GEMV.
    Profiling and latency runs are separate. Check every group, arm, rep,
    and profile call count. Nested counters are never added to leaf sums."""
    import csv
    import statistics as stat
    from collections import defaultdict
    keys = ("phase","dtype","seed","rows","width","threads","capture","backend","isa") if mode=="norm" else (
        "phase","dtype","seed","threads","width","prefix")
    if gemv:keys+=("accurate",)
    phases = ("pfEmbedding","pfNorm","pfQkv","pfRope","pfCacheAppend","pfAttention",
              "pfMerge","pfOut","pfResidual","pfFfIn","pfActivation","pfFfOut","pfHead",
              "pfMatmul","pfBias","pfFinite","pfModel","pfReadScope")
    leaf = phases[:13]
    affine = ("pfQkv","pfOut","pfFfIn","pfFfOut","pfHead")
    isa_fields = ("isaScalar","isaAvx2Fma","isaAvx512Fma","isaNeon","isaSve")
    receipt_fields = ("native_calls","native_cells","scalar_cells","replayed_cells","tile_tasks")+isa_fields
    if gemv:receipt_fields+=("blocked_cells",)
    if lot69:receipt_fields+=("kv64_cells","tuning_calls","settled_calls")
    calls = dict(zip(phases,(1,5,6,2,2,2,2,2,4,2,2,2,1,13,13,13,1,1)))
    reps = 4 if mode=="profile" else (8 if gemv else 12)
    arms=6 if lot69 else 4
    def rounds(tag):
        if not lot69:return reps
        _,dtype,_,threads,width,prefix,accurate=tag
        return 24 if mode=="lm" and (dtype,threads,width,prefix,accurate)==("f32","2","512","8","1") else 6
    assert mode in ("norm","lm","profile")
    groups=defaultdict(dict)
    with Path(path).open(newline="") as src:
        reader=csv.DictReader(src)
        for r in reader:
            tag=tuple(r[k] for k in keys)
            arm,rep=int(r["arm"]),int(r["rep"])
            assert 0<=arm<arms and 0<=rep<rounds(tag) and (arm,rep) not in groups[tag]
            if lot69:
                pos=int(r["position"])
                assert 0<=pos<6 and r["policy"]==ARMS69[arm]
                assert arm==((0,1,5,2,4,3)[pos]+rep+int(r["seed"]))%6
            assert int(r["peak_bytes"])>=0
            if gemv:assert int(r["allocations"])>0 and int(r["peak_bytes"])>0
            if mode=="profile":
                count=1 if r["phase"]=="prefill" else 4
                total=int(r["elapsed_ns"])
                assert total>0
                for phase in phases:
                    assert int(r[phase+"_calls"])==calls[phase]*count
                    assert int(r[phase+"_ns"])>=0
                ns=lambda phase:int(r[phase+"_ns"])
                assert sum(ns(x) for x in leaf)<=ns("pfModel")<=ns("pfReadScope")<=total
                assert sum(ns(x) for x in ("pfMatmul","pfBias","pfFinite"))<=sum(ns(x) for x in affine)
                for phase in affine:
                    receipt={f:int(r[phase+"_"+f]) for f in receipt_fields}
                    assert min(receipt.values())>=0
                    assert sum(receipt[f] for f in isa_fields)==calls[phase]*count
                    assert receipt["native_calls"]<=calls[phase]*count
                    assert (receipt["native_cells"]>0)==(receipt["native_calls"]>0)
                    if gemv:
                        width=int(r["width"])
                        tokens=int(r["prefix"]) if r["phase"]=="prefill" else count
                        outputs={"pfQkv":4*width*tokens,"pfOut":2*width*tokens,
                                 "pfFfIn":3*width*tokens,"pfFfOut":2*width*tokens,"pfHead":128*count}
                        assert receipt["native_cells"]+receipt["scalar_cells"]==outputs[phase]
                        assert receipt["replayed_cells"]==0
                        assert receipt["tile_tasks"]<=int(r["threads"])*calls[phase]*count
                        expected=0
                        blocked=arm in (1,2,4,5) if lot69 else arm>=2
                        if blocked and r["phase"]=="decode" and phase!="pfHead" and receipt["native_calls"]:
                            expected=outputs[phase]
                            # At d128 each KV projection is below strictTileWork.
                            if phase=="pfQkv" and width==128 and (not lot69 or arm==1):expected//=2
                        assert receipt["blocked_cells"]==expected
                        if lot69:
                            kv=expected//2 if (phase=="pfQkv" and width==128 and
                                arm!=1 and r["accurate"]=="1") else 0
                            assert receipt["kv64_cells"]==kv
                            assert receipt["tuning_calls"]==0 and receipt["settled_calls"]<=calls[phase]*count
                            if arm not in (3,4,5) or r["phase"]=="prefill":
                                assert receipt["settled_calls"]==0
                            if phase=="pfQkv" and width==512 and r["phase"]=="decode" and arm in (3,4,5):
                                # Four K/V calls per token must be local.
                                assert receipt["tile_tasks"]<=(4+2*int(r["threads"]))*count
                        if phase=="pfOut" and r["phase"]=="decode" and width==512 and receipt["native_calls"] and (not lot69 or arm in (0,1,2)):
                            parallel=(arm==1 if lot69 else arm>=2) and int(r["threads"])>1
                            assert (receipt["tile_tasks"]>calls[phase]*count)==parallel
            else:
                ms=float(r["ms"])
                assert math.isfinite(ms) and ms>0
                if mode=="norm":assert 1<=int(r["iters"])<=128
            groups[tag][arm,rep]=r
    assert groups
    seeds={tag[keys.index("seed")] for tag in groups}
    assert len(seeds)==1
    seed=next(iter(seeds))
    assert seed.isdigit()
    if mode=="norm":
        isas={tag[-1] for tag in groups}
        assert len(isas)==1
        isa=next(iter(isas))
        assert isa in ("isaScalar","isaAvx2Fma","isaAvx512Fma","isaNeon")
        want={("api",dt,seed,str(n),str(w),str(t),str(c),"backendAuto",isa)
              for dt in ("f32","f64") for n in (1,7,8,9,10,16,32,64,128)
              for w in (3,16,17,65,257,513,1023,1024,1025,1026)
              for t in (1,4,8) for c in (0,1)}
    elif gemv:
        want={(phase,dt,seed,str(t),str(w),str(prefix),str(acc))
              for phase in ("prefill","decode") for dt in ("f32","f64")
              for t in (1,2,4,8) for w in (128,256,512,768) for prefix in (8,32) for acc in (0,1)}
    else:
        want={(phase,dt,seed,str(t),str(w),str(prefix))
              for phase in ("prefill","decode") for dt in ("f32","f64")
              for t in (1,4,8) for w in (64,128,256,512) for prefix in (8,9,32,128)}
    assert set(groups)==want
    rows=[]
    for tag,rs in groups.items():
        count=rounds(tag)
        assert set(rs)=={(a,r) for a in range(arms) for r in range(count)}
        row=dict(zip(keys,tag))
        if gemv:
            allocations={int(r["allocations"]) for r in rs.values()}
            assert len(allocations)==1
            row["caller_tensor_allocations"]=allocations.pop()
        if mode=="profile":
            policies=[]
            for a0 in ((0,1,2,3,4) if lot69 else (0,2)):
                indices=(a0,) if lot69 and a0<4 else (a0,a0+1)
                samples=[rs[a,r] for a in indices for r in range(count)]
                vals=lambda name:[int(s[name]) for s in samples]
                totals=vals("elapsed_ns")
                def derived(s):
                    ns=lambda phase:int(s[phase+"_ns"])
                    return (ns("pfModel")-sum(ns(x) for x in leaf),
                            ns("pfReadScope")-ns("pfModel"),
                            int(s["elapsed_ns"])-ns("pfReadScope"))
                remainder=[derived(s) for s in samples]
                names=("lot67","adaptive") if gemv else ("lot66","extended")
                policies.append(dict(policy=ARMS69[a0] if lot69 else names[a0//2],
                    median_elapsed_ns=stat.median(totals),
                    stages={phase:dict(calls=int(samples[0][phase+"_calls"]),
                        median_ns=stat.median(vals(phase+"_ns")),
                        median_fraction_of_elapsed=stat.median(x/y for x,y in zip(vals(phase+"_ns"),totals)))
                        for phase in phases},
                    contraction_receipts={phase:{field:stat.median(vals(phase+"_"+field))
                        for field in receipt_fields} for phase in affine},
                    median_other_model_ns=stat.median(x[0] for x in remainder),
                    median_scope_outside_model_ns=stat.median(x[1] for x in remainder),
                    median_session_outside_scope_ns=stat.median(x[2] for x in remainder)))
            row["policies"]=policies
        elif lot69:
            ms=lambda a,r:float(rs[a,r]["ms"])
            def paired(a):
                return [2*ms(a,r)/(ms(4,r)+ms(5,r)) for r in range(count)]
            row.update(repetitions=count,median_ms=[stat.median(ms(a,r) for r in range(count)) for a in range(6)],
                speedup=stat.median(paired(0)),over_lot68=stat.median(paired(1)),
                pool_over_blocked=stat.median(paired(2)),blocking_over_parallel=stat.median(paired(3)),
                wins=sum(v>1 for v in paired(0)),wins_over_lot68=sum(v>1 for v in paired(1)),
                adaptive_bb_abs_log=stat.median(abs(math.log(ms(4,r)/ms(5,r))) for r in range(count)))
        else:
            if mode=="norm":assert len({r["iters"] for r in rs.values()})==1
            ms=lambda a,r:float(rs[a,r]["ms"])
            ratio=[(ms(0,r)+ms(1,r))/(ms(2,r)+ms(3,r)) for r in range(reps)]
            row.update(median_ms=[stat.median(ms(a,r) for r in range(reps)) for a in range(4)],
                speedup=stat.median(ratio),wins=sum(x>1 for x in ratio),
                legacy_aa_abs_log=stat.median(abs(math.log(ms(0,r)/ms(1,r))) for r in range(reps)),
                small_aa_abs_log=stat.median(abs(math.log(ms(2,r)/ms(3,r))) for r in range(reps)))
            if gemv:row["adaptive_bb_abs_log"]=row.pop("small_aa_abs_log")
        row["cumulative_peak_bytes"]=max(int(x["peak_bytes"]) for x in rs.values())
        rows.append(row)
    scope=("Instrumented initiating-thread wall time; includes synchronous workers, not CPU sums. Leaf, affine substage and enclosing scopes overlap by design; compare fractions only within the instrumented run, not speedup."
           if mode=="profile" else
           "Uninstrumented paired exact lot66 row admission versus opt-in extended SIMD, same binary and ISA; prefill per chunk, decode per token; cumulative context peak."
           if mode=="lm" else
           "Uninstrumented paired lot66 precise LayerNorm versus extended row SIMD; n<=8 no-op control. Same dtype, ISA and pool policy; cumulative context peak.")
    if gemv:
        if mode=="lm":
            scope="Uninstrumented same-binary lot67 vs adaptive GEMV. Auto ISA, prefill per chunk and decode per token."
        scope+=" Allocation counts are caller tensor buffers per timed group. Context peak is cumulative, excluding model construction."
        mode="gemv-"+mode
    if lot69:
        if mode=="gemv-lm":
            scope="Uninstrumented paired latencies, ms per prefill chunk or decode token. Ratios divide reference by mean adaptive time per repetition. Context peak excludes model weights."
        return dict(schema=2,mode=mode,seed=int(seed),arms=ARMS69,
                    samples=sum(map(len,groups.values())),scope=scope,geometries=rows)
    return dict(schema=1,mode=mode,seed=int(seed),samples=len(rows)*4*reps,scope=scope,geometries=rows)

def summarize70(path, mode, backend_path, seed):
    """Treat the executable's ISA inventory as part of the expected grid."""
    backends=Path(backend_path).read_text().splitlines()
    assert backends and backends[0]=="backendAuto" and len(set(backends))==len(backends)
    assert set(backends)<=set(["backendAuto","backendAvx2","backendAvx512","backendNeon"])
    with Path(path).open(newline="") as src:
        data=list(csv.DictReader(src))
    assert data and all(int(r["seed"])==seed and None not in r and None not in r.values() for r in data)
    if mode=="micro":
        groups=micro70(data,backends[1:] or backends)
    else:
        groups=sessions70(data,backends,mode=="stability")
    result=dict(schema=1,mode=mode,seed=seed,backends=backends,samples=len(data),
                scope="Median paired lot 69 time divided by stable time. Cold means first use of the policy key in this process. No timer for validation or output serialization.",
                geometries=groups)
    if mode=="stability":
        result["restarts"]=restart_summary70(groups)
    return result


def restart_summary70(groups):
    # Repetitions within one process reuse the decision. Compare only
    # independent process starts, separating ISA changes from task changes.
    fields=("backend","dtype","accurate","prefix")
    by_key=defaultdict(list)
    for group in groups:
        by_key[tuple(group[k] for k in fields)].append(group)
    rows=[]
    for key,starts in sorted(by_key.items()):
        assert sorted(x["restart"] for x in starts)==[0,1,2]
        row=dict(zip(fields,key))
        for arm,label in enumerate(("lot69","stable")):
            choices=[[tuple(map(int,c.split("/")[:2])) for c in x["last"][arm].split("|")]
                     for x in starts]
            tasks={tuple(t for _,t in choice) for choice in choices}
            isas={tuple(i for i,_ in choice) for choice in choices}
            pairs=[(x,y) for i,a in enumerate(choices) for b in choices[i+1:]
                   for x,y in zip(a,b) if x[0]==y[0]]
            row[label]=dict(task_patterns=len(tasks),isa_patterns=len(isas),
                            matched_isa_calls=len(pairs),
                            changed_tasks=sum(x[1]!=y[1] for x,y in pairs))
        for name in ("first","decode_per_token","total"):
            ms=[x["metrics"][name] for x in starts]
            row[name]=dict(median_warm_over_lot69=statistics.median(m["over_lot69"] for m in ms),
                           median_cold_over_lot69=statistics.median(
                               m["first_pass_ms"][0]/m["first_pass_ms"][1] for m in ms))
        rows.append(row)
    return rows


def micro70(rows,backends):
    small=[(7,64),(8,7),(8,8),(9,9),(16,15),(16,16),(31,17),(32,32),(63,31),
           (64,32),(64,63),(64,64),(96,63),(127,64),(128,63),(128,64),(128,65),
           (129,64),(63,129),(15,257),(127,129),(128,128)]
    large=[(512,256),(512,512),(512,768),(768,512),(768,768),(1024,1024),(2048,2048)]
    keys=("dtype","threads","backend","k","n","accurate")
    groups=defaultdict(dict)
    for r in rows:
        t,k,n,acc,arm,rep,pos,iters,ns,native,scalar,dense,kv,tasks,limit,steps=(
            int(r[x]) for x in ("threads","k","n","accurate","arm","rep","position","iters",
            "elapsed_ns","native_cells","scalar_cells","small_cells","kv64_cells","tile_tasks","limit","completed"))
        tag=(r["dtype"],t,r["backend"],k,n,acc)
        assert (arm,rep) not in groups[tag] and pos in (0,1)
        assert arm==(pos+int(r["seed"])+rep)%2 and ns>0
        assert iters==(min(128,max(1,32768//(k*n))) if t==1 else 1)
        assert 0<=native<=n and native+scalar==n and 0<=tasks<=t
        isa={"backendAvx2":"isaAvx2Fma","backendAvx512":"isaAvx512Fma","backendNeon":"isaNeon"}.get(r["backend"])
        eligible=bool(isa and acc and k>=8 and n>=8 and k*n<16384)
        assert dense==(n if arm==1 and eligible and (k,n)!=(128,64) else 0)
        assert kv==(64 if eligible and (k,n)==(128,64) else 0)
        if dense or kv or (isa and k*n>=16384):
            assert r["isa"]==isa and native==n and tasks>=1
        if acc and k*n<8192 and not dense:assert native==tasks==0
        if k*n<=131072 or t==1:assert tasks<=1
        if isa and t>1 and k*n>131072:
            assert r["schedule"]=="otpSettled" and 1<=tasks<=limit<=t
        else:
            assert r["schedule"]=="otpBypass" and steps==limit==0
        if rep!=0:assert not r["trials"]
        groups[tag][arm,rep]=r
    expected={(dt,t,be,k,n,acc) for dt in ("f32","f64") for t in (1,2,4,8)
              for be in backends for k,n in (small if t==1 else large) for acc in (0,1)}
    assert set(groups)==expected
    result=[]
    for tag,group in sorted(groups.items()):
        assert set(group)=={(a,r) for a in range(2) for r in range(8)}
        receipts=[]
        for a in range(2):
            cols=("isa","tile_tasks","native_cells","scalar_cells","small_cells","kv64_cells","schedule","limit","completed")
            states={tuple(group[a,r][c] for c in cols) for r in range(8)}
            assert len(states)==1
            receipt=dict(zip(cols,states.pop()))
            receipt["trials"]=validate_task_trials(group[a,0],stable=bool(a))
            receipts.append(receipt)
        def ns(a,r):
            row=group[a,r]
            return int(row["elapsed_ns"])/int(row["iters"])
        ratios=[ns(0,r)/ns(1,r) for r in range(8)]
        result.append(dict(zip(keys,tag),receipts=receipts,
            median_ns=[statistics.median(ns(a,r) for r in range(8)) for a in range(2)],
            over_lot69=statistics.median(ratios),wins=sum(x>1 for x in ratios)))
    return result


def sessions70(rows,backends,focus):
    keys=("dtype","width","accurate","prefill_threads","decode_threads","prefix","tokens","backend","restart")
    policies=["geLot69","geStable","geLocalFixed","geSplitFixed","geSplitTuned","geStable"]
    order=[0,1,5,2,4,3] if focus else [0,1]
    groups=defaultdict(dict)
    for row in rows:
        def v(key):return int(row[key])
        tag=tuple(row[k] if k in ("dtype","backend") else v(k) for k in keys)
        arm,rep,pos=v("arm"),v("rep"),v("position")
        assert (arm,rep) not in groups[tag] and 0<=pos<len(order)
        expected=((order[pos]+rep+v("restart")+v("seed"))%len(order) if rep else
                  (pos+v("restart")+v("seed")//2)%2 if pos<2 else pos)
        assert arm==expected and row["policy"]==policies[arm]
        assert all(v(k)>0 for k in ("prefill_ns","first_ns","next19_ns","tail_ns","prefill_allocs","decode_allocs"))
        for stage in ("first","twentieth","last"):
            raw=row[stage].split("|")
            assert len(raw)==13
            for j,item in enumerate(raw):
                isa,tasks,ip,phase,steps=map(int,item.split("/"))
                assert 0<=isa<=4 and 0<=tasks<=v("decode_threads") and 0<=steps<=28
                assert ip in range(4) and phase in range(4)
                if stage!="first" or rep:
                    assert ip in (0,3) and phase in (0,3)
                    assert (steps==0 if phase==0 else steps in
                            ((14,21,28) if arm in (1,5) else (8,12,16)))
                fixed={"backendAvx2":1,"backendAvx512":2,"backendNeon":3}.get(row["backend"])
                if fixed:assert isa==fixed and ip==0
                if isa and focus:
                    if j in (1,2,7,8):
                        if arm in (1,5):
                            assert tasks in (1,2)
                            if rep or stage!="first":assert phase==3 and steps==14
                        else:assert tasks==(2 if arm in (3,4) else 1)
                    elif arm in (2,3) and j!=12:
                        assert tasks==2
        assert row["twentieth"]==row["last"]
        if rep:assert row["first"]==row["last"]
        groups[tag][arm,rep]=row
    if focus:
        expected={(dt,512,acc,2,2,prefix,24,be,start) for dt,acc in (("f32",1),("f64",0))
                  for prefix in (8,32) for be in backends for start in range(3)}
    else:
        expected={(dt,w,acc,p,d,32,96,"backendAuto",0) for dt in ("f32","f64")
                  for w in (128,256,512,768) for acc in (0,1)
                  for p,d in ((1,1),(2,2),(4,4),(8,2),(8,4),(8,8))}
    assert set(groups)==expected
    result=[]
    for tag,g in sorted(groups.items()):
        reps=range(1,7 if focus else 5)
        arms=range(len(order))
        assert set(g)=={(a,r) for a in arms for r in [0,*reps] if (a,r)!=(5,0)}
        assert len({(r["prefill_allocs"],r["decode_allocs"]) for r in g.values()})==1
        for a in arms:
            assert len({g[a,r]["last"] for r in reps})==1
            if a!=5:assert g[a,0]["last"]==g[a,1]["last"]
        if focus:
            assert g[5,1]["last"]==g[1,1]["last"]
            # Matched Q, output, up/down and head choices for each K/V ablation.
            for local,split in [(0,4),(2,3)]:
                x,y=[g[a,1]["last"].split("|") for a in (local,split)]
                for j in range(13):
                    if j not in (1,2,7,8):assert x[j]==y[j]
                    else:assert x[j].split("/")[0]==y[j].split("/")[0]
        def duration(a,r,metric):
            row=g[a,r]
            pre,first,next19,tail=(int(row[k]) for k in ("prefill_ns","first_ns","next19_ns","tail_ns"))
            count=int(row["tokens"])
            return dict(prefill=pre,first=first,first20=first+next19,tail_per_token=tail/(count-20),
                        decode_per_token=(first+next19+tail)/count,
                        total=pre+first+next19+tail)[metric]/1e6
        metrics={}
        for metric in ("prefill","first","first20","tail_per_token","decode_per_token","total"):
            def ms(a,r):return duration(a,r,metric)
            def stable(r):return (ms(1,r)+ms(5,r))/2 if focus else ms(1,r)
            ratios=[ms(0,r)/stable(r) for r in reps]
            values=dict(first_pass_ms=[ms(a,0) for a in (0,1)],
                        warm_ms=[statistics.median(ms(a,r) for r in reps) for a in arms],
                        over_lot69=statistics.median(ratios),wins=sum(x>1 for x in ratios))
            if focus:
                values.update(replica_abs_log=statistics.median(abs(math.log(ms(1,r)/ms(5,r))) for r in reps),
                              split_over_local_fixed=statistics.median(ms(2,r)/ms(3,r) for r in reps),
                              split_over_local_tuned=statistics.median(ms(0,r)/ms(4,r) for r in reps))
            metrics[metric]=values
        result.append(dict(zip(keys,tag),repetitions=len(reps),metrics=metrics,
                     policies=policies[:len(order)],last=[g[a,1]["last"] for a in arms]))
    return result


if __name__=="__main__":
    if not __debug__ and any(arg.startswith(("--lot68-","--lot69-","--lot70-","--lot64-lm")) for arg in sys.argv):
        raise RuntimeError("Enable Python assertions for receipt validation")
    if len(sys.argv)>3 and sys.argv[3].startswith("--lot70-"):
        assert len(sys.argv)==6 and sys.argv[3] in ("--lot70-micro","--lot70-stability","--lot70-long")
        summary=summarize70(sys.argv[1],sys.argv[3][8:],sys.argv[4],int(sys.argv[5]))
        Path(sys.argv[2]).write_text(json.dumps(summary,indent=2)+"\n")
        sys.exit(0)
    report=((lambda path:summarize_lot64(path,"loss69")) if sys.argv[3:]==["--lot69-loss"] else
            summarize_pool if sys.argv[3:] in (["--lot68-pool"],["--lot69-pool"]) else
            (lambda path:summarize_gemv(path,lot69=True)) if sys.argv[3:]==["--lot69-gemv"] else
            (lambda path:summarize_lot67(path,sys.argv[3][8:],gemv=True,lot69=True)) if len(sys.argv)==4 and sys.argv[3] in ("--lot69-lm","--lot69-profile") else
            summarize_gemv if sys.argv[3:]==["--lot68-gemv"] else
            (lambda path:summarize_lot67(path,sys.argv[3][8:],gemv=True)) if len(sys.argv)==4 and sys.argv[3] in ("--lot68-lm","--lot68-profile") else
            (lambda path:summarize_lot67(path,sys.argv[3][8:])) if len(sys.argv)==4 and sys.argv[3] in ("--lot67-norm","--lot67-lm","--lot67-profile") else
            (lambda path:summarize_lot65(path,"norm66" if sys.argv[3]=="--lot66-norm" else "decode66")) if len(sys.argv)==4 and sys.argv[3] in ("--lot66-norm","--lot66-decode") else
            (lambda path:summarize_lot65(path,sys.argv[3][8:])) if len(sys.argv)==4 and sys.argv[3] in ("--lot65-small","--lot65-decode") else
            (lambda path:summarize_lot64(path,sys.argv[3][8:])) if len(sys.argv)==4 and sys.argv[3] in ("--lot64-raw","--lot64-lm","--lot64-stages","--lot64-tuner","--lot64-norm-bench","--lot64-lm-bench") else
            (lambda path:summarize_lot62(path,sys.argv[3].split("-")[3],quick=sys.argv[3].endswith("-quick"),lot63=True)) if len(sys.argv)==4 and sys.argv[3] in ("--lot63-f32","--lot63-f64","--lot63-f32-quick","--lot63-f64-quick") else
            (lambda path:summarize_lot62(path,sys.argv[3].split("-")[3],quick=sys.argv[3].endswith("-quick"))) if len(sys.argv)==4 and sys.argv[3] in ("--lot62-f32","--lot62-f64","--lot62-f32-quick","--lot62-f64-quick") else
            summarize_lot61 if sys.argv[3:]==["--lot61"] else
            (lambda path:summarize_lot61(path,quick=True)) if sys.argv[3:]==["--lot61-quick"] else
            summarize_lot60 if sys.argv[3:]==["--lot60"] else
            (lambda path:summarize_lot60(path,quick=True)) if sys.argv[3:]==["--lot60-quick"] else
            (lambda path:summarize_operator_trace(path,extended=True)) if sys.argv[3:]==["--lot63-operator-trace"] else
            summarize_forward_bench if sys.argv[3:]==["--lot63-forward"] else
            summarize_forward_prototype if sys.argv[3:]==["--lot63-forward-prototype"] else
            summarize_operator_trace if sys.argv[3:]==["--operator-trace"] else
            summarize_stage_trace if sys.argv[3:]==["--stage-trace"] else
            summarize_lot59 if sys.argv[3:]==["--lot59"] else
            summarize_lot58 if sys.argv[3:]==["--lot58"] else
            summarize_bias_trace if sys.argv[3:]==["--bias-trace"] else
            summarize_lm57 if sys.argv[3:]==["--lm57"] else
            (lambda path:summarize_lot56(path,tuned=True)) if sys.argv[3:]==["--lot57"] else
            summarize_backward if sys.argv[3:]==["--backward"] else
            summarize_lot56 if sys.argv[3:]==["--lot56"] else summarize)
    Path(sys.argv[2]).write_text(json.dumps(report(sys.argv[1]),indent=2)+"\n")
