#!/usr/bin/env python3
"""Check paired benchmark completeness and summarize median speedups.
No hardware-independent performance gate; report fallback and measured ISA.
"""
import csv
import json
import math
import statistics
import sys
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

if __name__=="__main__":
    report=summarize_backward if len(sys.argv)>3 and sys.argv[3]=="--backward" else summarize
    Path(sys.argv[2]).write_text(json.dumps(report(sys.argv[1]),indent=2)+"\n")
