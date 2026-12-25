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

if __name__=="__main__":
    Path(sys.argv[2]).write_text(json.dumps(summarize(sys.argv[1]),indent=2)+"\n")
