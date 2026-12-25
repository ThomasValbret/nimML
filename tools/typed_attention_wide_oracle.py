"""Compact wide-head Decimal85 reference. Inputs are exact dyadic patterns
specified by case geometry and the existing independent dense oracle's salts.
Keep all output coefficients and deterministic sampled gradient coordinates;
the Nim qualification also compares every VJP coefficient with scalar.
"""
import argparse
import json
from pathlib import Path
from typed_attention_oracle import case, reference

FIXTURE=Path(__file__).resolve().parents[1]/"tests/fixtures/typed_attention_wide.json"

def fixture():
    cases=[
        case("wide64_gqa_window",1,4,2,2,19,64,67,True,window=17),
        case("wide128_mqa_tail",1,2,1,2,33,128,129,True),
        case("wide64_mha_offset",1,2,2,1,67,64,64,True,start=65),
    ]
    for c in cases:
        r=reference(c)
        c["oracle"]={"output":r["output"]}
        for k in ("dq","dk","dv"):
            a=r[k]
            # Cover beginning/end, dimensional boundaries and a reproducible
            # spread of interior coordinates without embedding the huge input.
            indices=sorted(set([0,len(a)-1]+[i*(len(a)-1)//95 for i in range(96)]))
            c["oracle"][k]={"indices":indices,"values":[a[i] for i in indices],"length":len(a)}
        for k in ("query","key","value","dy"):del c[k]
    return cases

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    cases=fixture()
    if a.write:FIXTURE.write_text(json.dumps(cases,separators=(",",":"))+"\n")
    else:assert json.loads(FIXTURE.read_text())==cases,"wide fixture drift"
    print("Wide Decimal85 oracle verified:",len(cases),"cases")
