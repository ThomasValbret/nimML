"""Independent dense Decimal reference; optional actual CPU PyTorch SDPA comparison."""
import argparse
import json
from decimal import Decimal as D, localcontext
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/typed_attention.json"


def vals(n, salt):
    return [((i*13+salt*7)%29-14)/16 for i in range(n)]


def case(name, b, h, g, q, k, dk, dv, causal=False, start=-1, window=0, scale=0.0, extreme=False):
    x = dict(name=name, b=b, h=h, g=g, q=q, k=k, dk=dk, dv=dv,
             causal=causal, start=start, window=window, scale=scale,
             query=vals(b*h*q*dk, 1), key=vals(b*g*k*dk, 2),
             value=vals(b*g*k*dv, 3), dy=vals(b*h*q*dv, 4))
    if extreme:
        x["query"] = [v*64 for v in x["query"]]
        x["key"] = [v*64 for v in x["key"]]
    return x


def allowed(c, i, j):
    pos = (c["k"]-c["q"] if c["start"] == -1 else c["start"])+i
    return not c["causal"] or (j <= pos and (not c["window"] or j > pos-c["window"]))


def reference(c):
    b,h,g,q,k,dk,dv = (c[n] for n in ("b","h","g","q","k","dk","dv"))
    with localcontext() as ctx:
        ctx.prec = 85
        x,w,v,dy = ([D.from_float(float(z)) for z in c[n]] for n in ("query","key","value","dy"))
        scale = D.from_float(c["scale"]) if c["scale"] else 1/D(dk).sqrt()
        y,dx,dw,dvalue = ([D(0)]*n for n in (len(dy),len(x),len(w),len(v)))
        for bi in range(b):
            for hi in range(h):
                group = hi//(h//g)
                for i in range(q):
                    qi = ((bi*h+hi)*q+i)*dk
                    yi = ((bi*h+hi)*q+i)*dv
                    keys = [j for j in range(k) if allowed(c,i,j)]
                    ks = [((bi*g+group)*k+j)*dk for j in keys]
                    vs = [((bi*g+group)*k+j)*dv for j in keys]
                    scores = [scale*sum(x[qi+t]*w[ki+t] for t in range(dk)) for ki in ks]
                    peak = max(scores)
                    es = [(s-peak).exp() for s in scores]
                    p = [e/sum(es) for e in es]
                    for t in range(dv):
                        y[yi+t] = sum(a*v[vi+t] for a,vi in zip(p,vs))
                    dp = [sum(dy[yi+t]*v[vi+t] for t in range(dv)) for vi in vs]
                    avg = sum(a*d for a,d in zip(p,dp))
                    for a,d,ki,vi in zip(p,dp,ks,vs):
                        ds = a*(d-avg)*scale
                        for t in range(dk):
                            dx[qi+t] += ds*w[ki+t]
                            dw[ki+t] += ds*x[qi+t]
                        for t in range(dv):
                            dvalue[vi+t] += a*dy[yi+t]
        return {n:list(map(float,z)) for n,z in zip(("output","dq","dk","dv"),(y,dx,dw,dvalue))}


def fixture():
    cases = [
        case("mha",1,2,2,3,4,3,2),
        case("gqa_suffix",2,4,2,3,5,3,2,True),
        case("window",2,4,2,3,5,2,3,True,window=2),
        case("prefix_offset",1,2,1,2,5,3,2,True,start=1),
        case("single_key",1,4,1,3,1,2,3),
        case("extreme_logits",1,2,1,2,4,3,2,scale=1.0,extreme=True),
        case("multi_tile",1,2,1,2,67,3,2),
    ]
    for c in cases:
        c["oracle"] = reference(c)
    return cases


def torch_compare(cases, observations, output):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    actual = {(o["name"],o["dtype"]):o for o in observations}
    report = []
    for c in cases:
        for dtype, td, tol in (("f32",torch.float32,4e-5),("f64",torch.float64,1e-11)):
            b,h,g,q,k,dk,dv = (c[n] for n in ("b","h","g","q","k","dk","dv"))
            t = lambda n,s: torch.tensor(c[n],dtype=td).reshape(s).requires_grad_()
            x,w,v = t("query",(b,h,q,dk)),t("key",(b,g,k,dk)),t("value",(b,g,k,dv))
            mask = torch.tensor([[allowed(c,i,j) for j in range(k)] for i in range(q)])
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                y = F.scaled_dot_product_attention(x,w.repeat_interleave(h//g,dim=1),
                    v.repeat_interleave(h//g,dim=1),attn_mask=mask,
                    scale=c["scale"] or None,dropout_p=0.0)
            y.backward(torch.tensor(c["dy"],dtype=td).reshape(y.shape))
            for n,z in zip(("output","dq","dk","dv"),(y,x.grad,w.grad,v.grad)):
                ref=c["oracle"][n]; py=z.detach().flatten().tolist(); nim=actual[c["name"],dtype][n]
                assert len(ref)==len(py)==len(nim)
                row={"case":c["name"],"dtype":dtype,"quantity":n}
                for label,a in (("nim",nim),("torch",py)):
                    errors=[abs(i-j) for i,j in zip(a,ref)]
                    assert all(e<=tol*max(1,abs(r)) for e,r in zip(errors,ref)),(row,label,max(errors))
                    row[label+"_max_abs"]=max(errors)
                    row[label+"_mean_abs"]=sum(errors)/len(errors)
                report.append(row)
    Path(output).write_text(json.dumps({"torch":torch.__version__,"rows":report},indent=2)+"\n")
    print("PyTorch SDPA and Nim checked against Decimal:",len(report),"quantities")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    p.add_argument("--nim")
    p.add_argument("--output")
    a=p.parse_args()
    cases=fixture()
    if a.write:
        FIXTURE.write_text(json.dumps(cases,separators=(",",":"))+"\n")
    else:
        assert json.loads(FIXTURE.read_text()) == cases, "fixture drift"
    if a.nim:
        torch_compare(cases,json.loads(Path(a.nim).read_text()),a.output)
    print("Decimal attention fixture verified:",len(cases),"cases")
