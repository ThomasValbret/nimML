"""Independent Decimal75 training trajectories and optional matched CPU Torch.
No Nim code or generated Nim values are used to construct the oracle.
"""
import argparse
import json
import math
import struct
from decimal import Decimal as D, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/typed_mlp.json"
CFG = dict(lr=0.03125, momentum=0.5, weight_decay=0.0625,
           beta1=0.75, beta2=0.875, eps=0.0009765625)

def values(n, salt):
    return [float(D(((i * 13 + salt * 7) % 29)-14)/D(23)) for i in range(n)]

def dec(xs):
    return [D.from_float(float(x)) for x in xs]

def forward(x, w, b, batch, ni, no, activation):
    out = []
    for r in range(batch):
        for j in range(no):
            z = sum((x[r*ni+k]*w[k*no+j] for k in range(ni)), b[j])
            if activation == "relu":
                z = max(D(0), z)
            elif activation == "tanh":
                e = (2*z).exp()
                z = (e-1)/(e+1)
            elif activation == "sigmoid":
                z = 1/(1+(-z).exp())
            out.append(z)
    return out

def vjp(x, y, w, gy, batch, ni, no, activation):
    dz = [g * (max(D(0), min(D(1), D(int(v>0)))) if activation=="relu" else
               1-v*v if activation=="tanh" else v*(1-v) if activation=="sigmoid"
               else D(1)) for g,v in zip(gy,y)]
    dw = [sum(dz[r*no+j]*x[r*ni+k] for r in range(batch)) for k in range(ni) for j in range(no)]
    db = [sum(dz[r*no+j] for r in range(batch)) for j in range(no)]
    dx = [sum(dz[r*no+j]*w[k*no+j] for j in range(no)) for r in range(batch) for k in range(ni)]
    return dx,dw,db

def case_spec(name, kind, dims, acts, steps, seed):
    ni,nh,no = dims
    sizes = [ni*nh,nh,nh*no,no]
    return dict(name=name,kind=kind,dims=dims,acts=acts,
                initial=[values(n,seed+i) for i,n in enumerate(sizes)],
                batches=[dict(batch=n,x=values(n*ni,seed+7+t),
                              y=values(n*no,seed+13+t))
                         for t,n in enumerate(steps)])

def oracle_case(spec):
    ni,nh,no = spec["dims"]
    a1,a2 = spec["acts"]
    weights = [dec(x) for x in spec["initial"]]
    m = [[D(0)]*len(x) for x in weights]
    v = [[D(0)]*len(x) for x in weights]
    lr,mu,wd,b1,b2,eps = [D.from_float(CFG[k]) for k in
                           ("lr","momentum","weight_decay","beta1","beta2","eps")]
    rows = []
    for t,batch_data in enumerate(spec["batches"],1):
        batch = batch_data["batch"]
        x,target = dec(batch_data["x"]),dec(batch_data["y"])
        h = forward(x,*weights[:2],batch,ni,nh,a1)
        z = forward(h,*weights[2:],batch,nh,no,a2)
        diff = [a-b for a,b in zip(z,target)]
        loss = sum(a*a for a in diff)/len(diff)
        gh,dw2,db2 = vjp(h,z,weights[2],[2*a/len(diff) for a in diff],batch,nh,no,a2)
        dx,dw1,db1 = vjp(x,h,weights[0],gh,batch,ni,nh,a1)
        grads = [dw1,db1,dw2,db2]
        for k,w in enumerate(weights):
            for i,g in enumerate(grads[k]):
                if spec["kind"]=="sgd":
                    m[k][i] = mu*m[k][i]+g+wd*w[i]
                    w[i] -= lr*m[k][i]
                else:
                    m[k][i] = b1*m[k][i]+(1-b1)*g
                    v[k][i] = b2*v[k][i]+(1-b2)*g*g
                    w[i] = w[i]*(1-lr*wd)-lr*(m[k][i]/(1-b1**t))/((v[k][i]/(1-b2**t)).sqrt()+eps)
        row = dict(loss=[float(loss)],prediction=list(map(float,z)),dx=list(map(float,dx)))
        for k in range(4):
            row[f"grad{k}"] = list(map(float,grads[k]))
            row[f"weight{k}"] = list(map(float,weights[k]))
            row[f"m{k}"] = list(map(float,m[k]))
            if spec["kind"]=="adamw":
                row[f"v{k}"] = list(map(float,v[k]))
            row[f"step{k}"] = [t]
        rows.append(row)
    return rows

def fixture():
    with localcontext() as ctx:
        ctx.prec = 75
        cases = [
            case_spec("sgd-relu","sgd",[3,4,2],["relu","identity"],[3,4,2,5],1),
            case_spec("adamw-smooth","adamw",[3,4,2],["tanh","sigmoid"],[3,4,2,5],3),
            case_spec("adamw-native","adamw",[8,8,3],["tanh","identity"],[8,9],5),
        ]
        for c in cases:
            c["oracle"] = oracle_case(c)
        return dict(config=CFG,cases=cases)

def torch_case(spec, dtype):
    import torch
    ni,nh,no = spec["dims"]
    shapes = [(ni,nh),(nh,),(nh,no),(no,)]
    w = [torch.tensor(a,dtype=dtype).reshape(shape).requires_grad_()
         for a,shape in zip(spec["initial"],shapes)]
    if spec["kind"]=="sgd":
        opt=torch.optim.SGD(w,lr=CFG["lr"],momentum=CFG["momentum"],weight_decay=CFG["weight_decay"],
                            foreach=False,fused=False)
    else:
        opt=torch.optim.AdamW(w,lr=CFG["lr"],betas=(CFG["beta1"],CFG["beta2"]),
                             eps=CFG["eps"],weight_decay=CFG["weight_decay"],foreach=False,fused=False)
    act = {"identity":lambda x:x,"relu":torch.relu,"tanh":torch.tanh,"sigmoid":torch.sigmoid}
    rows=[]
    def py(t): return t.detach().reshape(-1).cpu().tolist()
    for i,b in enumerate(spec["batches"],1):
        opt.zero_grad(set_to_none=True)
        x=torch.tensor(b["x"],dtype=dtype).reshape(b["batch"],ni).requires_grad_()
        target=torch.tensor(b["y"],dtype=dtype).reshape(b["batch"],no)
        h=act[spec["acts"][0]](x@w[0]+w[1])
        z=act[spec["acts"][1]](h@w[2]+w[3])
        loss=((z-target)**2).mean()
        loss.backward()
        row=dict(loss=py(loss),prediction=py(z),dx=py(x.grad))
        for k,p in enumerate(w): row[f"grad{k}"]=py(p.grad)
        opt.step()
        for k,p in enumerate(w):
            state=opt.state[p]
            row[f"weight{k}"]=py(p)
            row[f"m{k}"]=py(state["momentum_buffer" if spec["kind"]=="sgd" else "exp_avg"])
            row[f"step{k}"]=[i if spec["kind"]=="sgd" else int(state["step"].item())]
            if spec["kind"]=="adamw": row[f"v{k}"]=py(state["exp_avg_sq"])
        rows.append(row)
    return rows

def round_bits(x, dtype):
    # Ordered IEEE encodings, including signed values (zeros equivalent).
    fmt, n = ("f",32) if dtype=="f32" else ("d",64)
    u=int.from_bytes(struct.pack(">"+fmt,x),"big")
    sign=1<<(n-1)
    return sign-(u & (sign-1)) if u & sign else sign+u

def score(actual, expected, dtype):
    if set(actual)!=set(expected):
        raise AssertionError("trajectory keys differ")
    err=[]; rel=[]; ulps=[]
    for field in expected:
        aa,ee=actual[field],expected[field]
        if len(aa)!=len(ee): raise AssertionError(f"shape mismatch: {field}")
        for a,e in zip(aa,ee):
            if not math.isfinite(a): raise AssertionError(f"nonfinite {field}")
            delta=abs(a-e)
            tol=3e-5 if dtype=="f32" else 5e-12
            if field.startswith("step"):
                if a!=e: raise AssertionError(f"counter drift {field}: {a} != {e}")
            elif delta>tol*max(1.,abs(e)):
                raise AssertionError(f"{dtype} {field}: {a} != {e}, delta {delta}")
            err.append(delta)
            rel.append(delta/max(abs(e),1e-30))
            ulps.append(abs(round_bits(a,dtype)-round_bits(e,dtype)))
    return err,rel,ulps

def compare_torch(data, nim_path, out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    observed=json.loads(nim_path.read_text())
    keys={(r["case"],r["dtype"],r["mode"],r["step"]):r["values"] for r in observed}
    expected_keys={(c["name"],dt,mode,i) for c in data["cases"]
                   for dt in ("f32","f64") for mode in ("manual","autograd")
                   for i in range(1,len(c["oracle"])+1)}
    if len(keys)!=len(observed) or set(keys)!=expected_keys:
        raise AssertionError("Nim trajectory coverage mismatch")
    report={"schema":"nimml-typed-mlp-comparison/v1","torch_version":torch.__version__,"results":[]}
    for dt,torch_dtype in [("f32",torch.float32),("f64",torch.float64)]:
        for mode in ("manual","autograd"):
            ne=[];te=[];pe=[];nr=[];tr=[];nu=[];tu=[]
            raw=[]
            for c in data["cases"]:
                tv=torch_case(c,torch_dtype)
                for i,(ref,t) in enumerate(zip(c["oracle"],tv),1):
                    n=keys[c["name"],dt,mode,i]
                    e,r,u=score(n,ref,dt); ne+=e;nr+=r;nu+=u
                    e,r,u=score(t,ref,dt); te+=e;tr+=r;tu+=u
                    e,_,_=score(n,t,dt);pe+=e
                    raw.append(dict(case=c["name"],step=i,torch=t,nim=n,oracle=ref))
            report["results"].append(dict(dtype=dt,mode=mode,values=len(ne),
                nim_max_abs=max(ne),torch_max_abs=max(te),paired_max_abs=max(pe),
                nim_mean_abs=sum(ne)/len(ne),torch_mean_abs=sum(te)/len(te),
                nim_max_rel=max(nr),torch_max_rel=max(tr),nim_max_ulp=max(nu),torch_max_ulp=max(tu),
                nim_closer=sum(a<b for a,b in zip(ne,te)),torch_closer=sum(b<a for a,b in zip(ne,te)),
                equal=sum(a==b for a,b in zip(ne,te)),raw=raw))
    out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps([{k:v for k,v in row.items() if k!="raw"} for row in report["results"]],indent=2))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--nim",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    data=fixture()
    serialized=json.dumps(data,separators=(",",":"))+"\n"
    if args.write: FIXTURE.write_text(serialized)
    elif FIXTURE.read_text()!=serialized: raise SystemExit("typed MLP fixture drift")
    if args.nim:
        if not args.output: parser.error("--nim requires --output")
        compare_torch(data,args.nim,args.output)
if __name__=="__main__": main()
