"""Independent Decimal oracle for typed LayerNorm, BatchNorm1d and logits.
Only stdlib is required for generating/checking fixtures. Optional CPU PyTorch
checks the normalized classification trajectory against the same immutable
oracle (the Nim observations are emitted by the actual test executable).
"""
import argparse
import json
import math
import struct
from decimal import Decimal as D, localcontext
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/typed_norm_logits.json"
EPS = 0.0009765625
MOM = 0.125
LR = 0.03125
B1, B2 = 0.75, 0.875
WD = 0.0625


def dec(xs):
    return [D.from_float(float(v)) for v in xs]


def norm_oracle(x, gamma, beta, dy, n, c, eps, by_feature=False, fixed=None):
    """Direct high-precision equations, without Nim's shifted/scaled algorithm."""
    groups = c if by_feature else n
    inds = [[i*c+j for i in range(n)] for j in range(c)] if by_feature else [
        list(range(i*c, (i+1)*c)) for i in range(n)]
    y, dx = [D(0)]*(n*c), [D(0)]*(n*c)
    dg, db = [D(0)]*c, [D(0)]*c
    means, variances = [], []
    for group in range(groups):
        idx = inds[group]
        m = sum(x[k] for k in idx)/len(idx) if fixed is None else fixed[0][group]
        v = (sum((x[k]-m)**2 for k in idx)/len(idx)
             if fixed is None else fixed[1][group])
        means.append(m)
        variances.append(v)
        inv = 1/(v+eps).sqrt()
        h = [(x[k]-m)*inv for k in idx]
        grad = [dy[k]*gamma[k%c] for k in idx]
        mh = sum(grad)/len(idx)
        mhx = sum(a*b for a,b in zip(grad,h))/len(idx)
        for k,z,g in zip(idx,h,grad):
            y[k] = z*gamma[k%c]+beta[k%c]
            dx[k] = (g if fixed is not None else g-mh-z*mhx)*inv
            dg[k%c] += dy[k]*z
            db[k%c] += dy[k]
    return dict(output=y,dx=dx,dGamma=dg,dBeta=db),means,variances


def numeric(row):
    return {k:list(map(float,v)) for k,v in row.items()}


def vals(n, salt):
    return [(((i*13+salt*7)%29)-14)/16 for i in range(n)]


def cast32(x):
    return struct.unpack("f",struct.pack("f",x))[0]


def norm_case(name, dtype, n,c,x,by_feature=False):
    if dtype=="f32": x=list(map(cast32,x))
    return dict(name=name,dtype=dtype,n=n,c=c,x=x,gamma=vals(c,3),
                beta=vals(c,4),dy=vals(n*c,5),epsilon=EPS,by_feature=by_feature)


def loss_oracle(x,n,c,labels):
    loss=D(0); p=[]; g=[]
    for i in range(n):
        row=x[i*c:(i+1)*c]
        peak=max(row)
        e=[(v-peak).exp() for v in row]
        den=sum(e)
        loss+=peak-row[labels[i]]+den.ln()
        p.extend(v/den for v in e)
        g.extend((v/den-int(j==labels[i])) for j,v in enumerate(e))
    return dict(loss=[loss],probabilities=p,dx=g)


def affine(x,w,b,n,ni,no):
    return [sum((x[i*ni+k]*w[k*no+j] for k in range(ni)),b[j])
            for i in range(n) for j in range(no)]


def affine_vjp(x,w,dy,n,ni,no):
    dx=[sum(dy[i*no+j]*w[k*no+j] for j in range(no)) for i in range(n) for k in range(ni)]
    dw=[sum(x[i*ni+k]*dy[i*no+j] for i in range(n)) for k in range(ni) for j in range(no)]
    db=[sum(dy[i*no+j] for i in range(n)) for j in range(no)]
    return dx,dw,db


def mlp_case(kind):
    ni,nh,no=3,4,3
    shapes=[ni*nh,nh,nh,nh,nh*no,no]
    initial=[vals(size,i+2) for i,size in enumerate(shapes)]
    # Nontrivial positive/negative gamma, nonzero beta and bias.
    initial[2]=[1.25,0.5,-0.75,1.0]
    batches=[dict(n=n,x=vals(n*ni,seed),labels=[(i+seed)%no for i in range(n)])
             for n,seed in [(3,6),(5,7),(2,8)]]
    spec=dict(name=kind,initial=initial,dims=[ni,nh,no],batches=batches)
    params=list(map(dec,initial))
    m=[[D(0)]*len(v) for v in params]
    v=[[D(0)]*len(w) for w in params]
    lr,wd,b1,b2,eps=dec([LR,WD,B1,B2,EPS])
    rows=[]
    for t,b in enumerate(batches,1):
        n=b["n"]; x=dec(b["x"])
        z=affine(x,params[0],params[1],n,ni,nh)
        norm,_,_=norm_oracle(z,params[2],params[3],[D(0)]*len(z),n,nh,eps)
        # Exact smooth tanh activation.
        h=[((2*u).exp()-1)/((2*u).exp()+1) for u in norm["output"]]
        logits=affine(h,params[4],params[5],n,nh,no)
        loss=loss_oracle(logits,n,no,b["labels"])
        gh,dw2,db2=affine_vjp(h,params[4],[g/n for g in loss["dx"]],n,nh,no)
        na,_,_=norm_oracle(z,params[2],params[3],[g*(1-u*u) for g,u in zip(gh,h)],n,nh,eps)
        dx,dw1,db1=affine_vjp(x,params[0],na["dx"],n,ni,nh)
        grads=[dw1,db1,na["dGamma"],na["dBeta"],dw2,db2]
        row=dict(loss=[loss["loss"][0]/n],logits=logits,dx=dx)
        for k,w in enumerate(params):
            for i,g in enumerate(grads[k]):
                if kind=="sgd":
                    m[k][i]=b1*m[k][i]+g+wd*w[i]
                    w[i]-=lr*m[k][i]
                else:
                    m[k][i]=b1*m[k][i]+(1-b1)*g
                    v[k][i]=b2*v[k][i]+(1-b2)*g*g
                    w[i]=w[i]*(1-lr*wd)-lr*(m[k][i]/(1-b1**t))/((v[k][i]/(1-b2**t)).sqrt()+eps)
            row[f"grad{k}"]=grads[k][:]
            row[f"weight{k}"]=w[:]
            row[f"m{k}"]=m[k][:]
            if kind=="adamw": row[f"v{k}"]=v[k][:]
            row[f"step{k}"]=[t]
        rows.append(numeric(row))
    spec["oracle"]=rows
    return spec


def fixture():
    with localcontext() as ctx:
        ctx.prec=85
        norms=[
            norm_case("ordinary","both",3,4,vals(12,1)),
            norm_case("constant","both",2,3,[4.0]*6),
            norm_case("single-feature","both",3,1,[1.0,2.0,-3.0]),
            norm_case("offset-f32","f32",2,4,[2**20+v for v in vals(8,1)]),
            norm_case("offset-f64","f64",2,4,[2**45+v for v in vals(8,2)]),
        ]
        for c in norms:
            row,_,_=norm_oracle(*map(dec,[c["x"],c["gamma"],c["beta"],c["dy"]]),
                                  c["n"],c["c"],D.from_float(c["epsilon"]))
            c["oracle"]=numeric(row)
        bn=[]; c=4; rm=[D(0)]*c; rv=[D(1)]*c
        for i,n in enumerate([3,5,1,2]):
            training=i<2
            case=norm_case(f"bn-{i}","both",n,c,vals(n*c,7+i),True)
            case["training"]=training
            row,m,v=norm_oracle(*map(dec,[case["x"],case["gamma"],case["beta"],case["dy"]]),
                                   n,c,D.from_float(EPS),True,None if training else (rm,rv))
            if training:
                mom=D.from_float(MOM)
                rm=[(1-mom)*a+mom*b for a,b in zip(rm,m)]
                rv=[(1-mom)*a+mom*b*n/(n-1) for a,b in zip(rv,v)]
            case["oracle"]=numeric(row)
            case["runningMean"]=list(map(float,rm)); case["runningVar"]=list(map(float,rv))
            bn.append(case)
        logits=[]
        for name,dtype,n,c,x,labels in [
            ("ordinary","both",3,4,vals(12,7),[0,2,1]),
            ("ties","both",2,3,[2.0]*6,[0,2]),
            ("extreme","both",2,3,[1000.,0.,-1000.,-1000.,1000.,0.],[2,1]),
            ("tiny-loss","both",1,3,[0.,-40.,-50.],[0]),
            ("single-class","both",2,1,[100.,-100.],[0,0]),
            ("shifted-f32","f32",2,3,[2**20+v for v in vals(6,2)],[1,2]),
            ("shifted-f64","f64",2,3,[2**45+v for v in vals(6,2)],[1,2]),
        ]:
            if dtype=="f32": x=list(map(cast32,x))
            dy=vals(n*c,4)
            ref=loss_oracle(dec(x),n,c,labels)
            pp=ref["probabilities"]; dd=dec(dy)
            ref["softmaxDx"]=[pp[i*c+j]*(dd[i*c+j]-sum(pp[i*c+k]*dd[i*c+k] for k in range(c)))
                              for i in range(n) for j in range(c)]
            logits.append(dict(name=name,dtype=dtype,n=n,c=c,x=x,labels=labels,dy=dy,
                               oracle=numeric(ref)))
        return dict(epsilon=EPS,momentum=MOM,norms=norms,batchNorm=bn,logits=logits,
                    models=[mlp_case("sgd"),mlp_case("adamw")])

def torch_model(spec,dtype):
    import torch
    import torch.nn.functional as fn
    ni,nh,no=spec["dims"]
    shapes=[(ni,nh),(nh,),(nh,),(nh,),(nh,no),(no,)]
    w=[torch.tensor(a,dtype=dtype).reshape(sh).requires_grad_() for a,sh in zip(spec["initial"],shapes)]
    opt=(torch.optim.SGD(w,lr=LR,momentum=B1,weight_decay=WD,foreach=False,fused=False)
         if spec["name"]=="sgd" else
         torch.optim.AdamW(w,lr=LR,betas=(B1,B2),eps=EPS,weight_decay=WD,foreach=False,fused=False))
    def flat(v): return v.detach().reshape(-1).cpu().tolist()
    rows=[]
    for i,b in enumerate(spec["batches"],1):
        opt.zero_grad(set_to_none=True)
        x=torch.tensor(b["x"],dtype=dtype).reshape(b["n"],ni).requires_grad_()
        labels=torch.tensor(b["labels"],dtype=torch.long)
        h=torch.tanh(fn.layer_norm(x@w[0]+w[1],(nh,),w[2],w[3],EPS))
        z=h@w[4]+w[5]; loss=fn.cross_entropy(z,labels)
        loss.backward()
        row=dict(loss=flat(loss),logits=flat(z),dx=flat(x.grad))
        for k,p in enumerate(w): row[f"grad{k}"]=flat(p.grad)
        opt.step()
        for k,p in enumerate(w):
            state=opt.state[p]
            row[f"weight{k}"]=flat(p)
            row[f"m{k}"]=flat(state["momentum_buffer" if spec["name"]=="sgd" else "exp_avg"])
            row[f"step{k}"]=[i if spec["name"]=="sgd" else int(state["step"].item())]
            if spec["name"]=="adamw": row[f"v{k}"]=flat(state["exp_avg_sq"])
        rows.append(row)
    return rows

def compare(a,b,dt):
    if set(a)!=set(b): raise AssertionError("trajectory keys differ")
    errors=[]
    for k in b:
        if len(a[k])!=len(b[k]): raise AssertionError("trajectory shape differs")
        for x,y in zip(a[k],b[k]):
            d=abs(x-y); tol=4e-5 if dt=="f32" else 1e-11
            if not math.isfinite(x) or (k.startswith("step") and x!=y) or d>tol*max(1.,abs(y)):
                raise AssertionError(f"{dt} {k}: {x} != {y}")
            errors.append(d)
    return errors

def compare_torch(data,path,out):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    obs=json.loads(path.read_text())
    actual={(r["case"],r["dtype"],r["mode"],r["step"]):r["values"] for r in obs}
    keys={(s["name"],dt,mode,i) for s in data["models"] for dt in ("f32","f64")
          for mode in ("manual","autograd") for i in range(1,len(s["oracle"])+1)}
    if set(actual)!=keys or len(actual)!=len(obs): raise AssertionError("trajectory coverage mismatch")
    results=[]
    for dt,tp in [("f32",torch.float32),("f64",torch.float64)]:
        tv={s["name"]:torch_model(s,tp) for s in data["models"]}
        for mode in ("manual","autograd"):
            ne=[];te=[];pe=[]
            for s in data["models"]:
                for i,(ref,t) in enumerate(zip(s["oracle"],tv[s["name"]]),1):
                    a=actual[s["name"],dt,mode,i]
                    ne.extend(compare(a,ref,dt));te.extend(compare(t,ref,dt));pe.extend(compare(a,t,dt))
            results.append(dict(dtype=dt,mode=mode,values=len(ne),nim_max_abs=max(ne),
                 torch_max_abs=max(te),paired_max_abs=max(pe),nim_mean_abs=sum(ne)/len(ne),
                 torch_mean_abs=sum(te)/len(te)))
    out.write_text(json.dumps(dict(torch_version=torch.__version__,results=results),indent=2)+"\n")
    print(json.dumps(results,indent=2))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--nim",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args(); data=fixture()
    serialized=json.dumps(data,separators=(",",":"))+"\n"
    if args.write: FIXTURE.write_text(serialized)
    elif FIXTURE.read_text()!=serialized: raise SystemExit("typed norm/logits fixture drift")
    if args.nim:
        if not args.output: parser.error("--nim requires --output")
        compare_torch(data,args.nim,args.output)
if __name__=="__main__": main()
