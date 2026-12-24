#!/usr/bin/env python3
"""Independent neural reference fixtures and optional live PyTorch cross-check.

The frozen baseline is NumPy float64 analytical math (binary32 inputs).
PyTorch is an independent second reference, never imported by NimML.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/neural_reference.json"
SEED = 4101529
LR = 0.03125


def pack(a):
    a = np.asarray(a)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite reference")
    return {"shape": list(a.shape), "data": a.ravel().tolist()}


def unpack(x):
    return np.array(x["data"], dtype=np.float64).reshape(x["shape"])


def quant(x, dtype):
    if dtype == "fp32":
        return x
    a = x.astype(np.float32)
    if dtype == "fp16":
        return a.astype(np.float16).astype(np.float64)
    if dtype == "bf16":
        bits = a.view(np.uint32)
        rnd = np.uint32(0x7fff) + ((bits >> 16) & 1)
        return ((bits + rnd) & np.uint32(0xffff0000)).view(np.float32).astype(np.float64)
    raise ValueError(dtype)


def activate(x, kind):
    if kind == "relu":
        return np.maximum(x, 0), (x > 0).astype(np.float64)
    if kind == "tanh":
        t = np.tanh(x)
        return t, 1 - t*t
    if kind == "gelu":
        erf = np.vectorize(math.erf, otypes=[float])(x/math.sqrt(2))
        return 0.5*x*(1+erf), 0.5*(1+erf)+x*np.exp(-x*x/2)/math.sqrt(2*math.pi)
    raise ValueError(kind)


def dense_ref(c, x, g, p):
    w1,b1,w2,b2 = p
    xq,w1q = quant(x,c["p1"]),quant(w1,c["p1"])
    z = xq @ w1q + b1
    a,deriv = activate(z,c["activation"])
    aq,w2q = quant(a,c["p2"]),quant(w2,c["p2"])
    y = aq @ w2q + b2
    dw2 = aq.T @ g
    db2 = g.sum(0) if not c["frozen_bias"] else np.zeros_like(b2)
    gz = (g @ w2q.T) * deriv
    dw1,db1 = xq.T @ gz,gz.sum(0)
    if c["tied"]:
        dw1 = dw2 = dw1+dw2
    grads = [dw1,db1,dw2,db2]
    return {"y":y,"dx":gz @ w1q.T,"grads":grads,
            "updated":[v-LR*dv for v,dv in zip(p,grads)]}


def norm_ref(c, x, g, p):
    gamma,beta = p
    xc = x-x.mean(-1,keepdims=True)
    inv = 1/np.sqrt((xc*xc).mean(-1,keepdims=True)+c["eps"])
    h = xc*inv
    dy = g*gamma
    dx = inv*(dy-dy.mean(-1,keepdims=True)-h*(dy*h).mean(-1,keepdims=True))
    axes = tuple(range(x.ndim-1))
    return {"y":h*gamma+beta,"dx":dx,"grads":[(g*h).sum(axes),g.sum(axes)]}


def attn_mask(t, causal, window):
    i,j = np.arange(t)[:,None],np.arange(t)[None,:]
    return (np.ones((t,t),dtype=bool) if not causal else
            ((j<=i) & ((i-j<window) if window else True)))


def attn_ref(c,x,g,p):
    b,t,d = x.shape
    h,kh = c["heads"],c["kv_heads"]
    dh,group = d//h,h//kh
    wq,bq,wk,bk,wv,bv,wo,bo = p
    q = (x@wq+bq).reshape(b,t,h,dh)
    k = (x@wk+bk).reshape(b,t,kh,dh)
    v = (x@wv+bv).reshape(b,t,kh,dh)
    dq,dk,dv = np.zeros_like(q),np.zeros_like(k),np.zeros_like(v)
    context = np.empty_like(q)
    probabilities = {}
    mask = attn_mask(t,c["causal"],c["window"])
    scale = 1/math.sqrt(dh)
    for i in range(h):
        j=i//group
        s=q[:,:,i] @ k[:,:,j].swapaxes(-1,-2) * scale
        s=np.where(mask,s,-np.inf)
        e=np.exp(s-s.max(-1,keepdims=True))
        a=e/e.sum(-1,keepdims=True)
        probabilities[i]=a
        context[:,:,i]=a @ v[:,:,j]
    flat=context.reshape(b,t,d)
    y=flat@wo+bo
    gc=(g@wo.T).reshape(b,t,h,dh)
    for i in range(h):
        j=i//group
        a=probabilities[i]
        ga=gc[:,:,i] @ v[:,:,j].swapaxes(-1,-2)
        ds=a*(ga-(ga*a).sum(-1,keepdims=True))*scale
        dq[:,:,i]=ds @ k[:,:,j]
        dk[:,:,j]+=ds.swapaxes(-1,-2) @ q[:,:,i]
        dv[:,:,j]+=a.swapaxes(-1,-2) @ gc[:,:,i]
    gx=np.zeros_like(x)
    grads=[]
    for z,w in [(dq.reshape(b,t,d),wq),(dk.reshape(b,t,kh*dh),wk),(dv.reshape(b,t,kh*dh),wv)]:
        gx+=z@w.T
        grads.extend([x.reshape(-1,d).T@z.reshape(-1,z.shape[-1]),z.sum((0,1))])
    grads.extend([flat.reshape(-1,d).T@g.reshape(-1,d),g.sum((0,1))])
    return {"y":y,"dx":gx,"grads":grads}


def pack_result(result):
    return {k:[pack(z) for z in v] if isinstance(v,list) else pack(v) for k,v in result.items()}


def make():
    rng=np.random.default_rng(SEED)
    def values(shape, den=64):
        # Exact dyadic binary32 input, with values away from reduced rounding ties.
        return (rng.integers(-23,24,size=shape)/den).astype(np.float64)
    cases=[]
    def add(c,x,g,p):
        ref={"dense":dense_ref,"layernorm":norm_ref,"attention":attn_ref}[c["kind"]]
        c.update(x=pack(x),gy=pack(g),params=[pack(z) for z in p],expected=pack_result(ref(c,x,g,p)))
        cases.append(c)
    for name,p1,p2,act,tied,frozen in [
        ("dense-fp32","fp32","fp32","gelu",False,False),
        ("dense-fp16","fp16","fp16","tanh",False,False),
        ("dense-bf16","bf16","bf16","relu",False,False),
        ("dense-tied-bf16","fp32","bf16","gelu",True,True),
        ("dense-tied-fp16","fp16","fp32","tanh",True,False),
    ]:
        w1=values((4,4),128)
        w2=w1.copy() if tied else values((4,4),128)
        add(dict(name=name,kind="dense",p1=p1,p2=p2,activation=act,tied=tied,frozen_bias=frozen,lr=LR),
            values((3,4)),values((3,4)),[w1,values((4,),128),w2,values((4,),128)])
    for name,x in [("norm-nonuniform",values((2,3,5))),("norm-constant",np.full((2,3,5),0.125))]:
        add(dict(name=name,kind="layernorm",eps=0.0001),x,values(x.shape),[1+values((5,)),values((5,))])
    for name,h,kh,causal,window in [("attention-mha",2,2,False,0),("attention-gqa-window",2,1,True,2)]:
        d=4; kw=kh*(d//h)
        p=[values((d,d),128),values((d,),128),values((d,kw),128),values((kw,),128),
           values((d,kw),128),values((kw,),128),values((d,d),128),values((d,),128)]
        add(dict(name=name,kind="attention",heads=h,kv_heads=kh,causal=causal,window=window),
            values((2,5,d)),values((2,5,d)),p)
    return {"schema":1,"seed":SEED,"reference":"NumPy float64 analytic, exact dyadic binary32 inputs",
            "contract":"mixed operand rounding with float32-gradient straight-through semantics; not native torch autocast",
            "cases":cases}


def torch_check(data, precision="fp64", observations=None):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    compute_dtype = {"fp64": torch.float64, "fp32": torch.float32}[precision]
    atol, rtol = (2e-9, 2e-8) if precision == "fp64" else (3e-5, 3e-5)
    rows = []
    total=0
    peak=0.0
    for c in data["cases"]:
        def leaf(z, tracked=True):
            return torch.tensor(unpack(z),dtype=compute_dtype,requires_grad=tracked)
        x=leaf(c["x"])
        g=leaf(c["gy"],False)
        p=[leaf(z) for z in c["params"]]
        if c["kind"]=="dense":
            if c["tied"]:
                p[2]=p[0]
            if c["frozen_bias"]:
                p[3].requires_grad_(False)
            def q(a,kind):
                if kind=="fp32": return a
                dtype={"fp16":torch.float16,"bf16":torch.bfloat16}[kind]
                rounded=a.float().to(dtype).to(a.dtype)
                # NimML stores rounded operands but propagates FP32 gradients.
                # This STE deliberately does not emulate torch's native autocast.
                return a+(rounded-a).detach()
            z=q(x,c["p1"]) @ q(p[0],c["p1"])+p[1]
            a={"gelu":F.gelu,"relu":F.relu,"tanh":torch.tanh}[c["activation"]](z)
            y=q(a,c["p2"]) @ q(p[2],c["p2"])+p[3]
        elif c["kind"]=="layernorm":
            y=F.layer_norm(x,(x.shape[-1],),p[0],p[1],c["eps"])
        else:
            b,t,d=x.shape
            h,kh=c["heads"],c["kv_heads"]
            dh=d//h
            def proj(w,bias,heads):
                return (x@w+bias).reshape(b,t,heads,dh).transpose(1,2)
            query=proj(p[0],p[1],h)
            key=proj(p[2],p[3],kh).repeat_interleave(h//kh,dim=1)
            value=proj(p[4],p[5],kh).repeat_interleave(h//kh,dim=1)
            mask=torch.tensor(attn_mask(t,c["causal"],c["window"]))
            ctx=F.scaled_dot_product_attention(query,key,value,attn_mask=mask,dropout_p=0.0)
            y=ctx.transpose(1,2).reshape(b,t,d)@p[6]+p[7]
        y.backward(g)
        actual={"y":y.detach().numpy(),"dx":x.grad.numpy(),
                "grads":[a.grad.numpy().copy() if a.grad is not None else np.zeros(a.shape) for a in p]}
        if c["kind"]=="dense":
            owners=list({id(a):a for a in p if a.requires_grad}.values())
            torch.optim.SGD(owners,lr=c["lr"]).step()
            actual["updated"]=[a.detach().numpy() for a in p]
        for name,val in actual.items():
            arrays=val if isinstance(val,list) else [val]
            refs=c["expected"][name] if isinstance(val,list) else [c["expected"][name]]
            for i,(a,r) in enumerate(zip(arrays,refs,strict=True)):
                b=unpack(r)
                np.testing.assert_allclose(a,b,rtol=rtol,atol=atol,err_msg=f'{c["name"]}/{name}')
                tensor = {"y": "output", "dx": "input_grad", "grads": f"param_grad{i}",
                          "updated": f"updated_param{i}"}[name]
                rows.extend((c["name"], tensor, n, float(v), float(ref))
                            for n,(v,ref) in enumerate(zip(a.ravel(),b.ravel(),strict=True)))
                total+=a.size
                peak=max(peak,float(np.max(np.abs(a-b))))
        print(f"PASS {c['name']}")
    if total != 960:
        raise ValueError(f"Unexpected reference coverage: {total}")
    if observations:
        path = Path(observations)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["case", "tensor", "index", "actual", "expected"])
            writer.writerows(rows)
    print(f"PyTorch {torch.__version__} CPU {precision}: {len(data['cases'])} cases, {total} values; max_abs_error={peak:.9g}")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--generate",action="store_true")
    parser.add_argument("--verify-torch",action="store_true")
    parser.add_argument("--torch-fp32", action="store_true", help="Run the same mathematical contract in FP32")
    parser.add_argument("--observations", type=Path, help="Record FP32 per-value output (requires --torch-fp32)")
    args=parser.parse_args()
    if args.observations and not args.torch_fp32:
        parser.error("--observations requires --torch-fp32")
    if args.generate:
        data=make()
        FIXTURE.write_text(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n")
    else:
        data=json.loads(FIXTURE.read_text())
    if args.verify_torch:
        torch_check(data)
    if args.torch_fp32:
        torch_check(data, "fp32", args.observations)

if __name__=="__main__":
    main()
