#!/usr/bin/env python3
"""Independent Decimal analytical derivatives and finite differences.
Optional pinned PyTorch FP64 cross-check (existing neural reference CI).
No external dependency for generating/verifying the immutable fixture.
"""
import argparse
import json
from decimal import Decimal as D, localcontext
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/autograd64.json"

def case(m, k, n):
    def vals(count, salt):
        return [((i*37+salt)%89-44)/97 + (i%7-3)*1e-11 for i in range(count)]
    x, w, b = vals(m*k, 3), vals(k*n, 17), vals(n, 29)
    def reference(xs, ws, bs):
        z = [sum(xs[i*k+p]*ws[p*n+j] for p in range(k))+bs[j]
             for i in range(m) for j in range(n)]
        e = [v.exp() for v in z]
        t = [(v*v-1)/(v*v+1) for v in e]
        loss = sum((v+1).ln()+h*h+zz/D(8) for v,h,zz in zip(e,t,z))
        dz = [v/(v+1)+2*h*(1-h*h)+D(1)/8 for v,h in zip(e,t)]
        dx = [sum(dz[i*n+j]*ws[p*n+j] for j in range(n))
              for i in range(m) for p in range(k)]
        dw = [sum(xs[i*k+p]*dz[i*n+j] for i in range(m))
              for p in range(k) for j in range(n)]
        db = [sum(dz[i*n+j] for i in range(m)) for j in range(n)]
        return loss, dx, dw, db
    with localcontext() as ctx:
        ctx.prec = 75
        args = [[D.from_float(v) for v in a] for a in (x,w,b)]
        loss, dx, dw, db = reference(*args)
        # Numerical gradient independently checked for edges and interior of
        # each parameter using 75-digit arithmetic and central differences.
        for arr, grad in zip(args,(dx,dw,db)):
            step = D("1e-24")
            for idx in {0,len(arr)//2,len(arr)-1}:
                orig=arr[idx]
                arr[idx]=orig+step
                hi=reference(*args)[0]
                arr[idx]=orig-step
                lo=reference(*args)[0]
                arr[idx]=orig
                assert abs((hi-lo)/(2*step)-grad[idx]) < D("1e-45")
        return {"m":m,"k":k,"n":n,"x":x,"w":w,"b":b,"loss":float(loss),
                "dx":list(map(float,dx)),"dw":list(map(float,dw)),"db":list(map(float,db))}

def fixture():
    return {"schema":1,"oracle":"Decimal 75 digits, analytical + central difference",
            "cases":[case(3,4,5),case(9,17,19)]}

def torch_check(data):
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    total=0
    peak=0.
    for c in data["cases"]:
        def tensor(name,shape):
            return torch.tensor(c[name],dtype=torch.float64).reshape(shape).requires_grad_()
        m,k,n=c["m"],c["k"],c["n"]
        x,w,b=tensor("x",(m,k)),tensor("w",(k,n)),tensor("b",(1,n))
        z=x@w+b
        h=z.tanh()
        loss=(z.exp()+1).log().sum()+(h*h).sum()+(z/8).sum()
        loss.backward()
        for actual,want in [(loss,[c["loss"]]),(x.grad,c["dx"]),(w.grad,c["dw"]),(b.grad,c["db"])]:
            for a,r in zip(actual.detach().flatten().tolist(),want,strict=True):
                assert abs(a-r)<=5e-13*max(1.,abs(r)), (a,r)
                peak=max(peak,abs(a-r))
                total+=1
    print(f"PASS PyTorch {torch.__version__} FP64: {total} values; max_abs={peak:.12g}")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    p.add_argument("--verify-torch",action="store_true")
    a=p.parse_args()
    data=fixture()
    serialized=json.dumps(data,indent=2,allow_nan=False)+"\n"
    if a.write: FIXTURE.write_text(serialized)
    else: assert FIXTURE.read_text()==serialized
    print("PASS independent Decimal 75-digit fixture and finite differences")
    if a.verify_torch: torch_check(data)

if __name__=="__main__": main()
