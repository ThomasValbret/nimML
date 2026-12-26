"""Small independent Decimal85 scalar reverse-mode reference and CPU PyTorch pairing.

The Decimal graph uses dense attention and scalar operations; it has no Nim
kernel, paging, manual VJP, or optimizer implementation in common.
"""
import argparse
import json
from decimal import Decimal as D, localcontext
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/typed_transformer.json"
GELU = D("0.7978845608028653558798921198687637369517172623298693")


class Tape:
    def __init__(self):
        self.nodes = []

    def node(self, value, parents=()):
        n = Node(self, D(value), parents)
        self.nodes.append(n)
        return n

    def backward(self, loss):
        loss.g = D(1)
        for n in reversed(self.nodes):
            for p, derivative in n.parents:
                p.g += n.g * derivative


class Node:
    def __init__(self, tape, value, parents):
        self.t, self.v, self.parents, self.g = tape, value, parents, D(0)

    def coerce(self, x):
        return x if isinstance(x, Node) else self.t.node(x)

    def __add__(self, other):
        y = self.coerce(other)
        return self.t.node(self.v+y.v, ((self,D(1)),(y,D(1))))

    __radd__ = __add__

    def __neg__(self):
        return self.t.node(-self.v, ((self,D(-1)),))

    def __sub__(self, other):
        return self + -self.coerce(other)

    def __rsub__(self, other):
        return self.coerce(other) + -self

    def __mul__(self, other):
        y = self.coerce(other)
        return self.t.node(self.v*y.v, ((self,y.v),(y,self.v)))

    __rmul__ = __mul__

    def __truediv__(self, other):
        y = self.coerce(other)
        return self.t.node(self.v/y.v, ((self,1/y.v),(y,-self.v/(y.v*y.v))))

    def sqrt(self):
        z=self.v.sqrt()
        return self.t.node(z, ((self,1/(2*z)),))

    def exp(self):
        z=self.v.exp()
        return self.t.node(z, ((self,z),))

    def ln(self):
        return self.t.node(self.v.ln(), ((self,1/self.v),))

    def tanh(self):
        e=(2*self.v).exp()
        z=(e-1)/(e+1)
        return self.t.node(z, ((self,1-z*z),))


def sincos(x):
    # Decimal series adequate for the tiny fixture positions; not the
    # implementation's float library or recurrence.
    s, c, st, ct = x, D(1), x, D(1)
    for k in range(1,100):
        st *= -x*x/D((2*k)*(2*k+1))
        ct *= -x*x/D((2*k-1)*(2*k))
        s += st; c += ct
    return s,c


def make_case(name, b, t, d, h, g, hidden, layers, tied, rope, window, activation):
    vocab=7
    params={}
    def param(key,shape,kind="w",trainable=True):
        if key not in params:
            size=1
            for z in shape:size*=z
            salt=len(params)+3
            if kind=="gamma":
                vals=[1+((i*3+salt)%7-3)/16 for i in range(size)]
            elif kind=="bias":
                vals=[((i*5+salt*3)%11-5)/64 for i in range(size)]
            else:
                vals=[((i*13+salt*7)%29-14)/32 for i in range(size)]
            params[key]={"shape":shape,"values":vals,"trainable":trainable}
        else:
            assert params[key]["shape"]==shape
        return key
    def norm(prefix, shared=None):
        return dict(gamma=param(shared or prefix+".gamma",[d],"gamma"),
                    beta=param(prefix+".beta",[d],"bias"))
    def aff(prefix, ni,no, bias=True,frozen=False):
        return dict(weight=param(prefix+".w",[ni,no]),
                    bias=param(prefix+".b",[no],"bias",not frozen) if bias else None)
    emb=param("emb",[vocab,d]); blocks=[]
    for i in range(layers):
        p=f"b{i}"
        blocks.append(dict(norm1=norm(p+".n1", "b0.n1.gamma" if i else None),
            norm2=norm(p+".n2"),q=aff(p+".q",d,d,frozen=i==1),
            k=aff(p+".k",d,g*(d//h),bias=False),v=aff(p+".v",d,g*(d//h)),
            outProj=aff(p+".o",d,d),ffIn=aff(p+".up",d,hidden),
            ffOut=aff(p+".down",hidden,d)))
    final=norm("final")
    head=dict(weight=emb,bias=param("head.b",[vocab],"bias")) if tied else aff("head",d,vocab)
    return dict(name=name,b=b,t=t,vocab=vocab,config=dict(d=d,heads=h,kvHeads=g,hidden=hidden,
        causal=True,window=window,epsilon=0.0009765625,ropeBase=rope,activation=activation),
        params=params,blocks=blocks,embedding=emb,finalNorm=final,head=head,tied=tied,
        ids=[(i*5+i//2+1)%vocab for i in range(b*t)],
        labels=[(i*3+2)%vocab for i in range(b*t)],
        x=[((i*5+7)%23-11)/16 for i in range(b*t*d)],
        dy=[((i*11+3)%19-9)/16 for i in range(b*t*d)])


def dec(v):
    return D.from_float(float(v))


def scalar_reference(c, stack=False, trace=None):
    with localcontext() as ctx:
        ctx.prec=85
        tape=Tape()
        cfg=c["config"]; b,t,d,h,g=c["b"],c["t"],cfg["d"],cfg["heads"],cfg["kvHeads"]
        dh=d//h; v=c["vocab"]
        params={k:[tape.node(dec(x)) for x in p["values"]] for k,p in c["params"].items()}
        affine_nodes={}
        def dense(x,s,transpose=False):
            w=params[s["weight"]]; sh=c["params"][s["weight"]]["shape"]
            ni,no=(sh[1],sh[0]) if transpose else sh
            bias=params[s["bias"]] if s["bias"] else [D(0)]*no
            y=[[sum(row[i]*w[j*ni+i if transpose else i*no+j] for i in range(ni))+bias[j]
                for j in range(no)] for row in x]
            if trace is not None and s["bias"]:
                # Flatten now: RoPE mutates the row containers, not the
                # pre-RoPE nodes whose adjoints correspond to the bias.
                affine_nodes.setdefault(s["bias"],[]).append([z for row in y for z in row])
            return y
        def norm(x,s):
            gamma,beta=params[s["gamma"]],params[s["beta"]]
            result=[]
            for row in x:
                mu=sum(row)/d
                centered=[z-mu for z in row]
                std=(sum(z*z for z in centered)/d+dec(cfg["epsilon"])).sqrt()
                result.append([z/std*ga+be for z,ga,be in zip(centered,gamma,beta)])
            return result
        def rot(x,heads):
            if not cfg["ropeBase"]:return x
            for i,row in enumerate(x):
                for pair in range(dh//2):
                    angle=D(i%t)*(D(cfg["ropeBase"])**(-D(2*pair)/dh))
                    sn,cs=sincos(angle)
                    for head in range(heads):
                        k=head*dh+2*pair
                        a,z=row[k],row[k+1]
                        row[k],row[k+1]=a*cs-z*sn,a*sn+z*cs
            return x
        def attention(x,s):
            q=rot(dense(x,s["q"]),h); k=rot(dense(x,s["k"]),g); value=dense(x,s["v"])
            y=[]
            for bi in range(b):
                for i in range(t):
                    row=[]
                    for hi in range(h):
                        kh=hi//(h//g)
                        js=[j for j in range(t) if j<=i and (not cfg["window"] or j>i-cfg["window"])]
                        scores=[sum(q[bi*t+i][hi*dh+z]*k[bi*t+j][kh*dh+z] for z in range(dh))/D(dh).sqrt()
                                for j in js]
                        peak=max(s.v for s in scores)
                        ex=[(s-peak).exp() for s in scores]
                        den=sum(ex)
                        for z in range(dh):
                            row.append(sum(p*value[bi*t+j][kh*dh+z] for p,j in zip(ex,js))/den)
                    y.append(row)
            return dense(y,s["outProj"])
        def add(a,z):
            return [[u+w for u,w in zip(x,y)] for x,y in zip(a,z)]
        def activate(x):
            if cfg["activation"]=="relu":
                return [[z if z.v>0 else tape.node(0) for z in row] for row in x]
            return [[z*D("0.5")*(1+(GELU*(z+D("0.044715")*z*z*z)).tanh()) for z in row] for row in x]
        def body(x):
            for s in c["blocks"]:
                x=add(x,attention(norm(x,s["norm1"]),s))
                x=add(x,dense(activate(dense(norm(x,s["norm2"]),s["ffIn"])),s["ffOut"]))
            return x
        if stack:
            leaves=[tape.node(dec(x)) for x in c["x"]]
            out=body([leaves[i*d:(i+1)*d] for i in range(b*t)])
            flat=[z for row in out for z in row]
            loss=sum(z*dec(gy) for z,gy in zip(flat,c["dy"]))
        else:
            emb=params[c["embedding"]]
            out=dense(norm(body([emb[i*d:(i+1)*d] for i in c["ids"]]),c["finalNorm"]),c["head"],c["tied"])
            flat=[z for row in out for z in row]
            loss=tape.node(0)
            for row,label in zip(out,c["labels"]):
                peak=max(z.v for z in row)
                loss += sum((z-peak).exp() for z in row).ln()+peak-row[label]
        tape.backward(loss)
        if trace is not None:
            trace.update(affines={k:[[str(z.g) for z in nodes] for nodes in uses]
                                  for k,uses in affine_nodes.items()},
                         output=[str(z.v) for z in flat])
        r=dict(output=[float(z.v) for z in flat],loss=float(loss.v),
               grads={k:[float(z.g) for z in p] for k,p in params.items() if c["params"][k]["trainable"]})
        if stack:r["dx"]=[float(z.g) for z in leaves]
        return r


def fixture():
    cases=[make_case("gqa_tied_rope_window",2,3,4,2,1,5,2,True,10000.0,2,"gelu"),
           make_case("mha_untied_relu",1,4,4,2,2,6,1,False,0.0,0,"relu"),
           make_case("gqa_multi_pair_rope",1,5,16,4,2,9,1,False,10000.0,0,"gelu")]
    for c in cases:
        c["oracle"]=scalar_reference(c)
        c["stackOracle"]=scalar_reference(c,stack=True)
    return cases


def torch_reference(c, dt):
    import torch
    import torch.nn.functional as F
    b,t=c["b"],c["t"]; cfg=c["config"];d,h,g=cfg["d"],cfg["heads"],cfg["kvHeads"];dh=d//h
    p={key:torch.tensor(spec["values"],dtype=dt).reshape(spec["shape"]).requires_grad_(spec["trainable"])
       for key,spec in c["params"].items()}
    def affine(x,s,transpose=False):
        y=x@(p[s["weight"]].T if transpose else p[s["weight"]])
        return y+p[s["bias"]] if s["bias"] else y
    def norm(x,s):
        return F.layer_norm(x,(d,),p[s["gamma"]],p[s["beta"]],cfg["epsilon"])
    def rot(x,heads):
        x=x.reshape(b,t,heads,dh).transpose(1,2)
        if cfg["ropeBase"]:
            angles=torch.arange(t,dtype=dt)[:,None]*cfg["ropeBase"]**(-torch.arange(0,dh,2,dtype=dt)/dh)[None,:]
            co,si=angles.cos()[None,None],angles.sin()[None,None]
            a,z=x[...,0::2],x[...,1::2]
            x=torch.stack((co*a-si*z,si*a+co*z),dim=-1).flatten(-2)
        return x
    mask=torch.tensor([[j<=i and (not cfg["window"] or j>i-cfg["window"]) for j in range(t)] for i in range(t)])
    x=p[c["embedding"]][torch.tensor(c["ids"]).reshape(b,t)]
    for s in c["blocks"]:
        a=norm(x,s["norm1"])
        q=rot(affine(a,s["q"]),h);k=rot(affine(a,s["k"]),g).repeat_interleave(h//g,dim=1)
        v=affine(a,s["v"]).reshape(b,t,g,dh).transpose(1,2).repeat_interleave(h//g,dim=1)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            z=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.0)
        x=x+affine(z.transpose(1,2).reshape(b,t,d),s["outProj"])
        a=affine(norm(x,s["norm2"]),s["ffIn"])
        x=x+affine(F.gelu(a,approximate="tanh") if cfg["activation"]=="gelu" else F.relu(a),s["ffOut"])
    logits=affine(norm(x,c["finalNorm"]),c["head"],c["tied"])
    loss=F.cross_entropy(logits.reshape(-1,c["vocab"]),torch.tensor(c["labels"]),reduction="sum")
    loss.backward()
    return dict(output=logits.detach().flatten().tolist(),loss=loss.item(),
        grads={k:z.grad.detach().flatten().tolist() for k,z in p.items() if z.requires_grad})


def compare(cases,observations,path):
    import torch
    torch.set_num_threads(1)
    keyed={(o["name"],o["dtype"]):o for o in observations}
    assert len(keyed)==len(observations)==2*len(cases), "missing or duplicate observations"
    assert set(keyed)=={(c["name"],dt) for c in cases for dt in ("f32","f64")}
    report=[]
    for c in cases:
        ref=c["oracle"]
        for dtype,dt,tol in (("f32",torch.float32,8e-5),("f64",torch.float64,2e-10)):
            nim=keyed[c["name"],dtype]; py=torch_reference(c,dt)
            quantities=[("logits",ref["output"],nim["output"],py["output"]),
                        ("loss",[ref["loss"]],[nim["loss"]],[py["loss"]])]
            assert set(nim["grads"])==set(ref["grads"])==set(py["grads"])
            quantities += [(k,a,nim["grads"][k],py["grads"][k]) for k,a in ref["grads"].items()]
            for k,expected,a,b in quantities:
                assert len(a)==len(b)==len(expected)
                row=dict(case=c["name"],dtype=dtype,quantity=k,values=len(a))
                for label,actual in (("nim",a),("torch",b)):
                    errors=[abs(i-j) for i,j in zip(actual,expected)]
                    assert all(e<=tol*max(1,abs(j)) for e,j in zip(errors,expected)),(row,label,max(errors))
                    row[label+"_max_abs"]=max(errors)
                    row[label+"_mean_abs"]=sum(errors)/len(errors)
                report.append(row)
    Path(path).write_text(json.dumps(dict(torch=torch.__version__,rows=report),indent=2)+"\n")
    print("Typed Transformer PyTorch/Decimal paired:",len(report),"quantities")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true");p.add_argument("--nim");p.add_argument("--output")
    a=p.parse_args()
    cases=fixture()
    if a.write:FIXTURE.write_text(json.dumps(cases,separators=(",",":"))+"\n")
    else:assert json.loads(FIXTURE.read_text())==cases,"fixture drift"
    if a.nim:compare(cases,json.loads(Path(a.nim).read_text()),a.output)
    print("Decimal85 Transformer fixture verified:",len(cases),"cases")
