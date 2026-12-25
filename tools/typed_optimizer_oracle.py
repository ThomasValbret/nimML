"""Independent Decimal reference: exact hyperparameters, 75 digits, no Nim."""
import json
from decimal import Decimal as D, localcontext
from pathlib import Path
import sys

path = Path(__file__).resolve().parents[1] / "tests/fixtures/typed_optimizer.json"
def fixture():
    with localcontext() as ctx:
        ctx.prec = 75
        out = {}
        for kind in ("sgd", "adamw"):
            w, m, v = D("1.234567890123456"), D(0), D(0)
            rows = []
            for t, grad in enumerate(map(D, ["0.25", "-0.5", "0.125", "0.0078125", "-0.0625"]), 1):
                lr, wd, b1, b2, eps = map(D, ["0.03125", "0.0625", "0.75", "0.875", "0.0009765625"])
                if kind == "sgd":
                    m = D("0.5") * m + grad + wd*w
                    w -= lr*m
                else:
                    m = b1*m+(1-b1)*grad
                    v = b2*v+(1-b2)*grad*grad
                    w = w*(1-lr*wd)-lr*(m/(1-b1**t))/((v/(1-b2**t)).sqrt()+eps)
                rows.append(dict(grad=float(grad), weight=float(w), m=float(m), v=float(v)))
            out[kind] = rows
        return out
data = json.dumps(fixture(), indent=2) + "\n"
if "--write" in sys.argv:
    path.write_text(data)
elif path.read_text() != data:
    raise SystemExit("typed optimizer fixture drift")
