"""Reject malformed measurements before aggregation."""
import copy
import unittest
from bench_decoder_latency import (
    STEPS,WARMUP,REPEATS,ROUNDS,LABELS,distribution,validate_phase,paired_ratios,order,compare,
)


def phase(profiled=False):
    rows=[]
    repeats=1 if profiled else REPEATS
    for i in range(repeats):
        for j in range(-1,STEPS):
            row=dict(phase="prefill" if j==-1 else "greedy_decode",trial=i,step=j,
                     prefix_tokens=16+max(0,j),wall_ns=100+i+j)
            if profiled:
                row.update(native_creates=1,reuses=2,profile={
                    "uploads":{"commands":0},"downloads":{"bytes":8,"commands":2},
                    "kernels":{"commands":5},"allocations":3})
            rows.append(row)
    return dict(profiled=profiled,warmup=WARMUP,repeats=repeats,samples=rows)


class BenchmarkContracts(unittest.TestCase):
    def test_distribution(self):
        self.assertEqual(distribution([9,1,7,3,5]),{
            "n":5,"median_ns":5,"p90_ns":9,"min_ns":1,"max_ns":9})
        for bad in ([],[0],[1,-1],[True],[1.5]):
            with self.assertRaises(AssertionError):
                distribution(bad)

    def test_complete_scopes(self):
        validate_phase(phase(),16,REPEATS,False)
        validate_phase(phase(True),16,1,True)

    def test_bad_scopes(self):
        for mutation in (
            lambda p: p["samples"].pop(),
            lambda p: p["samples"].append(copy.deepcopy(p["samples"][0])),
            lambda p: p["samples"][1].update(prefix_tokens=99),
            lambda p: p["samples"][0].update(wall_ns=0),
            lambda p: p["samples"][0].update(profile={}),
            lambda p: p.update(warmup=0),
        ):
            p=phase()
            mutation(p)
            with self.assertRaises(AssertionError):
                validate_phase(p,16,REPEATS,False)

    def test_invalid_profile(self):
        for mutation in (
            lambda r: r["profile"]["uploads"].update(commands=1),
            lambda r: r["profile"]["downloads"].update(bytes=7),
            lambda r: r["profile"].update(allocations=4),
        ):
            p=phase(True)
            mutation(p["samples"][0])
            with self.assertRaises(AssertionError):
                validate_phase(p,16,1,True)

    def test_order_and_paired(self):
        for case in range(4):
            orders=[order(r,case) for r in range(ROUNDS)]
            self.assertEqual(len(set(tuple(x) for x in orders)),ROUNDS)
            for x in orders: self.assertEqual(sorted(x),sorted(LABELS))
        samples={"a":[],"b":[]}
        for r in range(ROUNDS):
            for row in phase()["samples"]:
                samples["a"].append(dict(row,round=r,wall_ns=200))
                samples["b"].append(dict(row,round=r,wall_ns=100))
        result=paired_ratios(samples,"a","b")
        self.assertEqual(result["prefill"]["median_speedup"],2)
        self.assertEqual(result["greedy_decode"]["round_speedup_ratios"],[2]*ROUNDS)
        samples["a"].pop()
        with self.assertRaises(AssertionError):
            paired_ratios(samples,"a","b")

    def test_reference_contract(self):
        import torch
        a={"prefill":torch.tensor([0.0,1.0]),"token_0":torch.tensor([2.0])}
        compare(a,a,exact=True)
        b={**a,"prefill":torch.tensor([-0.0,1.0])}
        compare(a,b)
        with self.assertRaises(AssertionError): compare(a,b,exact=True)
        with self.assertRaises(AssertionError): compare(a,{**a,"token_0":torch.tensor([3.0])})
        with self.assertRaises(AssertionError): compare(a,{**a,"prefill":torch.tensor([0.0,float("nan")])})
        with self.assertRaises(AssertionError): compare(a,{"prefill":a["prefill"]})


if __name__=="__main__":
    unittest.main()
