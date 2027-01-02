"""Reject malformed measurements before aggregation."""
import copy
import unittest
from pathlib import Path
from types import SimpleNamespace
from bench_decoder_latency import (
    STEPS,WARMUP,REPEATS,ROUNDS,LABELS,COMMITS,LOT110_COMMIT,LOT111_COMMIT,LOT112_COMMIT,LOT113_COMMIT,LOT114_COMMIT,LOT115_COMMIT,LOT116_COMMIT,LOT117_COMMIT,LOT118_COMMIT,LOT119_COMMIT,distribution,validate_phase,paired_ratios,order,compare,engine_selection,
    benchmark_cases,validate_prefill_score_profiles,validate_gemm8_profiles,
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

    def test_candidate_selection(self):
        args=SimpleNamespace(candidate=Path("candidate"),lot108=Path("108"),
                             lot106=None,lot107=None)
        commit="b"*40
        commits,workers,participants,pairs=engine_selection(args,commit)
        self.assertEqual(commits,{"108":COMMITS["108"],"candidate":commit})
        self.assertEqual(set(workers),set(commits))
        self.assertEqual(pairs,[("108","candidate")])
        self.assertEqual(len(participants),5)
        for i in range(ROUNDS):
            self.assertEqual(sorted(order(i,0,participants)),sorted(participants))
        with self.assertRaises(AssertionError):
            engine_selection(args,COMMITS["108"])
        with self.assertRaises(AssertionError):
            engine_selection(args,"not-a-commit")
        args.lot106=Path("106")
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)
        args.candidate=None
        args.lot107=Path("107")
        self.assertEqual(engine_selection(args,commit)[0],COMMITS)
        self.assertEqual(engine_selection(args,commit)[2],LABELS)

    def test_lot110_candidate_selection(self):
        args=SimpleNamespace(candidate=Path("candidate"),lot108=None,
                             lot110=Path("110"),lot106=None,lot107=None)
        commit="b"*40
        commits,workers,participants,pairs=engine_selection(args,commit)
        self.assertEqual(commits,{"110":LOT110_COMMIT,"candidate":commit})
        self.assertEqual(set(workers),set(commits))
        self.assertEqual(pairs,[("110","candidate")])
        self.assertEqual(participants,["110-off","candidate-off","torch","candidate-on","110-on"])
        with self.assertRaises(AssertionError):
            engine_selection(args,LOT110_COMMIT)
        args.lot108=Path("108")
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)
        args.lot108=None
        args.candidate=None
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)

    def test_lot111_candidate_selection(self):
        args=SimpleNamespace(candidate=Path("candidate"),lot108=None,
                             lot110=None,lot111=Path("111"),lot106=None,lot107=None)
        commit="b"*40
        commits,workers,participants,pairs=engine_selection(args,commit)
        self.assertEqual(commits,{"111":LOT111_COMMIT,"candidate":commit})
        self.assertEqual(set(workers),set(commits))
        self.assertEqual(pairs,[("111","candidate")])
        self.assertEqual(participants,["111-off","candidate-off","torch","candidate-on","111-on"])
        with self.assertRaises(AssertionError):
            engine_selection(args,LOT111_COMMIT)
        args.lot110=Path("110")
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)
        args.lot110=None
        args.candidate=None
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)

    def test_lot112_candidate_selection(self):
        args=SimpleNamespace(candidate=Path("candidate"),lot108=None,
                             lot110=None,lot111=None,lot112=Path("112"),lot106=None,lot107=None)
        commit="b"*40
        commits,workers,participants,pairs=engine_selection(args,commit)
        self.assertEqual(commits,{"112":LOT112_COMMIT,"candidate":commit})
        self.assertEqual(set(workers),set(commits))
        self.assertEqual(pairs,[("112","candidate")])
        self.assertEqual(participants,["112-off","candidate-off","torch","candidate-on","112-on"])
        with self.assertRaises(AssertionError):
            engine_selection(args,LOT112_COMMIT)
        args.lot111=Path("111")
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)
        args.lot111=None
        args.candidate=None
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)

    def test_lot113_candidate_selection(self):
        args=SimpleNamespace(candidate=Path("candidate"),lot108=None,
                             lot110=None,lot111=None,lot112=None,lot113=Path("113"),
                             lot106=None,lot107=None)
        commit="b"*40
        commits,workers,participants,pairs=engine_selection(args,commit)
        self.assertEqual(commits,{"113":LOT113_COMMIT,"candidate":commit})
        self.assertEqual(set(workers),set(commits))
        self.assertEqual(pairs,[("113","candidate")])
        self.assertEqual(participants,["113-off","candidate-off","torch","candidate-on","113-on"])
        with self.assertRaises(AssertionError):
            engine_selection(args,LOT113_COMMIT)
        args.lot112=Path("112")
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)
        args.lot112=None
        args.candidate=None
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)

    def test_lot114_candidate_selection(self):
        args=SimpleNamespace(candidate=Path("candidate"),lot108=None,
                             lot110=None,lot111=None,lot112=None,lot113=None,
                             lot114=Path("114"),lot106=None,lot107=None)
        commit="b"*40
        commits,workers,participants,pairs=engine_selection(args,commit)
        self.assertEqual(commits,{"114":LOT114_COMMIT,"candidate":commit})
        self.assertEqual(set(workers),set(commits))
        self.assertEqual(pairs,[("114","candidate")])
        self.assertEqual(participants,["114-off","candidate-off","torch","candidate-on","114-on"])
        with self.assertRaises(AssertionError):
            engine_selection(args,LOT114_COMMIT)
        args.lot113=Path("113")
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)
        args.lot113=None
        args.candidate=None
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)

    def test_lot115_candidate_selection(self):
        args=SimpleNamespace(candidate=Path("candidate"),lot108=None,
                             lot110=None,lot111=None,lot112=None,lot113=None,
                             lot114=None,lot115=Path("115"),lot106=None,lot107=None)
        commit="b"*40
        commits,workers,participants,pairs=engine_selection(args,commit)
        self.assertEqual(commits,{"115":LOT115_COMMIT,"candidate":commit})
        self.assertEqual(set(workers),set(commits))
        self.assertEqual(pairs,[("115","candidate")])
        self.assertEqual(participants,["115-off","candidate-off","torch","candidate-on","115-on"])
        with self.assertRaises(AssertionError):
            engine_selection(args,LOT115_COMMIT)
        args.lot114=Path("114")
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)
        args.lot114=None
        args.candidate=None
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)

    def test_lot116_candidate_selection(self):
        args=SimpleNamespace(candidate=Path("candidate"),lot108=None,
                             lot110=None,lot111=None,lot112=None,lot113=None,
                             lot114=None,lot115=None,lot116=Path("116"),
                             lot106=None,lot107=None)
        commit="b"*40
        commits,workers,participants,pairs=engine_selection(args,commit)
        self.assertEqual(commits,{"116":LOT116_COMMIT,"candidate":commit})
        self.assertEqual(set(workers),set(commits))
        self.assertEqual(pairs,[("116","candidate")])
        self.assertEqual(participants,["116-off","candidate-off","torch","candidate-on","116-on"])
        with self.assertRaises(AssertionError):
            engine_selection(args,LOT116_COMMIT)
        args.lot115=Path("115")
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)
        args.lot115=None
        args.candidate=None
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)

    def test_lot117_candidate_selection(self):
        args=SimpleNamespace(candidate=Path("candidate"),lot108=None,
                             lot110=None,lot111=None,lot112=None,lot113=None,
                             lot114=None,lot115=None,lot116=None,lot117=Path("117"),
                             lot106=None,lot107=None)
        commit="b"*40
        commits,workers,participants,pairs=engine_selection(args,commit)
        self.assertEqual(commits,{"117":LOT117_COMMIT,"candidate":commit})
        self.assertEqual(set(workers),set(commits))
        self.assertEqual(pairs,[("117","candidate")])
        self.assertEqual(participants,["117-off","candidate-off","torch","candidate-on","117-on"])
        with self.assertRaises(AssertionError):
            engine_selection(args,LOT117_COMMIT)
        args.lot116=Path("116")
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)
        args.lot116=None
        args.candidate=None
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)

    def test_long_prefill_and_profile_deltas(self):
        normal, n = benchmark_cases(False)
        long, m = benchmark_cases(True)
        self.assertEqual((len(normal),n,len(long),m),(4,256,6,1024))
        self.assertEqual(long[:4],normal)
        self.assertEqual({x[3] for x in long[4:]},{256,512})
        self.assertTrue(all(x[3]+STEPS<=m for x in long))
        geometry = {"num_hidden_layers":2,"num_attention_heads":4,"hidden_size":128}
        before = phase(True)["samples"]
        # Construct independent receipts; exact deltas required, not just
        # lower counts. Decode and all readbacks must remain unchanged.
        for row in before:
            row["profile"].update(allocatedBytes=4096,allocations=20)
            row["profile"]["kernels"]["commands"]=30
        after=copy.deepcopy(before)
        after[0]["profile"]["kernels"]["commands"]-=2
        after[0]["profile"]["allocations"]-=2
        after[0]["profile"]["allocatedBytes"]-=2*8*1*4*16
        diagnostics={}
        for mode in ("off","on"):
            diagnostics[f"117-{mode}"]=copy.deepcopy(before)
            diagnostics[f"candidate-{mode}"]=copy.deepcopy(after)
        rows=validate_prefill_score_profiles(diagnostics,geometry,1,16)
        self.assertEqual(len(rows),2*(STEPS+1))
        self.assertEqual(rows[0]["allocated_bytes_saved"],1024)
        self.assertTrue(all(x["kernels_saved"]==0 for x in rows if x["phase"]!="prefill"))
        diagnostics["candidate-on"][1]["profile"]["allocations"]-=1
        with self.assertRaises(AssertionError):
            validate_prefill_score_profiles(diagnostics,geometry,1,16)

    def test_lot118_candidate_selection(self):
        args=SimpleNamespace(candidate=Path("candidate"),lot108=None,
                             lot110=None,lot111=None,lot112=None,lot113=None,
                             lot114=None,lot115=None,lot116=None,lot117=None,
                             lot118=Path("118"),lot106=None,lot107=None)
        commit="b"*40
        commits,workers,participants,pairs=engine_selection(args,commit)
        self.assertEqual(commits,{"118":LOT118_COMMIT,"candidate":commit})
        self.assertEqual(set(workers),set(commits))
        self.assertEqual(pairs,[("118","candidate")])
        self.assertEqual(participants,["118-off","candidate-off","torch","candidate-on","118-on"])
        with self.assertRaises(AssertionError):
            engine_selection(args,LOT118_COMMIT)
        args.lot117=Path("117")
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)
        args.lot117=None
        args.candidate=None
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)

    def test_gemm8_profile_parity(self):
        rows=phase(True)["samples"]
        for row in rows:
            row["profile"].update(allocatedBytes=4096,allocations=20)
            row["profile"]["kernels"]["commands"]=30
        diagnostics={}
        for mode in ("off","on"):
            for name in ("118","candidate"):
                diagnostics[f"{name}-{mode}"]=copy.deepcopy(rows)
        result=validate_gemm8_profiles(diagnostics)
        self.assertEqual(len(result),2*(STEPS+1))
        self.assertTrue(all(x["allocated_bytes"]==4096 for x in result))
        diagnostics["candidate-off"][0]["profile"]["allocatedBytes"]+=4
        with self.assertRaises(AssertionError):
            validate_gemm8_profiles(diagnostics)

    def test_lot119_candidate_selection(self):
        args=SimpleNamespace(candidate=Path("candidate"),lot108=None,
                             lot110=None,lot111=None,lot112=None,lot113=None,
                             lot114=None,lot115=None,lot116=None,lot117=None,
                             lot118=None,lot119=Path("119"),lot106=None,lot107=None)
        commit="b"*40
        commits,workers,participants,pairs=engine_selection(args,commit)
        self.assertEqual(commits,{"119":LOT119_COMMIT,"candidate":commit})
        self.assertEqual(set(workers),set(commits))
        self.assertEqual(pairs,[("119","candidate")])
        self.assertEqual(participants,["119-off","candidate-off","torch","candidate-on","119-on"])
        with self.assertRaises(AssertionError):
            engine_selection(args,LOT119_COMMIT)
        args.lot118=Path("118")
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)
        args.lot118=None
        args.candidate=None
        with self.assertRaises(AssertionError):
            engine_selection(args,commit)

    def test_vector_attention_profile_parity(self):
        rows=phase(True)["samples"]
        for row in rows:
            row["profile"].update(allocatedBytes=4096,allocations=20)
            row["profile"]["kernels"]["commands"]=30
        diagnostics={}
        for mode in ("off","on"):
            for name in ("119","candidate"):
                diagnostics[f"{name}-{mode}"]=copy.deepcopy(rows)
        result=validate_gemm8_profiles(diagnostics,"119")
        self.assertEqual(len(result),2*(STEPS+1))
        self.assertTrue(all(x["allocated_bytes"]==4096 for x in result))
        diagnostics["candidate-off"][0]["profile"]["downloads"]["commands"]+=1
        with self.assertRaises(AssertionError):
            validate_gemm8_profiles(diagnostics,"119")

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
