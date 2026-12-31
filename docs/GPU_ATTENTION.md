# Resident scaled dot-product attention — lot 103

Optional Linux OpenCL FP32 projected attention for Q [B,Hq,Tq,D] and
K/V [B,Hkv,Tk,D]. Hq and Hkv are positive, Hq is divisible by Hkv,
D is positive, K and V shapes must match. Multi-head (equal head
counts), grouped-query and multi-query attention share one primitive.
The output has Q's shape. Inputs are already projected and arranged;
this is not a projection layer or a complete Transformer.

```nim
import nimml
import nimml/gpu

let ctx = newOpenClContext()
let q = toDevice(ctx, ones([1, 4, 3, 32]))
let k = toDevice(ctx, ones([1, 2, 8, 32]))
let v = toDevice(ctx, ones([1, 2, 8, 32]))
let y = scaledDotProductAttention(q, k, v, causal=true, queryOffset=5)
let g = toDevice(ctx, ones([1, 4, 3, 32]))
let grad = scaledDotProductAttentionBackward(q, k, v, g,
  causal=true, queryOffset=5)
# Independent grad.query, grad.key and grad.value.
close(grad)
close(g)
close(y)
close(v)
close(k)
close(q)
close(ctx)
```

Noncausal attention permits rectangular Tq/Tk and requires queryOffset=0.
Causal attention sees keys j <= queryOffset+t for query t, with
0 <= queryOffset <= Tk and Tq <= Tk-queryOffset. No arbitrary masks,
padding mask, all-masked rows, dropout, additive bias or separate value
width in this version. Empty leading batches and empty query rows are
accepted; a nonempty query axis requires a nonempty key axis. Empty
queries produce zero K/V gradients, even when reused buffers contain
old values. Backward recomputes from unchanged projected Q/K/V with the
same causal arguments and returns sums over all contributing heads and
queries, without implicit averaging. For aliased Q/K/V the three
adjoints remain separate; the caller sums them as appropriate.

## Computation and memory

Scores use ordered FP32 dot products of Q scaled by 1/sqrt(D) and K.
A per-query row maximum and reciprocal shifted exponential sum implement
stable softmax. No unshifted exponentiation. The forward recomputes
scores while accumulating weighted values. Backward recomputes row
statistics, then a softmax VJP scalar delta and dQ, then gathers
contributions to each K/V row across grouped heads. Each writer owns
a whole output row; no floating atomics, no quadratic score/probability
buffer and no persistent mutable forward cache.

With R=B*Hq*Tq query rows, scratch is exactly 2*R FP32 values in
forward and 3*R in backward (besides the independently owned result
buffers and finite-check partials). Storage scales linearly with
sequence length; compute is still quadratic in token pairs, times D.
The direct ordered row kernels are correctness-first, not a tiled
FlashAttention implementation. Recomputation and serial row work
can be expensive; no latency or GPU throughput claim.

All operands must be live, share a context and be finite, including
masked entries. Computed nonfinite visible scores, nonfinite output or
gradients are rejected. Extreme representable FP32 inputs can still
overflow intermediate dot products; this is not an unlimited-range
algorithm. Underflowed probabilities are treated as zero. The native
calls stage all outputs and scratch, and clean everything on failure;
Nim validates outputs before publication. No caller buffer is mutated.
Only scalar finite flags cross the host boundary. Optional exact-size
buffer reuse is compatible, with fully overwritten outputs. No change
to existing Model, fit, autograd, optimizer or checkpoint interfaces.

## Qualification

The non-computing native mock exercises each output/scratch allocation,
invalid geometry, context, distinct output pointers, kernel creation,
argument/dispatch failure (including the last backward kernel and the
second empty-query zeroing command), and close with live ownership.
ASan/UBSan and leak detection are enabled.

Actual OpenCL release and checked suites compare independent FP64
forward and scatter VJP, central finite differences, MHA/GQA/MQA,
rectangular and offset causal geometry, fully masked future keys,
cache settings, noncontiguous host views, empty batches, tail widths,
large logits and uniform softmax. Manual SGD over projected Q/K/V
checks twelve steps per mask. Numeric/geometry errors, tight-budget
rollback/retry, and same-context input aliasing are tested. Explicit
profile cases at T=128,256,512 compare measured peaks to the exact
linear scratch bound and run under a memory limit smaller than a
single full attention score tensor. Actual GPU job is manual-only;
PoCL CPU is explicitly not physical GPU qualification.
