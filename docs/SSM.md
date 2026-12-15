# State Space Models (SSM)

CPU-first S4D / selective SSM family under `nn/architectures/ssm/`.

## Status (lots S1–S3)

Shipped:

- `SsmConfig` / `SsmScanKind` / `resolveScanKind`
- ZOH discretization (Mamba approx + exact diagonal) on S4D-Real `A = -exp(A_log)`
- Sequential scan forward / backward + single-token `ssmScanStep`
- Parallel associative prefix-scan (`ssmScanParallel`, Hillis–Steele) with
  forward parity vs sequential (`maxAbsDiff < 1e-5`); backward reuses sequential
  on stored `hSeq`
- Selective helpers: `softplusDelta`, `initALog`, `packBuX`
- Depthwise causal conv 1D (`CausalConv1dLayer`)
- `SsmBlock` Layer (proj → conv → SiLU → selective scan → gate → proj) with
  `LayerCtx`, Sequential + graph composition, `ssmStep` + external
  `SsmRecurrentState` (decode; not stored on the layer)

Next lots: SSM language model + trainer/generation, benches vs attention.

## Layouts

| Tensor | Shape |
|--------|-------|
| `aLog` | `[D, N]` |
| `delta` | `[B, T, D]` |
| `b`, `c` | `[B, T, N]` |
| `aBar`, `buX`, `hSeq` | `[B, T, D, N]` |
| `x`, `y` | `[B, T, D]` |
| `h` (decode) | `[B, D, N]` |

Recurrent decode state lives **outside** the layer (caller / session), not on
`Layer` fields — same separation as GenerationSession for KV.

## Quick check

```nim
import nimml/nn/architectures/ssm

let cfg = ssmConfig(64, nState = 16)
# discretizeZohDiag / ssmScanSequential / ssmScanStep — see tests/test_ssm_scan.nim
```

Import via `nimml` façade (`architectures/ssm` re-exported) or the path above.
