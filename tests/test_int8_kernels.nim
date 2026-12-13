## Parité QuantLinear INT8 : chemin vectorisé vs oracle codes.
import std/math
import nimml

block quant_int8_parity:
  let lin = seqLinear(64, 32)
  lin.params[0].randomUniformInPlace(-0.5, 0.5)
  lin.params[1].randomUniformInPlace(-0.1, 0.1)
  let q = quantizedLinear(lin, bits = 8)
  var x = empty([4, 64]); x.randomUniformInPlace(-1.0, 1.0)
  let yFast = forward(q, x)
  for r in 0..<4:
    for j in 0..<32:
      var sum = 0.0
      for i in 0..<64:
        let code = int(q.codes[i * 32 + j]) - 127
        sum += float64(x.basePtr[r * 64 + i]) * float64(code)
      let expect = Scalar(sum * float64(q.scales[j]) + float64(q.bias.basePtr[j]))
      doAssert abs(yFast.basePtr[r * 32 + j] - expect) < 1e-4 *
        max(1.0, max(abs(yFast.basePtr[r * 32 + j]), abs(expect)))
  echo "✔ QuantLinear INT8 parity (packed + SIMD/repli)"
  echo "features avx512=", hardwareAvx512Fma(), " vnni=", hardwareAvx512Vnni(),
       " neon=", hardwareNeon(), " dotprod=", hardwareDotProd()

echo "INT8 kernels qualification: OK"
