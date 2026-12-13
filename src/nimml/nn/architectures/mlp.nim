## Famille MLP / tabulaire : empilement de `denseFused` (+ sortie optionnelle).
import ../model
import ../layers/[dense_fused, linear]

proc mlp*(sizes: openArray[int], hiddenAct = daRelu,
          outAct = daNone): Model =
  ## MLP fully-connected. `sizes` = [in, h1, …, out], longueur ≥ 2.
  doAssert sizes.len >= 2
  result = sequential("mlp")
  for i in 0 ..< sizes.len - 2:
    result.add(denseFused(sizes[i], sizes[i + 1], hiddenAct,
                          name = "fc" & $i))
  let last = sizes.len - 2
  if outAct == daNone:
    ## Couche de sortie sans activation fusionnée (logits / régression).
    result.add(dense(sizes[last], sizes[last + 1], name = "fc_out"))
  else:
    result.add(denseFused(sizes[last], sizes[last + 1], outAct,
                          name = "fc_out"))

proc mlpClassifier*(inF, hidden, nClass: int, depth = 2,
                    hiddenAct = daRelu): Model =
  ## Classifieur tabulaire ; logits sans sigmoid/softmax fusionné.
  doAssert depth >= 1
  var sizes = newSeq[int](depth + 2)
  sizes[0] = inF
  for i in 1..depth: sizes[i] = hidden
  sizes[^1] = nClass
  mlp(sizes, hiddenAct, daNone)
