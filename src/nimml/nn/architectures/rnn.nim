## Famille récurrente : classifieur / encodeur séquence → vecteur.
## Compose `nn/layers/recurrent` + tête dense optionnelle.
import ../../core/tensor
import ../model
import ../layers/[recurrent, linear, activation]

proc rnnEncoder*(inF, hidden: int, kind = rkGru): RecurrentLayer =
  ## Encodeur récurrent (sortie = dernier état caché).
  case kind
  of rkRnn: rnnLayer(inF, hidden)
  of rkGru: gruLayer(inF, hidden)
  of rkLstm: lstmLayer(inF, hidden)

proc sequenceClassifier*(inF, hidden, nClass: int, kind = rkGru,
                         act = ""): Model =
  ## [B,T,inF] → logits [B,nClass] via encodeur récurrent + dense.
  let enc = rnnEncoder(inF, hidden, kind)
  if act.len == 0:
    sequential(enc, dense(hidden, nClass))
  else:
    sequential(enc, dense(hidden, nClass), activationLayer(act))
