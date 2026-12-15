## Attention en flux par tuiles (softmax online, audit E4r / P1).
## Même contrat numérique que `dense.core` ; pas de tenseur de probabilités dense.
## Le backward réutilise le recompute Q/K/V de `dense` (scratch O(Tk) par requête).
##
## Optimisations (banc long contexte) :
## - scores de tuile mis en tampon (une seule passe `scoreDot` par clé) ;
## - saut des tuiles entièrement masquées (causal / fenêtre / longueurs) ;
## - tuile par défaut calibrée pour tenir K/V d'une tête dans L1 (~48 Kio).
import std/math
import ../../../core/[alloc, tensor]
import ../../../parallel/pool
import ../../transformer_ops
import ./dense

## Tuile par défaut : ~64 clés × (K+V) × dh≈16 × 4 o ≈ 8 Kio + Q, marge L1.
const DefaultOnlineTile* = 64

proc scoreDot(q, k: Tensor; qi, ki, dh: int; scale, bias: float64): float64 {.inline.} =
  var s = 0.0
  for z in 0..<dh:
    s += float64(q.basePtr[qi + z]) * float64(k.basePtr[ki + z])
  s * scale + bias

proc tileFullyMasked*(l: AttentionLayer; i, j0, j1, qo, ko, keyLimit: int): bool {.inline.} =
  ## Vrai si aucune clé de [j0, j1) n'est autorisée pour la requête `i`.
  ## Couvre causal (j > q), fenêtre glissante et longueur de clés.
  if j0 >= keyLimit: return true
  let jEnd = min(j1, keyLimit)
  if j0 >= jEnd: return true
  # Causal : toutes les clés ont un index absolu > requête → tuile à droite du diagonal.
  if l.causal:
    let qAbs = qo + i
    # Première clé de la tuile : ko + j0. Si ko+j0 > qAbs, toute la tuile est future.
    if ko + j0 > qAbs: return true
  # Fenêtre : toutes les clés trop anciennes (q - k >= window).
  if l.window > 0:
    let qAbs = qo + i
    # Dernière clé de la tuile (jEnd-1) : si qAbs - (ko+jEnd-1) >= window, toute trop vieille.
    if qAbs - (ko + jEnd - 1) >= l.window: return true
  false

proc coreOnline*(l: AttentionLayer; q, k, v: Tensor; keyCount: int;
                 qLen, kLen: openArray[int]; qo, ko: int;
                 tileSize: int): tuple[y: Tensor, active: seq[bool]] =
  ## Softmax online tuilé : maintient (m, ℓ, o) sans matérialiser toute la ligne.
  ## Scores de tuile tamponnés → une seule évaluation du produit scalaire par clé.
  let bsz = q.shape[0]; let tq = q.shape[1]; let tk = k.shape[1]
  let d = l.d; let dh = l.dh; let kw = l.kvHeads * dh
  trCheck(keyCount > 0 and keyCount <= tk, "invalid key count")
  let tile = if tileSize > 0: tileSize else: DefaultOnlineTile
  trCheck(tile > 0, "online tile size")
  let ql = lengthsOrFull(qLen, bsz, tq)
  let kl = lengthsOrFull(kLen, bsz, keyCount)
  result.y = zeros([bsz, tq, d])
  result.active = newSeq[bool](bsz * tq)
  let scale = 1.0 / sqrt(float64(dh))
  if bsz == 0 or tq == 0: return
  let yOut = result.y
  let activePtr = cast[ptr UncheckedArray[bool]](addr result.active[0])
  parallelForWork(bsz*tq*l.heads, float64(bsz)*float64(tq)*float64(l.heads)*
                  float64(keyCount)*float64(dh), proc(t0, t1: int) {.gcsafe.} =
    var outAcc = newSeq[float64](dh)
    var tileScores = newSeq[float64](tile)
    for task in t0..<t1:
      let h = task mod l.heads
      let i = (task div l.heads) mod tq
      let b = task div l.heads div tq
      if i >= ql[b]: continue
      let keyLimit = min(keyCount, kl[b])
      let kh = h div (l.heads div l.kvHeads)
      let qi = (b * tq + i) * d + h * dh
      var m = -Inf
      var ell = 0.0
      for z in 0..<dh: outAcc[z] = 0.0
      var saw = false
      var j0 = 0
      while j0 < keyCount:
        let j1 = min(keyCount, j0 + tile)
        if tileFullyMasked(l, i, j0, j1, qo, ko, keyLimit):
          j0 = j1
          continue
        # Une passe : scores + max local (tampon tileScores).
        var mTile = -Inf
        let n = j1 - j0
        for t in 0..<n:
          let j = j0 + t
          tileScores[t] = -Inf
          if j >= keyLimit or not allowed(l, i, j, qo, ko): continue
          let ki = (b * tk + j) * kw + kh * dh
          let s = scoreDot(q, k, qi, ki, dh, scale, bias(l, h, i, j, qo, ko))
          trCheck(s > -Inf and s < Inf, "non-finite attention score")
          tileScores[t] = s
          mTile = max(mTile, s)
        if mTile == -Inf:
          j0 = j1
          continue
        let mNew = max(m, mTile)
        let alpha = if m == -Inf: 0.0 else: exp(m - mNew)
        # Rescale accumulateurs précédents.
        ell *= alpha
        for z in 0..<dh: outAcc[z] *= alpha
        # Contribution exp / V à partir des scores tamponnés.
        for t in 0..<n:
          let s = tileScores[t]
          if s == -Inf: continue
          let j = j0 + t
          let ki = (b * tk + j) * kw + kh * dh
          let p = exp(s - mNew)
          ell += p
          for z in 0..<dh:
            outAcc[z] += p * float64(v.basePtr[ki + z])
        m = mNew
        saw = true
        j0 = j1
      if not saw or ell == 0.0: continue
      if h == 0: activePtr[b * tq + i] = true
      let inv = 1.0 / ell
      for z in 0..<dh:
        yOut.basePtr[qi + z] = Scalar(outAcc[z] * inv)
  )

proc registerOnlineAttention*() =
  ## Enregistre le noyau online auprès de la couche dense (évite import circulaire).
  gOnlineCore = coreOnline

# Enregistrement automatique dès l'import du module.
registerOnlineAttention()
