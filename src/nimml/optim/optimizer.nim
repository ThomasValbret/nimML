## Optimiseurs : SGD(+momentum), RMSProp, Adam, AdamW.
## L'état momentané est indexé par la clé stable `paramIndex` (position dans
## la liste plate `params` passée à `step`) — pas par pointeur Tensor.
## Remplacer / réordonner les paramètres sans `resetState` / `warmState`
## laisse des entrées orphelines ou mal alignées.
import std/[tables, math]
import ../core/[alloc, tensor]
import ../parallel/pool
import ../ops/[simd, elementwise, reduce]

type
  OptKind* = enum
    oSGD, oRMSProp, oAdam, oAdamW

  Optimizer* = ref object
    kind*: OptKind
    lr*: Scalar
    momentum*: Scalar
    beta1*, beta2*: Scalar
    eps*: Scalar
    wd*: Scalar
    t*: int
    stateM*: Table[int, Tensor]
    stateV*: Table[int, Tensor]
    trainingLayout:seq[Tensor] ## Runtime model binding only, never persisted
    trainingOwners:seq[int]
    trainingBound:bool

  ## Instantané des moments (reprise / restore best).
  OptStateSnap* = object
    t*: int
    stateM*: Table[int, Tensor]
    stateV*: Table[int, Tensor]

proc sgd*(lr = 1e-2'f32, momentum = 0.0'f32, wd = 0.0'f32): Optimizer =
  Optimizer(kind: oSGD, lr: lr, momentum: momentum, wd: wd,
            stateM: initTable[int, Tensor](), stateV: initTable[int, Tensor]())

proc rmsprop*(lr = 1e-3'f32, beta2 = 0.99'f32, eps = 1e-8'f32,
              wd = 0.0'f32): Optimizer =
  Optimizer(kind: oRMSProp, lr: lr, beta2: beta2, eps: eps, wd: wd,
            stateM: initTable[int, Tensor](), stateV: initTable[int, Tensor]())

proc adam*(lr = 1e-3'f32, beta1 = 0.9'f32, beta2 = 0.999'f32,
           eps = 1e-8'f32, wd = 0.0'f32): Optimizer =
  Optimizer(kind: oAdam, lr: lr, beta1: beta1, beta2: beta2, eps: eps, wd: wd,
            stateM: initTable[int, Tensor](), stateV: initTable[int, Tensor]())

proc adamw*(lr = 1e-3'f32, beta1 = 0.9'f32, beta2 = 0.999'f32,
            eps = 1e-8'f32, wd = 1e-2'f32): Optimizer =
  Optimizer(kind: oAdamW, lr: lr, beta1: beta1, beta2: beta2, eps: eps, wd: wd,
            stateM: initTable[int, Tensor](), stateV: initTable[int, Tensor]())

proc resetState*(o: Optimizer) =
  o.stateM.clear(); o.stateV.clear(); o.t = 0
  o.trainingLayout.setLen(0); o.trainingOwners.setLen(0); o.trainingBound=false

proc bindTrainingLayout*(o:Optimizer;physical:openArray[Tensor];owners:openArray[int]) =
  ## The high-level model path pins a physical slot layout. Low-level
  ## tensor-list calls keep their existing positional semantics.
  if o==nil or physical.len!=owners.len:
    raise newException(ValueError,"invalid optimizer training layout")
  if o.trainingBound:
    if o.trainingLayout.len!=physical.len or o.trainingOwners.len!=owners.len:
      raise newException(ValueError,"optimizer layout changed; resetState required")
    for i,w in physical:
      if o.trainingLayout[i]!=w or o.trainingOwners[i]!=owners[i]:
        raise newException(ValueError,"optimizer layout changed; resetState required")
  for i,owner in owners:
    if owner!=i and (o.stateM.hasKey(i) or o.stateV.hasKey(i)):
      raise newException(ValueError,"optimizer has moments for alias slot; resetState required")
  if not o.trainingBound:
    o.trainingLayout= @physical
    o.trainingOwners= @owners
    o.trainingBound=true

proc cloneStateTable(src: Table[int, Tensor]): Table[int, Tensor] =
  result = initTable[int, Tensor]()
  for k, t in src.pairs:
    if t == nil: continue
    var c = empty(t.shape)
    c.copyInto(t)
    result[k] = c

proc snapshotState*(o: Optimizer): OptStateSnap =
  ## Copie profonde des moments (clés = indices de paramètres).
  OptStateSnap(t: o.t, stateM: cloneStateTable(o.stateM),
               stateV: cloneStateTable(o.stateV))

proc restoreState*(o: Optimizer, snap: OptStateSnap) =
  ## Remplace l'état momentané par un instantané (après restore des poids).
  o.t = snap.t
  o.stateM = cloneStateTable(snap.stateM)
  o.stateV = cloneStateTable(snap.stateV)

proc warmState*(o: Optimizer, params: openArray[Tensor]) =
  ## Pré-alloue les buffers de moments alignés sur les indices stables.
  for k, p in params:
    if p == nil: continue
    case o.kind
    of oSGD:
      if o.momentum != 0.0'f32 and not o.stateM.hasKey(k):
        o.stateM[k] = zeros(p.shape)
    of oRMSProp:
      if not o.stateV.hasKey(k):
        o.stateV[k] = zeros(p.shape)
    of oAdam, oAdamW:
      if not o.stateM.hasKey(k):
        o.stateM[k] = zeros(p.shape)
        o.stateV[k] = zeros(p.shape)

proc validateStep*(o: Optimizer; params,grads: openArray[Tensor]) =
  if o==nil or params.len!=grads.len: raise newException(ValueError,"invalid optimizer step slots")
  for k,p in params:
    let g = grads[k]
    if p == nil or g == nil: continue
    if p.shape != g.shape or not p.isContiguous or not g.isContiguous:
      raise newException(ValueError, "step: param/grad incompatibles")
    let needsM = o.kind in {oAdam,oAdamW} or
                 (o.kind == oSGD and o.momentum != 0.0'f32)
    let needsV = o.kind in {oAdam,oAdamW,oRMSProp}
    if o.kind in {oAdam,oAdamW} and o.stateM.hasKey(k) != o.stateV.hasKey(k):
      raise newException(ValueError, "step: état Adam incomplet")
    for state in [if needsM and o.stateM.hasKey(k): o.stateM[k] else: p,
                  if needsV and o.stateV.hasKey(k): o.stateV[k] else: p]:
      if state == nil or state.shape != p.shape or not state.isContiguous:
        raise newException(ValueError, "step: état incompatible; resetState requis")

proc momentStep(o: Optimizer; p,g,m,v: Tensor; bc1,bc2: Scalar;
                scale = 1.0'f32; zeroAfter = false) =
  ## Keep parameter order (including legacy shared/tied weights). Only split
  ## one tensor's independent elementwise state updates into aligned ranges.
  let n = p.numel
  if n == 0: return
  let pp = p.basePtr
  let pg = g.basePtr
  let pm = if m != nil: m.basePtr else: nil
  let pv = if v != nil: v.basePtr else: nil
  let lr = o.lr
  let momentum = o.momentum
  let b1 = o.beta1
  let b2 = o.beta2
  let eps = o.eps
  let wd = o.wd
  let kind = o.kind
  var independent = not sameBuffer(p,g)
  for state in [m,v]:
    if state != nil and (not state.isContiguous or state.numel != n or
                         sameBuffer(p,state) or sameBuffer(g,state)):
      independent = false
  if sameBuffer(m,v): independent = false
  # Serial/bounded and alias-sensitive calls retain whole-tensor ordering.
  # Fusion pays off when distributing large independent ranges across cores.
  let fuse = independent and (scale != 1.0'f32 or zeroAfter) and
             n >= 65536 and parallelCapacity() > 1
  if not fuse and scale != 1.0'f32: scalePS(pg,pg,scale,n)
  const grain = 16384
  let tiles = if independent: (n-1) div grain + 1 else: 1
  let chunkSize = if independent: grain else: n
  parallelForWork(tiles, float64(n), proc(t0,t1: int) {.gcsafe.} =
    let first = t0*chunkSize
    let count = min(n-first, (t1-t0)*chunkSize)
    if count <= 0: return
    let p0 = offsetPtr(pp,first)
    let g0 = offsetPtr(pg,first)
    if fuse and scale != 1.0'f32: scalePS(g0,g0,scale,count)
    case kind
    of oSGD:
      sgdMomPS(p0,g0,offsetPtr(pm,first),count,lr,momentum,wd)
    of oRMSProp:
      rmspropPS(p0,g0,offsetPtr(pv,first),count,lr,b2,eps,wd)
    of oAdam,oAdamW:
      adamPS(p0,g0,offsetPtr(pm,first),offsetPtr(pv,first),count,
             lr,b1,b2,eps,bc1,bc2,wd,kind == oAdamW)
    if fuse and zeroAfter: zeroMem(g0,count*sizeof(Scalar))
  )
  if not fuse and zeroAfter: g.fill(0.0)

proc step*(o: Optimizer, params, grads: openArray[Tensor]) =
  doAssert params.len == grads.len, "step: params/grads de tailles différentes"
  validateStep(o,params,grads)
  inc o.t
  let bc1 = Scalar(1.0 - pow(float64(o.beta1), float64(o.t)))
  let bc2 = Scalar(1.0 - pow(float64(o.beta2), float64(o.t)))

  for k in 0..<params.len:
    let p = params[k]
    let g = grads[k]
    if p == nil or g == nil: continue
    let n = p.numel
    if n == 0: continue
    let key = k ## clé stable = index dans la liste plate
    case o.kind
    of oSGD:
      if o.momentum == 0.0'f32:
        if o.wd != 0.0'f32:
          scaleInPlace(p, Scalar(1.0 - float64(o.lr) * float64(o.wd)))
        axpy(p, g, -o.lr)
      else:
        if not o.stateM.hasKey(key): o.stateM[key] = zeros(p.shape)
        momentStep(o,p,g,o.stateM[key],nil,bc1,bc2)
    of oRMSProp:
      if not o.stateV.hasKey(key): o.stateV[key] = zeros(p.shape)
      momentStep(o,p,g,nil,o.stateV[key],bc1,bc2)
    of oAdam, oAdamW:
      if not o.stateM.hasKey(key):
        o.stateM[key] = zeros(p.shape)
        o.stateV[key] = zeros(p.shape)
      momentStep(o,p,g,o.stateM[key],o.stateV[key],bc1,bc2)

proc gradNorm*(params, grads: openArray[Tensor]): Scalar =
  var total: float64 = 0
  for k in 0..<params.len:
    if grads[k] == nil: continue
    total += float64(dot(grads[k], grads[k]))
  Scalar(sqrt(total))

proc clipGradNorm*(params, grads: openArray[Tensor], maxNorm: Scalar): Scalar =
  result = gradNorm(params, grads)
  if result > maxNorm:
    let s = maxNorm / (result + 1e-6'f32)
    for g in grads:
      if g != nil: g.scaleInPlace(g, s)

proc clipGradValue*(grads: openArray[Tensor], lo, hi: Scalar) =
  for g in grads:
    if g == nil: continue
    let p = g.basePtr
    for i in 0..<g.numel:
      if p[i] < lo: p[i] = lo
      elif p[i] > hi: p[i] = hi

proc fusedStep*(o: Optimizer, params, grads: openArray[Tensor],
                clipMax: Scalar = 0.0'f32, zeroAfter = true) =
  ## Clip (si demandé) + Adam/SGD + zéro des gradients en une passe sur chaque tenseur.
  ## Le calcul de la norme globale (clip) reste une passe préalable O(params).
  doAssert params.len == grads.len, "fusedStep: params/grads de tailles différentes"
  validateStep(o,params,grads)
  var scale = 1.0'f32
  if clipMax > 0.0'f32:
    let nrm = gradNorm(params, grads)
    if nrm > clipMax:
      scale = clipMax / (nrm + 1e-6'f32)

  inc o.t
  let bc1 = Scalar(1.0 - pow(float64(o.beta1), float64(o.t)))
  let bc2 = Scalar(1.0 - pow(float64(o.beta2), float64(o.t)))

  for k in 0..<params.len:
    let p = params[k]
    let g = grads[k]
    if p == nil or g == nil: continue
    let n = p.numel
    if n == 0: continue
    let key = k
    case o.kind
    of oSGD:
      if o.momentum == 0.0'f32:
        if scale != 1.0'f32: scalePS(g.basePtr,g.basePtr,scale,n)
        if o.wd != 0.0'f32:
          scaleInPlace(p, Scalar(1.0 - float64(o.lr) * float64(o.wd)))
        axpy(p, g, -o.lr)
        if zeroAfter: g.fill(0.0)
      else:
        if not o.stateM.hasKey(key): o.stateM[key] = zeros(p.shape)
        momentStep(o,p,g,o.stateM[key],nil,bc1,bc2,scale,zeroAfter)
    of oRMSProp:
      if not o.stateV.hasKey(key): o.stateV[key] = zeros(p.shape)
      momentStep(o,p,g,nil,o.stateV[key],bc1,bc2,scale,zeroAfter)
    of oAdam, oAdamW:
      if not o.stateM.hasKey(key):
        o.stateM[key] = zeros(p.shape)
        o.stateV[key] = zeros(p.shape)
      momentStep(o,p,g,o.stateM[key],o.stateV[key],bc1,bc2,scale,zeroAfter)

proc scaleGrads*(grads: openArray[Tensor], s: Scalar) =
  ## Multiplie tous les gradients (ex. 1/N pour micro-lots).
  if s == 1.0'f32: return
  for g in grads:
    if g != nil: scaleInPlace(g, s)
