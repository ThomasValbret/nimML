## Learning-rate schedulers.
## `fit` applies `lrAt(sched, epoch)` at the start of each epoch (M2).
## `step(sched, opt)` remains available for manual / step-based loops.
import std/math
import ../core/alloc
import ./optimizer

type
  SchedKind* = enum
    schedStep, schedCosine, schedWarmupCosine

  Scheduler* = ref object
    kind*: SchedKind
    baseLr*: Scalar
    stepSize*: int
    gamma*: Scalar
    tMax*: int
    warmup*: int
    etaMin*: Scalar
    lastStep*: int

proc lrAt*(s: Scheduler, t: int): Scalar =
  case s.kind
  of schedStep:
    let k = t div max(1, s.stepSize)
    Scalar(float64(s.baseLr) * pow(float64(s.gamma), float64(k)))
  of schedCosine:
    let p = min(1.0, float64(t) / float64(max(1, s.tMax)))
    Scalar(float64(s.etaMin) +
          0.5 * float64(s.baseLr - s.etaMin) * (1.0 + cos(PI * p)))
  of schedWarmupCosine:
    let w = max(1, s.warmup)
    if t < w:
      Scalar(float64(s.baseLr) * float64(t + 1) / float64(w))
    else:
      let p = min(1.0, float64(t - w) / float64(max(1, s.tMax - w)))
      Scalar(float64(s.etaMin) +
            0.5 * float64(s.baseLr - s.etaMin) * (1.0 + cos(PI * p)))

proc stepLR*(opt: Optimizer, stepSize: int, gamma = 0.5'f32): Scheduler =
  Scheduler(kind: schedStep, baseLr: opt.lr, stepSize: max(1, stepSize),
            gamma: gamma)

proc cosine*(opt: Optimizer, tMax: int, etaMin = 0.0'f32): Scheduler =
  Scheduler(kind: schedCosine, baseLr: opt.lr, tMax: max(1, tMax), etaMin: etaMin)

proc warmupCosine*(opt: Optimizer, warmup, tMax: int,
                   etaMin = 0.0'f32): Scheduler =
  Scheduler(kind: schedWarmupCosine, baseLr: opt.lr,
            warmup: max(1, warmup), tMax: max(warmup + 1, tMax), etaMin: etaMin)

proc step*(s: Scheduler, opt: Optimizer) =
  opt.lr = lrAt(s, s.lastStep)
  inc s.lastStep

proc currentLr*(s: Scheduler): Scalar = lrAt(s, s.lastStep)
