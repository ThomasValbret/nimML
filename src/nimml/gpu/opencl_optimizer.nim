## Included by opencl_training.nim; no CPU optimizer state or autograd alias.
## Configuration is copied into a model at construction and never mutated.
type
  OpenClOptimizerKind* = enum
    oclSgd, oclAdam, oclAdamW
  OpenClOptimizerConfig* = object
    kind*: OpenClOptimizerKind
    beta1*, beta2*, epsilon*, weightDecay*: float32

proc validateOptimizer(config: OpenClOptimizerConfig) =
  if config.kind == oclSgd:
    if config.weightDecay != 0'f32:
      raise newException(OpenClError,"Plain OpenCL SGD does not support weight decay")
    return
  for beta in [config.beta1,config.beta2]:
    if classify(beta) in {fcNan,fcInf,fcNegInf} or beta < 0 or beta >= 1:
      raise newException(OpenClError,"Adam betas must be finite and in [0,1)")
  if classify(config.epsilon) in {fcNan,fcInf,fcNegInf} or config.epsilon <= 0 or
      classify(config.weightDecay) in {fcNan,fcInf,fcNegInf} or config.weightDecay < 0:
    raise newException(OpenClError,"Adam requires finite epsilon>0 and weightDecay>=0")

proc openClSgd*(): OpenClOptimizerConfig =
  OpenClOptimizerConfig(kind:oclSgd)

proc openClAdam*(beta1=0.9'f32; beta2=0.999'f32; epsilon=1e-8'f32;
                 weightDecay=0'f32): OpenClOptimizerConfig =
  ## Coupled L2 decay: add weightDecay*parameter to the gradient.
  result=OpenClOptimizerConfig(kind:oclAdam,beta1:beta1,beta2:beta2,
                               epsilon:epsilon,weightDecay:weightDecay)
  validateOptimizer(result)

proc openClAdamW*(beta1=0.9'f32; beta2=0.999'f32; epsilon=1e-8'f32;
                  weightDecay=0.01'f32): OpenClOptimizerConfig =
  ## Decoupled decay, including biases. No parameter groups or AMSGrad yet.
  result=OpenClOptimizerConfig(kind:oclAdamW,beta1:beta1,beta2:beta2,
                               epsilon:epsilon,weightDecay:weightDecay)
  validateOptimizer(result)

const adamHeader = currentSourcePath().parentDir / "../backend/opencl/adam.h"
proc nativeAdam(value,gradient,moment,variance: ptr NativeBuffer;
    rate,beta1,beta2,epsilon,decay,correction1,correction2: float32; decoupled: cint;
    nextValue,nextMoment,nextVariance: ptr ptr NativeBuffer;
    err: ptr char; cap: csize_t): cint
  {.cdecl, header: adamHeader, importc: "nml_cl_adam", raises: [].}

type AdamCandidate = object
  value,moment,variance: OpenClTensor

proc adamCandidate(value,gradient,moment,variance: OpenClTensor;
                   config: OpenClOptimizerConfig; step: int;
                   rate: float32): AdamCandidate =
  sameShape(value,gradient)
  validateOptimizer(config)
  checkRate(rate)
  if config.kind == oclSgd or step <= 0 or
      ((moment == nil) != (variance == nil)) or
      (moment == nil and step != 1):
    raise newException(OpenClError,"Invalid Adam step or moment state")
  if moment != nil:
    sameShape(value,moment)
    sameShape(value,variance)
  # float64 here is scalar metadata only: no tensors leave the device.
  let c1=float32(1.0-pow(float64(config.beta1),float64(step)))
  let c2=float32(1.0-pow(float64(config.beta2),float64(step)))
  let oldM=if moment == nil: nil else: moment.native
  let oldV=if variance == nil: nil else: variance.native
  var error: ErrorBuffer
  try:
    result.value=outputTensor(value.owner,value.dims)
    result.moment=outputTensor(value.owner,value.dims)
    result.variance=outputTensor(value.owner,value.dims)
    checked(nativeAdam(value.native,gradient.native,oldM,oldV,rate,config.beta1,
      config.beta2,config.epsilon,config.weightDecay,c1,c2,cint(config.kind==oclAdamW),
      addr result.value.native,addr result.moment.native,addr result.variance.native,
      addr error[0],csize_t(error.len)),error)
    requireFinite(result.value)
    requireFinite(result.moment)
    requireFinite(result.variance)
  except:
    close(result.value)
    close(result.moment)
    close(result.variance)
    raise
