## Profile value checks: no device/runtime is opened and no GPU evidence.
import nimml/gpu/opencl

var p=OpenClProfile(timerResolutionNs:1)
doAssert p.timingsComplete
p.kernels.commands=1
doAssert not p.timingsComplete
p.kernels.completed=1
doAssert not p.timingsComplete
p.kernels.timed=1
# Zero ns is valid at timer resolution; missing timestamps are NOT zero ns.
doAssert p.timingsComplete
for which in 0..<6:
  var broken=p
  case which
  of 0: broken.kernels.timingErrors=1
  of 1: broken.eventReleaseErrors=1
  of 2: broken.countersSaturated=true
  of 3: broken.timerResolutionNs=0
  of 4: broken.uploads.commands=1
  else: broken.downloads.timed=1
  doAssert not broken.timingsComplete
  doAssert p.timingsComplete # detached value, no mutation of the original
p.allocationFailures=1
doAssert p.timingsComplete # separate diagnostic, not a missing command timestamp
var rejected=false
try: discard profileSnapshot(OpenClContext(nil))
except OpenClError: rejected=true
doAssert rejected
rejected=false
try: resetProfile(OpenClContext(nil))
except OpenClError: rejected=true
doAssert rejected
echo "PASS profile validity predicate and optional import (no OpenCL runtime used)"
