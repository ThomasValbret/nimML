# Fast PR checks and complete qualification

The slowest historical job was ASan/UBSan (38.2 min on run 51260047806).
The same catalogue was also run twice (push and pull_request).
This patch changes scheduling, not the numerical/memory assertions in the
original Nimble tasks.

- **PR**: one workflow, previous runs for the same PR cancelled when superseded.
  Checkout tests the actual merge candidate. The planner uses its base-to-merge
  diff. Documentation and changes to individual registered tests run baseline
  sentinels, changed cases, stress and a demo. On explicitly classified classic,
  NLP, and neural layer/architecture changes, select those families and all
  shared/unclassified cases. Those classifications are conservative domain
  rules, not a proof of transitive dependency analysis. Changes touching core,
  training, generic model, I/O, build/CI, fixtures, unknown paths or an uncertain
  diff select every catalogue unit.
- **Main push / manual dispatch**: full qualification, all old Nimble commands
  including portable, AVX2, ARM64, ASan/UBSan, bounds, pool stress and demos.
  No result is reused across different source SHAs as proof of a PASS.
- **Shards**: exact commands derived from the existing nimml.nimble tasks,
  split by profile using initial batch sizes calibrated to the observed profile
  durations. A Nimble DSL construct that the parser does not understand fails
  planning rather than dropping tests. Full selection verifies exact coverage
  (no duplicate/omitted catalogue case). The batch sizes are not an optimized
  per-case timing model yet. Adjust once per-case receipts establish real timings.
- **C object cache**: hosted CI installs ccache when absent; the portable
  shard runs a mandatory real cold/warm/invalidation contract. Other shards
  can still compile uncached if installation fails. The cache uses compiler
  content, C source, headers and flags, segregated by OS/architecture/Nim/profile/shard.
  A cache hit is not a test PASS: linking and all selected tests still run.
- **ARM toolchain**: one job restores a native Nim 2.4.0 distribution keyed
  by GCC/glibc version fingerprint, or builds and verifies it on a cache miss.
  All ARM shards consume that job's verified artifact. x86 shards need not
  wait for ARM setup. Both platform matrices and the toolchain job must pass.
  The first cold run still needs one native compiler bootstrap; later runs
  can reuse the cached toolchain. GitHub cache scope and eviction still apply.
- **Gate**: all selected jobs must complete successfully. Legacy check names
  are retained as aggregate checks, alongside the new NimML CI gate; branch
  protection configuration is not altered. Full main qualification failures
  must be investigated before promoting/releasing, not silently turned green.
- **Omnitest**: the seven qualification runners use the same content-checked
  cache by default when ccache is installed. It lives outside the isolated
  checkout, at `$XDG_CACHE_HOME/nimml/ccache/<arch>/<profile>` (default
  `~/.cache/nimml/ccache/<arch>/<profile>`). Each profile defaults to 512 MiB;
  override with `CCACHE_MAXSIZE` or `CCACHE_DIR`. No Nim cache directory,
  test executable or PASS receipt is persisted by this mechanism. Nim still
  performs semantic analysis and C generation as required. Only identical
  eligible C compilations are reused, not a package's whole semantic state.
  A compiler, changed header/source/option or different architecture may
  require compilation. Depth-3 evidence includes cache counters, cumulative
  per cache; the contract separately records isolated cold/warm timings.

## Persistent compilation cache on a test host

Install ccache once (Debian/Ubuntu: `sudo apt-get install -y ccache`),
then run the usual Omnitest card. No server installation is performed by
the test scripts. `NIMML_CCACHE_MODE=auto` is default, `on` requires ccache,
and `off` bypasses it. Explicit `CCACHE_DIR` is supported for a dedicated
persistent volume. Do not copy caches from untrusted hosts; they contain
compiled code. Never publish or archive the cache itself as test evidence.

```bash
bash tools/run_compile_cache.sh
```

This mandatory contract uses an empty private cache, demonstrates an actual
hit for an unchanged C dependency, verifies misses and fresh output after
header/flag/source changes, then rebuilds a Nim program with a fresh Nim cache
and verifies both hits and changed dependency output. Timings are observations,
not flaky hardcoded speed thresholds. The cold and warm builds use the same
source paths to avoid path-dependent generated C differences.

## Local reproductions and selective retries

From the repository root:

```bash
python3 tools/ci/test_plan.py
python3 tools/ci/plan.py plan --full
python3 tools/ci/plan.py plan --base <base-commit-sha>
python3 tools/ci/plan.py run --profile portable --cases test_tensor_safety,test_mixed_precision --receipt build/ci/receipt.json
python3 tools/ci/plan.py retry build/ci/receipt.json --receipt build/ci/retry.json
```

Receipts record the tested commit, exact command hashes, profile, expected units,
exit status and duration. Retry checks provenance and runs only failed or missing
units, not already successful units; it is not itself a full qualification.
GitHub Actions' native "Re-run failed jobs" retries failed shards only; it can
still reexecute successful cases inside a failed shard. For case-level recovery
download the shard receipt and use the exact-SHA retry command with the original
environment and profile (e.g. original AVX2/ARM or sanitizer settings). If a
job is terminated before uploading the receipt, its whole shard is unverified.
The tool does not reconstruct missing results or approve a partially recorded
campaign.

Initial targets: 3–8 minutes for small changes, under 10 minutes where feasible.
Shared/core or infrastructure changes need the broader matrix. Runner queues,
ARM setup and cold caches can dominate; measure real elapsed time and total
runner minutes before claiming the targets met. This patch does not change
branch protection, disable existing test cases, schedule a nightly run or
change numerical test assertions.
