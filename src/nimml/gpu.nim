## Optional accelerator facade. Not re-exported by `import nimml`.
## Explicit import keeps CPU-only clients independent of GPU runtimes.
import ./gpu/[opencl, models]
export opencl, models
