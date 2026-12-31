## Optional accelerator facade. Not re-exported by `import nimml`.
## Explicit import keeps CPU-only clients independent of GPU runtimes.
import ./gpu/[opencl, models, llama_import]
export opencl, models, llama_import
