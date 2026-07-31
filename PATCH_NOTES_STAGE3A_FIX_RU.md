# Stage 3A-fix — diagnostics and job-state corrections

This patch does not change the mining algorithm or consensus calculations.

Changes in `opencl_miner_linux.cpp`:

- OpenCL command queue is created with `CL_QUEUE_PROFILING_ENABLE`.
- Every kernel launch is timed using `cl_event` and `clGetEventProfilingInfo`.
- `GPU MH/s` is calculated from actual kernel execution time.
- `Wall MH/s` includes queue, host, shared-memory and result-read overhead.
- The status line shows average kernel duration and launch count.
- `Blocks` was renamed to job information because the old counter counted shared-memory job updates, not solved blocks.
- `0x0707070707070707` remains an internal shared-memory sentinel but is never displayed as a candidate.
- `Candidate` now shows only a real GPU prefilter hit, or `none` after a job change.
- A short diagnostic job ID is printed so repeated updates can be distinguished.
- Total GPU candidate count is displayed.

Recommended A/B command:

```bash
./btcw_opencl_miner 1 4194304 64 1 4
```

Compare `GPU MH/s`, `Wall MH/s`, and `Kernel ... ms` under identical clocks and power limits.
