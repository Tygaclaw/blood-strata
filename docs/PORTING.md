# What is ported

The reference is Strata 0.2.44 (engine 0.1.96), commit `464a7bde8c67caf98a65a971fa8bc9856720941c`.

| Blood | Strata | State |
| --- | --- | --- |
| `src/plan.blood` | `engine/include/strata/plan/plan.hpp`, `src/plan/plan_main.cpp` | Done |
| `src/tier.blood` | `engine/include/strata/ling32/ling32_tier_planner.hpp` | Done |
| `src/profile.blood` | the expert profile in `engine/src/core/expert_cache.cpp` | Done |
| `src/cache.blood` | `ExpertCache` in the same file | Slots, admission and copies, in host memory |
| | shrinking and growing the cache while it runs | Not started |
| | `engine/src/mgpu/placement.cpp`: several graphics cards | Not started |
| | the adaptive tier, which swaps experts while a model runs | Not started |
| | the SSD reader and its pinned ring | Not started |
| | `.strata` and GGUF model files | Not started (Blood has a `gguf` package) |
| | CPU math kernels (AVX2, AVX-512) | Not started |
| | GPU math kernels (CUDA, HIP, SYCL, Metal) | Blocked, see below |
| | sessions, sampling, draft models, vision | Not started |
| | the server, the terminal app and the desktop app | Not started |

## GPU kernels

Blood 0.0.25 compiles for CPUs and WebAssembly. It has no CUDA, HIP, SYCL or Metal compute backend, so
the GPU kernels cannot be written in Blood today. The choices are to call the existing kernels from
Blood through its C interface, to wait for a backend, or to write one.

Either way, a model whose work is mostly on the GPU would run the same GPU code as Strata. The place
where Blood can win or lose is the experts the CPU computes, so those kernels are the next step that
can answer the project's question.

## Where the port differs on purpose

Results match Strata's except where Strata would plan for memory the machine does not have:

- `strata-plan` falls back to a 5.943 GB pool when the resident weights are bigger than the card. With
  `--vram 4000000000 --dense 5000000000` it reports a plan that fits. The port refuses.
- An enormous context makes the original's 64-bit arithmetic wrap around, so it can look small enough to
  fit. The port refuses.
- Filling a slot with an expert that is too big for it copies only the part that fits. The port refuses.

One quirk is kept, because it wastes memory but is safe: `strata-plan` subtracts `--dense` and `--embd`
twice, so 1 GB of dense weights costs 2 GB of expert cache.

## How it is compared

`parity/reference.cpp` calls Strata's own source files, and `parity/parity.blood` calls the port. Both
draw the same random cases and print every result, and `parity/check.sh` compares the output byte for
byte. `parity/stub/cuda_runtime.h` stands in for the CUDA runtime with ordinary memory, so no graphics
card is needed, and none has been tested. Multi-part copies and sealing are only covered by unit tests.
