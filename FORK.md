# llm-rpc fork

This is an independent derivative of `ggml-org/llama.cpp` for a Mac-hosted Nano experiment with Metal, Linux CUDA, and Linux CPU/RAM. The original upstream history, authorship, and MIT license are retained. This normal GitHub repository is not linked to the upstream fork network.

The fixed upstream base is `cf11ccf42ac683a251039bb1353d98f52855d5b3`, tagged `nano-rpc-base`. The shared branch is `main`, and `upstream` points to the original project. Compare all local work with `git diff nano-rpc-base..main`. The first local functional commit is `f69413ac761ef4c74b8b41502e548ea2efca98d5`.

## Implemented changes

- Report the actual remote device type and allow explicit RPC CPU selection.
- Keep remote CPU compute buffers remote instead of selecting the Mac host buffer.
- Let the MoE cache use expert weights stored in remote CPU memory, with CPU work for a share of cache misses.
- Perform CPU/CUDA copies within the Linux server and queue ordered copies without a reply for every tensor.
- Use experimental RPC protocol 14 on both peers. Do not mix these binaries with upstream protocol 12 or the earlier local protocol 13.
- Add an opt-in single-layer Nano pilot with fixed Metal/CUDA/Linux CPU expert banks, independent branch scheduling, a serial comparison mode, numerical reference checks, and optional GPU timing traces. See [the pilot scope and controls](deployment/EXPERT-PARALLEL.md); it is not the default placement.

## Recorded validation and limits

The provided Nano GGUF was tested on an Apple M2 Pro Mac with 32 GB unified memory and an RTX A4000 Linux host. CPU/GPU tensor slices matched, Nano generation worked, a Codex file-edit task passed six independent tests, and a small image input was described correctly.

The controlled short-prompt comparison used context 8192, 40 input tokens, 128 output tokens, seed 42, temperature 0, low reasoning, and three cold/reuse pairs per configuration. The cache-disabled extension produced about 9.4 tokens/s; the 10 GiB cache configuration produced about 3.6 tokens/s and used more Linux CPU time. Placement, threads, and ubatch also differed between these configurations, so this is not an isolated measurement of the cache flag alone.

The earlier cache policy still runs on the Mac and introduces per-layer control and synchronization traffic. The current design priority is [fixed-placement concurrent execution of independent Nano branches and expert subsets on Mac Metal and Linux CUDA/CPU](plan.md), without runtime weight migration or LRU. The new pilot covers one layer only. The earlier [Linux-local cache control and block execution proposal](docs/nano-plan/linux-block-plan.md) remains unimplemented. See [RESULT.md](RESULT.md) for the consolidated results and [deployment/CACHE-RESULTS.md](deployment/CACHE-RESULTS.md) for the cache trial details. Claims apply to this setup and fixture, not to other models or machines.

## Source sharing

Routine completed changes are committed and pushed to `origin/main` under the user's standing authorization. The Linux machine fetches the same branch and accepts only fast-forward updates after checking its working tree. Pulling source does not restart a server or rebuild a binary.

Model files and runtime data are excluded. Deployment scripts and presets are kept under `deployment/`; they target the existing external runtime layout, as explained in `deployment/README.md`. GitHub Actions is disabled for this experimental repository so importing the upstream history does not launch its CI workloads.

Local changes and deployment documentation were assisted by Codex. This fork does not claim authorship of upstream llama.cpp or the Nano model.
