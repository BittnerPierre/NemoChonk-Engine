You are optimizing the bare-metal C++17 / CUDA 13.0 (`sm_121a`) engine in `/home/zurih/models/NemoChonk-Flash` for **`Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw`** running **TP=4 across 4× NVIDIA DGX Sparks (`spark5`–`spark8`)** connected via dual-rail 200G ConnectX-7 RoCE v2 (`rocep1s0f1` + `roceP2p1s0f1`).

## Primary Objectives (Ranked)
1. **Decode — Prose (`temperature=1.0`, thinking ON)** (`C=1` primary + `C=2`/`C=4`/`C=8` check):
   - Target sampling MUST remain **100% mathematically unbiased** (never distort the `T=1.0` target distribution to inflate MTP acceptance).
   - Measure across multiple prompts/seeds and report wall/decode tok/s, MTP acceptance rate, and `E[committed]/step`.
2. **Decode — Code (`temperature=0.7` and `temperature=1.0`, thinking ON)** (`C=1` primary):
   - Maximize sustained code generation throughput (speculative acceptance, copy-drafts, step latency).
3. **Prefill (`4K`, `8K`, `16K` cold prompts, zero prefix cache hit)**:
   - Reduce TTFT and maximize cold prefill tok/s while preserving exact FITQ 2.0 A8/BF16 numerical accuracy (`cos >= 0.9999` vs FP64 FITQ reference; exact needle recall).

## Non-Negotiable Rules
- **Live Target & Launcher:** ALWAYS deploy live via **`NO_ANIM=1 ./start-flash-fitq-tp4.sh`** (`TP=4` on `spark5`–`spark8`, NFSv4.2 `:2053`, port `8888`, FP8 KV+Idx `1M` context, `5M` pooled KV tokens `NC_KV_POOL_PAGES=20480`, `MAX_SLOTS=8`, `HTTP_WORKERS=8`, `MAX_BATCH=10240`, `PCA-256` enabled). NEVER run `./scripts/start.sh`, `./start-flash-tp4.sh` without `FITQ=1`, or `./start-flash-fitq-tp2.sh`. NEVER use host `sudo`. NEVER disturb other containers (`glm53-tp2-nfs`, `nemochonk-flash-nfs`, `nemochonk-flash-tp4-nfs`, `nemochonk-flash-fitq-nfs`, `sparkDash`).
- **Memory Budget:** Preserve `5M` pooled FP8 KV (`20,480` pages), `1M` max context, `8` concurrent slots, and **`MemAvailable >= 12.0 GiB` on `spark5`** (currently `14.53 GiB` free on `spark5`, `19.2–20.5 GiB` on `spark6`–`8` — do NOT add permanent weight residency unless reclaiming equal/more RAM elsewhere).
- **Model-Profile Isolation:** Keep native `ModelProfile::NANO_95B` (TP=1), native lossless `NemoChonk-Flash-422B` (TP=4), and `FITQ2 TP=2` 100% intact. Gate FITQ2 TP=4 changes cleanly on `WeightQuantMode::FITQ2` / `tp_.world() == 4`.
- **Precision & Quality Preservation:** Keep FITQ 2.0 weights lossless to the FITQ 2.0 format (`fq3p5` routed MoE, `fq5` trunk/GDP/SMQA/shared, `fq6` indexer `wq_b` & `output.weight`, lossless Vision + MTP) and exact FP16 SMQA (`NC_SMQA_H32_FP8=0`) as default. Maintain FP64 FITQ2 reference parity (`cos >= 0.9999`). Always verify exact factual (`391, Paris, 2, 3, 5, 7, 11`), exact needle recall (`TITANIUM-ORCHID-8472`, `COBALT-FALCON-9134`, `CRIMSON-VECTOR-6219`), coherent `T=0.7` code, and coherent `T=1.0` thinking prose after every live deploy.
- **Build & Verification:**
  - **Stop live servers before heavy `make`/CUDA builds** to avoid OOM/page-cache pressure on GB10 unified memory.
  - Compile cleanly with `make -j$(nproc) TARGET=spark` (0 errors, 0 warnings, **0 register spills** on hot kernels).
  - All 57+ suites in `./build/test_kernels` MUST pass (`0 failures`); add unit tests for every new kernel.
  - Check `docker logs nemochonk-flash-tp4` on ALL 4 ranks (`spark5`–`spark8`) for zero CUDA/RDMA errors.
  - **Validate every candidate in cold, read-flushed, multi-layer live A/B runs** (alternating OFF/ON on the identical binary where applicable) — NEVER trust warm 1-layer microbenches or un-flushed `cudaMemsetAsync` sweeps.
- **Clean Revert Rule:** Rounds 1–23+ edits are uncommitted on top of `efa3b08` — **NEVER run `git checkout -- <file>`** to revert an experiment; snapshot files before editing! If an optimization does not deliver a clear, repeatable live speedup (or regresses quality/another bucket), revert cleanly and document why in the handoff.
- **Scope & Discipline:** Continue optimizing regularly from the latest `handoff_v*.md`, consultation notes, and live codebase (do NOT read `/home/zurih/Mia/KernelBrain`). Always keep **Decode and Prefill strictly separated** in your plan, profiling, measurements, and handoffs, and clearly record accepted wins, regressions, neutral results, reverted experiments, and changed defaults in `handoff_v*.md`.

## High-Leverage FITQ 2.0 TP=4 Frontiers (v24+, Strictly Split: Decode vs. Prefill)

### A. Decode (`C=1` prose `T=1.0` `~77–79 dec`, code `~80–81.5`, `C=2/4/8` `129.3 / 188.4 / 265.9 wall`)
1. **Unbiased `E[committed]/step` Lift (`C=1` & `C=2..8`):**
   - With `C=1` pinned near GB10's LPDDR5X byte floor (`~26.4–26.8 ms/step`) and 4-rank barrier skew ruled out, lifting unbiased acceptance at `d >= 1` (e.g., strictly offline-validated MTP depth `>= 1` recursive hidden-state corrector behind Gate 0a/0b, stronger code/prose copy-drafting or soft copy+MTP mixture validated offline first, or draft-head improvements with `TV = 0`) is the primary `C=1` lever.
2. **Concurrent Decode `C=4`/`C=8` `fitq_moe_w1/w2_a8_imma_kernel` & Graph/Kernel Micro-Efficiency:**
   - Now that `wait_unpack` is flattened (`-1.7 ms/step`), `fitq_moe_w1/w2_a8_imma_kernel` is ~63% of `C=8` step time (`~30 ms` of `47 ms`). Profile live `C=4`/`C=8` `nsys` traces to inspect `W1`/`W2` occupancy, expert deduplication/batching, and L2 eviction policy at `R = 12..16`.

### B. Prefill (`4K ~5,128`, `8K ~5,538`, `16K ~5,500` cold tok/s; Warm LCP `5.05×`)
1. **Fresh Sync-Free `nsys` Bottlenecks & Core Solo Kernels (`256×128×K128` Dense IMMA & `M64` MoE W1/W2 IMMA):**
   - Capture fresh sync-free `4K/8K/16K` traces after R23's GDP Owner-`wo` + Stage 3 train + `W1_M64` magic-add to expose the next solo gaps (`dense_ffn` `L0..L3` stripes, `QP_SMQA` KV+Idx AG vs H32 overlap, `256×128` epilogue/scheduling at `0` spills and `0 B` extra permanent RAM).
2. **Mixed-Load Prefill+Decode Tuning:**
   - Evaluate `NC_PREFILL_MIXED_CHUNK=2048` / adaptive quantum sizing on top of R23's `PrefillCursor` `use_seq_prefill` while checking decode p95/p99 ITL jitter.

## Proven Traps & Already-Retired Ideas (DO NOT RETRY)
- **NEVER pin `16–18 MiB` Persisting L2 on GB10** (collapses both prefill and decode; always keep `persist=0`).
- **NEVER add permanent weight residency that pushes `spark5 MemAvailable` below `12.0 GiB`** (currently `14.53 GiB` free).
- **Already-retired / proven-negative (R16–R23, DO NOT RETRY):** `256x128` / `W2_M64` `I2FP` magic-add; ungated 512-thr `wait_unpack` at `T <= 8`; Stage 3 `TRAIN_MACROS=4` or `2+13` split; 4-rank barrier skew; MoE M64 expert waves; `W2`-only `K128` / per-expert hybrid; `NC_STREAM_PRIO=0`; `W2StripeK32` block-128 sparsity (`0.000%`); rebuilding `nc_pca256.bin`; decode `shared_expert` side-stream overlap; `H32_FP8=1` as default; SMQA hybrid FP16-QK/FP8-PV or peeled `PV→QK`; `o_grouped` atomics; `reduce_og` `uint4`/streaming; `shared_expert || W2`; GDP `UBAR_MODE=2` / FP16 WY slab / pre-sync Q/K hoist; `NC_PREFILL_P2_SPLIT_PAIRS` override at `10240`; `d2` cliff gate at `C=5..8`; `SCHED_FIFO` proxy / `NC_PF_KB > 4096`; `s14_480` dense stripe split; 2-branch sibling trees at `T=1.0`; rejected-row draft prior; circular MTP `h_trunk(t+1)` oracle; TP=2 drafting knobs (`K=5`, `v7-multi K=4`, fitted stopping rule, `draft_temp`, `PCA_KLOC=2048`).
- **GB10 `sm_121a` landmines:** No register spills; no scalar global `atomicAdd`/`atomicOr` in hot loops; keep `128B/row` coalesced bursts; no FP64 in hot sampling; no `HOST_NUMA` cuBLAS GEMMs; no `.multicast::cluster` or `cp.async.cg...L2::cache_hint`; no `32-CTA` spinning collective gates (use `<<<1,32>>>` on high-prio stream); no `wide` BF16 attn `RS+AG+HC`.
