You are optimizing the bare-metal C++17 / CUDA 13.0 (`sm_121a`) engine in `/home/mia/models/NemoChonk-Flash` for **`Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw`** running **TP=2 across 2× NVIDIA DGX Sparks (`spark1` + `spark2`)** connected via dual-rail 200G ConnectX-7 RoCE v2 (`rocep1s0f1` + `roceP2p1s0f1`, GID=3).

> **Note on Handoff History:** `handoff_v14.md` is the last **TP=2** handoff (`binary 87cadbb3a5d6`), while `handoff_v15.md`–`handoff_v28.md` document later **TP=4** rounds up to the currently deployed binary (`c20cecc981bc`). Read **both** `handoff_v14.md` and the latest `handoff_v*.md`, and always capture a **fresh live TP=2 baseline** before comparing candidates.

## Primary Objectives (Ranked)
1. **Decode — Prose (`temperature=1.0`, thinking ON)** (`C=1` primary + `C=2`/`C=4` check):
   - Target sampling MUST remain **100% mathematically unbiased** (`TV = 0`; never distort the `T=1.0` target distribution to inflate MTP acceptance).
   - Measure across multiple prompts/seeds and report wall/decode tok/s, MTP acceptance rate, and `E[committed]/step`.
2. **Decode — Code (`temperature=0.7` and `temperature=1.0`, thinking ON)** (`C=1` primary):
   - Maximize sustained code generation throughput (speculative acceptance, copy-drafts, step latency).
3. **Prefill (`3.0K`, `3.5K`, `7.0K`, `13K+` cold prompts, zero prefix cache hit)**:
   - Reduce TTFT and maximize cold prefill tok/s while preserving exact FITQ 2.0 A8/BF16 numerical accuracy (`cos >= 0.9999` vs FP64 FITQ reference; exact needle recall).

## Non-Negotiable Rules
- **Live Target & Launcher:** ALWAYS deploy live via **`NO_ANIM=1 ./start-flash-fitq-tp2.sh`** (`TP=2` on `spark1` rank 0 + `spark2` rank 1, NFSv4.2 `10.80.0.1:2053`, port `8888`, `MAX_SEQ_LEN=131072`, `NC_KV_POOL_PAGES=2048` / `524,288` pooled FP8 KV tokens, `MAX_SLOTS=4`, `MAX_BATCH=4096`, `PCA-256` enabled). NEVER run `./scripts/start.sh`, `./start-flash-tp4.sh` without `FITQ=1`, or `./start-flash-fitq-tp4.sh`. NEVER use host `sudo`. NEVER disturb other containers (`nemochonk-flash-tp4-nfs`, `nemochonk-flash-fitq-nfs`, `nemochonk-flash-422b-a24b-preview-pin`, `nemochonk-flash-422b-a24b-preview-fitq2-3-5bpw-pin`, `portainer`).
- **Memory Budget:** Preserve `524,288` pooled FP8 KV tokens (`2,048` pages), `131,072` max context, `4` concurrent slots, and **`MemAvailable >= 12.0 GiB` on BOTH ranks** (current live baseline: `spark1` rank 0 = `97.14 GiB` GPU resident / **`13 GiB` MemAvailable**, `spark2` rank 1 = `93.62 GiB` GPU resident / **`20 GiB` MemAvailable** — do NOT add permanent weight/shadow residency unless reclaiming equal or more RAM elsewhere).
- **Model-Profile Isolation:** Keep native `ModelProfile::NANO_95B` (TP=1), native lossless `NemoChonk-Flash-422B` (TP=4), and `FITQ2 TP=4` 100% untouched. Gate FITQ2 TP=2 changes cleanly on `WeightQuantMode::FITQ2 && tp_.world() == 2` (or `experts.is_fitq2`).
- **Precision & Quality Preservation:** Keep FITQ 2.0 checkpoint weights lossless to the FITQ 2.0 format (`fq3p5` routed experts, `fq5` trunk/GDP/SMQA/shared, `fq6` indexer `wq_b` & `output.weight`, lossless BF16/MXFP4 Vision + MTP) and exact FP16 SMQA (`NC_SMQA_H32_FP8=0`) as default. Maintain FP64 FITQ2 reference parity (`cos >= 0.9999`). Always verify exact factual (`391, Paris, 2, 3, 5, 7, 11`), math (`x^2(3 ln x + 1), 65536, W`), exact needle recall (`AMBER-COMPASS-4129`, `TITANIUM-ORCHID-8472`, `COBALT-FALCON-9134`, `CRIMSON-VECTOR-6219`), coherent `T=0.7` code, and coherent `T=1.0` thinking prose after every live deploy.
- **Build & Verification:**
  - **Stop live servers before heavy `make`/CUDA builds** to avoid OOM/page-cache pressure on GB10 unified memory.
  - Compile cleanly with `make -j$(nproc) TARGET=spark` (0 errors, 0 warnings, **0 register spills** on hot FITQ kernels).
  - All `61/61` suites in `./build/test_kernels` MUST pass (`0 failures`); add unit tests for every new FITQ kernel.
  - Check `docker logs nemochonk-flash-tp4` on **BOTH** `spark1` and `spark2` for zero CUDA/RDMA errors (current healthy RDMA baseline: rank 0 `16.1 µs` 11 KiB AR / `15.5 µs` 44 KiB AR / `21.4 GB/s` 46 MiB RS+AG; rank 1 `14.7 µs` / `15.4 µs` / `21.6 GB/s`).
  - **Validate every candidate in cold, read-flushed, multi-layer live A/B runs** (alternating OFF/ON on the identical binary where applicable) — NEVER trust warm 1-layer microbenches or un-flushed `cudaMemsetAsync` sweeps.
- **Clean Revert Rule:** Rounds 1–28 edits are uncommitted on top of `efa3b08` — **NEVER run `git checkout -- <file>`** to revert an experiment; snapshot files before editing! If a change does not deliver a clear, repeatable live speedup (or regresses quality/another bucket), revert cleanly and document why in the handoff.
- **Scope & Discipline:** Always keep **Decode and Prefill strictly separated** in your plan, profiling, measurements, and handoffs, and clearly record accepted wins, regressions, neutral results, reverted experiments, and changed defaults in `handoff_v*.md`.

## High-Leverage FITQ 2.0 TP=2 Frontiers (Strictly Split: Decode vs. Prefill)

Last measured TP=2 reference (`handoff_v14.md`, re-baseline on current binary `c20cecc981bc`):
- **Decode:** Prose `T=1.0` `C=1` `46.11 dec` (`E[c]=2.095`), Code `T=0.7` `47.02 dec`, Code `T=1.0` `45.46 dec`, Greedy `58.12 dec`, `C=2` `76.02 wall / 79.66 sum`, `C=4` `107.01 wall / 113.92 sum`.
- **Cold Prefill:** `3.0K` `2,074 tok/s`, `3.5K` `2,145 tok/s`, `7.0K` `2,111 tok/s`, `13K` `2,110 tok/s` (`T=4096` Ch1 `2,301 tok/s` = `1,780 ms`: `moe 1,112 ms`, `gdp 218 ms`, `shared 188 ms`, `smqa 95 ms`, `dense 87 ms`, `other 78 ms`).

### A. Decode (`C=1`..`C=4`, Unbiased `TV = 0`)
1. **Per-Stage Live `nsys` Breakdown (`R=3, 4, 5, 6`):** Pinpoint exact µs in 36L `fq3p5` MoE `W1`/`W2` (wave quantization, persistent CTA scheduling, `L2` prefetch), 36L `fq5` trunk (fusing `fitq_rot_out_bf16` into `fitq_a8_imma_splitk_kernel` epilogue), `fq6 lm_head`, 2-rank CX7 RDMA collectives, and the 3–4× MTP draft chain.
2. **MTP Draft Step Latency (`~4.2–4.6 ms/draft`):** Cutting `0.8–1.0 ms` per draft saves `2.5–4.0 ms/cycle` across every decode bucket and concurrency level and lowers marginal `c2..c5`.
3. **TP=2 Port Check of R16–R28 Wins:** Verify which TP=4-gated wins in `c20cecc981bc` (e.g., `256×128` tail opt, `W1/W2 M64`, `OG10`, `Split AR#1` + `UseNodePriority`, `QP_SMQA`, `fused_ar_wide` / `wide_vec4`) apply cleanly to `TP=2` without hurting `spark1 MemAvailable` (`13 GiB` free — `+1.0 GiB` above the `12.0 GiB` floor).
4. **PCA Shortlist Miss Check (Offline):** R28 measured a `1.73%` `d=0` shortlist miss gap between exact 262K vocab and PCA-256 (`K_local=1024`). Test offline whether a cheap 2-tier shortlist / `top_per_tile` adjustment recovers `>= 0.5%` acceptance for less than its rerank cost (keep `nc_pca256.bin` untouched).

### B. Prefill (`3K–13K+` Cold)
1. **Routed MoE `fq3p5` Prefill (`~62.5%` of Ch1 time):** Zipf heavy-expert load balancing (splitting heavy experts across `N`-tiles / dynamic work-stealing between `W1` and `W2`), checking `M64` / `OG10` behavior at `TP=2` (`256` local experts/rank instead of `128`), and `shared` vs MoE straggler tail overlap.
2. **`dense` (`4L`), `other`, and `SMQA` (`H=16` at TP=2):** Profile remaining unfused quant/rot/router/norm launches in `other`, check `dense` wide-fusion & `K128` coverage, and verify `QP_SMQA` / continuous `S=2` RDMA overlap at `T=4096`.

## Already Landed & Proven Traps (DO NOT REDO / DO NOT RETRY)
- **Already landed (R9–R14, do NOT re-implement):** Direct-from-FITQ2 A8 `s8 × s8` IMMA prefill GEMM, `uint8_t` PCA rerank shadow (`704 MiB`), Option-C `K128` shadows (`1.17 GiB`, 47 matrices), `GDP WY Prep v2`, `fitq_wide_write_read_rmsnorm_a8_kernel`, `wide_write_dual_read_rmsnorm_vec4_kernel`, deterministic local `min_p` prefilter in `pca_dist_pack_pairs_kernel`, joint-survival `V6_COND`/`v7-multi`, continuous `S=2` prefill RDMA pipeline.
- **Proven traps (DO NOT RETRY):**
  - **NEVER pin `16–18 MiB` Persisting L2 on GB10** (`NC_GDP_WY_PERSIST=1` collapsed prefill to `1,430 tok/s`; always keep `persist=0`).
  - **NEVER exceed `spark1 MemAvailable < 12.0 GiB`** (currently `13 GiB` free).
  - Rebuilding `nc_pca256.bin` (BF16 sidecar matches `fq6` `cos = 0.999988`, already skipped); `NC_FITQ2_PCA_KLOC=2048` (regressed `C=1` and `C=2`); `choose_decode_n128_split_k` `sk=3`; `H32_FP8=1` default; `W2StripeK32` block-128 sparsity; decode `shared_expert` side-stream overlap; MoE M64 expert waves; `NC_STREAM_PRIO=0`; `256x128`/`W2_M64` `I2FP` magic-add; post-MTP linear/MLP correctors (Arm A0) and session residual bias (Arm D); circular MTP oracle; tree/sibling drafts; permanent INT8 shadows beyond `sym_cap`.
- **GB10 `sm_121a` landmines:** No register spills; no scalar global `atomicAdd`/`atomicOr` in hot loops; keep `128B/row` coalesced bursts; no FP64 in hot sampling; no `HOST_NUMA` cuBLAS GEMMs; no `.multicast::cluster` or `cp.async.cg...L2::cache_hint`; no `32-CTA` spinning collective gates (use `<<<1,32>>>` on high-prio stream).
