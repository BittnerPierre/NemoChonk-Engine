You are optimizing the bare-metal C++17 / CUDA 13.0 (`sm_121a`) engine in `/home/zurih/models/NemoChonk-Flash` for **`mistralai/NemoChonk-Flash-422B-A24B-Preview`** running **TP=4 across 4× NVIDIA DGX Sparks (`spark5`–`spark8`)** connected via dual-rail 200G ConnectX-7 RoCE v2 (`rocep1s0f1` + `roceP2p1s0f1`).

## Primary Objectives (Ranked)
1. **Decode — Prose (`temperature=1.0`, thinking ON)** (`C=1` primary + `C=2`/`C=4` concurrency check):
   - Target sampling MUST remain **100% mathematically lossless and unbiased** (never distort the `T=1.0` target distribution to inflate acceptance).
   - Measure across multiple prompts/runs and report both wall/decode tok/s, MTP acceptance rate, and `E[committed]/step`.
2. **Decode — Code (`temperature=0.7` and `temperature=1.0`, thinking ON)** (`C=1` primary):
   - Maximize sustained code generation throughput (including speculative draft acceptance, copy-drafts, and step latency).
3. **Prefill (`3.5K`, `8K`, `16K` cold prompts, zero prefix cache hit)**:
   - Reduce TTFT and maximize cold prefill tok/s under **strictly lossless Track A**.

## Non-Negotiable Rules
- **STRICTLY LOSSLESS TRACK A ONLY:** Never enable or suggest lossy activation/weight quantization (`NC_DENSE_PREFILL_MX8` must stay `0`, `NC_MOE_PREFILL_QMMA` must stay `0`, no weight requantization, no lossy expert routing/OEA). Every optimization must preserve native checkpoint precision and exact unbiased sampling.
- **Model-Profile Isolation:** Keep `ModelProfile::NANO_95B` (TP=1) 100% untouched. All Flash TP=4 optimizations must be gated cleanly under `is_flash_tp` / `tp_.active()`.
- **Build & Verification:**
  - Compile cleanly with `make -j$(nproc) TARGET=spark` (0 errors, 0 register spills on hot kernels).
  - All 33 suites in `./build/test_kernels` MUST pass (`0 failures`); add unit/RDMA self-tests for every new kernel or collective.
  - Deploy live across all 4 Sparks via `NO_ANIM=1 ./start-flash-tp4.sh` (NEVER `./scripts/start.sh`, NEVER host `sudo`, NEVER touch other containers like `glm53-tp2-nfs` or `nemochonk-flash-nfs`).
  - Verify live coherence (`T=0.0` factual sanity + `T=0.7` code + `T=1.0` thinking prose + `3.5K/8K/16K` cold prefill) and check logs on all 4 ranks (`spark5`–`spark8`) for zero CUDA/RDMA errors.
- **Clean Revert Rule:** If an optimization does not deliver a clear, repeatable live speedup (or regresses any target bucket or coherence), revert it cleanly and document why in the handoff.

## High-Leverage Strictly Lossless Frontiers to Explore
- **Decode (`T=1.0` thinking prose & code):**
  - **Distributed Non-Greedy Sampling & Block-Verify (`T > 0`)**: Right now `T == 0` uses 8-byte sharded argmax, while `T > 0` (`prose T=1.0`, `code T=0.7`) STILL gathers `768 KiB` (×3 MTP draft) + `3 MiB` (4-row verify) of FP32 logits over RDMA to Rank 0 every verify cycle! Distributed Gumbel-max / certified top-K / sharded sparse draft+verify eliminates 5+ MiB of RDMA traffic AND 4× Rank-0 logit scans on EVERY `T > 0` step!
  - **4-Rank MTP CUDA Graphs** (`forward_mtp_lanes` + sharded draft LM head captured in a single 4-rank lockstep graph, eliminating 3× TCP control hops + eager launch jitter per verify cycle!).
  - **Extend 4-Rank Trunk CUDA Graphs to `long_ctx > 2048` and `C=2..C=4` multi-stream batches** (currently captured only for `!long_ctx` `<= 2048`).
  - **Increase `E[committed]/step` at `T=1.0` losslessly** (coupled Gumbel-max drafting, sibling/tree verification, draft temperature/min_p calibration, faster MXFP4 draft head, copy-draft wide verify).
  - **Decode Kernel & Collective Roofline**: Reduce 11 KiB RDMA AR latency (`23–26 µs` -> `~12–16 µs` like `dsgx10`), tune `NC_RDMA_L2PF_KB` & prefetch targets (prefill next-layer weights + MoE router/down_proj), eliminate any remaining replicated weight reads (`wq_a`/`idx_wk_wproj`/router gate), check `STACK:0` & occupancy on Flash GEMV/MoE kernels (`dim=5632`, `L=1536`, `H=1792`).
- **Prefill (`3.5K–16K` strictly lossless Track A BF16):**
  - **Pipelined / Multi-Slot Direct-RDMA RS+AG** (overlap GPU staging/reduction of chunk `i+1` with CX7 RDMA wire transfer of chunk `i`, pushing `11.5 GB/s` -> `15–18+ GB/s` algbw!).
  - **Larger Prefill Macro-Chunk (`--max-batch 8192`)** to amortize the `50.8 GB/rank` 512-expert weight stream over 2× more tokens per chunk for 8K–16K prompts.
  - **Faster Strictly Lossless BF16 MoE (`moe_mxfp4_tc_v2_tiles_kernel` W1 + `moe_w2_kmajor_bf16_tc_tiles_kernel` W2)** and **10-Head Flash GDP WY Prefill** (`src/kernels/gdp_kernels.cu`).
