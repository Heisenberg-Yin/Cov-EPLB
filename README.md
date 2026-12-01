<div align="center">

# vLLM-PCLB

### Predict-and-Correct Dynamic Expert-Parallel Load Balancing for MoE Serving

[![Platform](https://img.shields.io/badge/Platform-NVIDIA%20Blackwell%20(SM100)-76B900?style=flat-square&logo=nvidia)](https://developer.nvidia.com/)
[![CUDA](https://img.shields.io/badge/CUDA-12.9%2B-0071C5?style=flat-square)](https://developer.nvidia.com/cuda-toolkit)
[![Engine](https://img.shields.io/badge/Engine-vLLM%20V1-blueviolet?style=flat-square)](https://github.com/vllm-project/vllm)
[![CUDA Graphs](https://img.shields.io/badge/Decode-Full%20CUDA%20Graph%20Safe-brightgreen?style=flat-square)](#33-decode-step-roofline-aware-whole-expert-rebalancing)

</div>

---

**PCLB** (`--enable-eplb --eplb-config '{"mode":"pclb"}'`) is an online Expert-Parallel (EP) load balancer for Mixture-of-Experts (MoE) trining and inference in vLLM.

In EP serving, every MoE layer runs at the speed of its most loaded GPU. **Periodic EPLB** rearranges experts every few hundred to few thousand steps from coarse historical averages—too slow to track per-batch domain shifts and prone to heavy migration stalls, while **static replication** wastes memory and breaks sparse weight locality on low-batch decode.


## 1. Why PCLB?

All GPUs share a fixed physical layout of `LP = E/R + 2` slots per MoE layer inside one symmetric NVLink buffer: `E/R` **immutable home slots** plus **2 dynamic replica slots** updated asynchronously over NVLink with zero extra peak HBM.

### 2.1 Prefill: Predict + Correct

Prefill is compute-bound and shifts expert hotspots across prompts every few steps. PCLB decouples **placement (*Predict*)** from **routing (*Correct*)** so a wrong forecast can never over-route tokens onto a busy GPU:

1. **Predict (after each chunk's final MoE layer, on `copy_stream`):** One CTA per layer computes the consecutive-chunk histogram cosine similarity $\cos\theta$ to gate both EMA decay and swap cost:

$$
\text{ema} \leftarrow \gamma \cos^{6}\theta \cdot \text{ema} + h
$$

$$
\text{swap\_cost}_{\text{eff}} = \max\!\left(\text{floor},\; \text{swap\_cost} \cdot \cos^{2}\theta\right)
$$

Steady traffic stays smooth and avoids thrashing, while a domain/prompt shift collapses $\cos^{6}\theta \to 0$, flushing stale history to converge in **1 chunk**. An $O(1)$ greedy pass then picks new replicas to relieve the peak GPU ($\le 4$ swaps/layer, fanout $\le 2$), scoring eviction victims by:

$$
\text{score}_{\text{evict}} = L_{\text{rank}} + 2 \cdot \text{flow}
$$

so idle slots ($\text{flow} = 0$) on cold GPUs are always claimed first.

2. **Async Idle-SM Pull (hidden between chunks):** Immediately after Predict, a single batched kernel pulls newly placed weights from owners' immutable home rows over NVLink via streaming `int4` loads/stores (`0.44–0.88 ms` total across all layers). The compute stream only synchronizes with `copy_stream` before Layer 0 of the *next* chunk, fully hiding the pull inside the **10×–32×** wider inter-chunk gap (LM head, sampling, scheduling, next attention).

3. **Correct (per MoE layer on the next chunk):** Before running MoE at layer $l$, PCLB counts the *exact* `topk_ids` of the current chunk in shared memory and water-fills overflow tokens from overloaded GPUs onto whichever $\le 16$ predicted replicas are now resident on colder GPUs—ensuring forecast errors can never over-route tokens.
   - **TP=8 (`pclb_route_tp`):** Every GPU sees the full batch locally and routes independently with deterministic Weyl hashing (`block_m = 128` GEMM tiles)—**0 cross-rank communication**.
   - **DP=8 (`pclb_route_dp`):** GPUs write local histograms to an epoch-tagged NVLink peer board (`200 ms` timeout-safe), read all peers, and split overflow with **prefix-conserved integer quotas**:

     $$
     q = \left\lfloor \frac{p_a \cdot M}{H} \right\rfloor - \left\lfloor \frac{p_b \cdot M}{H} \right\rfloor
     $$

     so that the total moved tokens across all peers equal $M$ exactly.
     
     
### 2.2 Decode: Roofline Whole-Expert Rebalancing + Full CUDA Graph (HBM Weight-Bound)

At small decode batch sizes (`B_global = 48–64`, `6–8` tokens/GPU on DP=8), MoE latency is often dominated by **streaming active expert weights from HBM** rather than FLOPs. Splitting a warm expert across two GPUs duplicates its HBM weight read (`2×` traffic — which is why uniform Round-Robin Oracle regresses by **+31%** on 57 MB `Inkling-FP8`). Moreover, decode executes inside `FULL_DECODE_ONLY` CUDA Graphs with zero host sync and zero graph recapture:

1. **Whole-expert conservation (no fractional split):** Instead of splitting an expert's tokens, PCLB moves **100%** of a chosen expert's tokens from its overloaded home GPU to a colder GPU's replica slot. The home GPU receives `0` tokens for that expert and skips loading its weights completely, keeping total HBM weight reads strictly `1×`.
2. **Poisson-exact Roofline cost model:** Every `K = 32–64` steps (at the boundary between CUDA Graph replays), `pclb_plan_and_pull_decode` evaluates each expert with `cost_K(e) = g_e + K · w_act · (1 − exp(−g_e / K))`, balancing token load (`g_e`) against expected active-expert HBM weight reads (`w_act`). `decode_active_weight` scales directly with physical expert slot size: `0` for `DeepSeek-V4.1` (`18.8 MB` NVFP4, token-load bound), `25–35` for `Hy-4` (`36.3 MB` FP8, hybrid), and `100` for `Inkling-FP8` (`57.0 MB` FP8, HBM weight-BW bound).
3. **Topology-split Full CUDA Graph routing:**
   - **TP=8 (`Inkling-FP8`):** Every rank holds the full global batch locally. Inside the CUDA Graph, `pclb_route_tp_decode_kernel` (`4.17 µs/L`, `REG:32, STACK:0`, **0 NVLink**) runs live 1-CTA SMEM whole-expert Roofline balancing over `cur_all[l]` on every step—staying immune to ~957 interleaved prefills that starve static LUTs.
   - **DP=8 (`Hy-4`, `DS-V4.1`):** Real `8× B200` ablations showed per-layer NVLink barriers inside DP decode cost `+0.80 ms/step`. DP decode therefore stays **zero-barrier** in-graph (`pclb_route_home_count`, `1.54–1.59 µs/L`), looking up a fixed-address `decode_lut[l][e]` while accumulating per-expert counts.
4. **In-place boundary refresh & P→D eviction guard:** Every `K` steps between graph replays, `pclb_plan_and_pull_decode` pulls updated whole-expert weights over NVLink and updates `cur_all` and `decode_lut` **in place** at fixed tensor addresses (**0 graph recapture**). On `Prefill → Decode` transitions, a zero-host-sync guard preserves surviving decode replicas across single-request arrivals, and snaps immediately if prefill evicted `≥ 2` decode replicas during a domain shift.

---
  ```bash
  pytest tests/kernels/moe/test_pclb_ops.py \
         tests/distributed/test_eplb_pclb.py \
         tests/distributed/test_eplb_utils.py
  ```
