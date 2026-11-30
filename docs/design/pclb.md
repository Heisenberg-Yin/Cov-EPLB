# Predict-and-correct expert load balancing (PCLB)

Expert-parallel (EP) MoE layers run at the speed of their most loaded rank.
[Periodic EPLB](../serving/expert_parallel_deployment.md#expert-parallel-load-balancer-eplb)
rearranges experts from the load of thousands of steps, so it cannot follow a
request mix that changes from one batch to the next. PCLB
(`--enable-eplb --eplb-config '{"mode":"pclb"}'`) instead gives every EP rank
two redundant expert slots and re-places their experts on every prefill step:

- **Predict.** After the last MoE layer of a prefill step, a planner on a side
  CUDA stream folds each layer's exact routing histogram into a forecast of the
  next step, picks the replica moves that best relieve the most loaded rank,
  and pulls the new replicas' weights from their owners over NVLink while the
  step finishes.
- **Correct.** Before each MoE layer of the next prefill step, a router splits
  the tokens of each replicated expert between its home slot and its replica
  by the layer's actual histogram, so the forecast only decides where replicas
  are, not how many tokens they take.

The code is in `vllm/distributed/eplb/pclb/` (runtime, layout, settings and op
wrappers) and `csrc/moe/pclb/` (kernels).

## Expert layout

With `R` EP ranks and `E` routed experts, rank `r` holds its `EH = E / R` home
experts followed by two replica slots, `LP = EH + 2` physical experts per rank
and `P = R * LP` in total:

- the home slot of expert `e` is `(e // EH) * LP + e % EH`;
- replica `q = 2 * r + k` is slot `r * LP + EH + k`.

A replica that holds an expert homed on its own rank is idle: no router sends
tokens to it. The initial layout fills the two replica slots of every rank
with copies of its own first two experts, so PCLB starts out routing exactly
like static EP, and each rank loads only its own experts from the checkpoint.
`EplbState.build_initial_global_physical_to_logical_map(..., mode="pclb")`
builds this layout for all weight loaders. The EPLB logical-to-physical maps
list only home slots; PCLB maps the expert ids itself.

## Step protocol

`EplbState.prepare_forward` calls `PclbRuntime.begin_step` before every
forward pass. A pass is a balanced prefill step unless the stream is being
captured, it replays a full CUDA graph, or its largest token count over the
data-parallel ranks is below 2048 tokens (tensor-parallel EP) or 256 tokens
(data-parallel EP). The decision uses the DP-synchronized host counts, so all
ranks agree on it without a device synchronization.

### Prefill steps

1. `begin_step` advances two epochs. After decode steps it also clears the
   per-layer counts and republishes this rank's replica directory under the
   new epoch.
2. `BaseRouter._apply_eplb_mapping` calls the layer's `PclbLayer.map_ids`
   after routed-expert capture, so capture still records logical ids. The
   router rewrites `topk_ids` in place into physical slots and adds the layer's
   histogram to `cnt`:
    - **Tensor-parallel EP** (`pclb_route_tp`): every rank routes the same
      tokens. The kernel counts the layer, and its last CTA water-fills the at
      most `2R` replicas over loads counted in `block_m` tiles, as the grouped
      GEMM computes them, then publishes a threshold per replica. Every id
      then goes to the replica if a Weyl hash of its position and expert falls
      below the threshold. The result depends only on the histogram and the
      directory, so every rank routes identically without communication.
    - **Data-parallel EP** (`pclb_route_dp`): each rank publishes its local
      histogram on its symmetric board and reads its peers' histograms of the
      layer. It water-fills the global loads, then splits each moved expert's
      global quota `m` by prefix: rank `r` moves `floor(pa * m / H) -
      floor(pb * m / H)` of its tokens, with `pb` and `pa` the expert's token
      counts summed over the ranks before `r` and up to `r`, so the ranks move
      exactly `m` tokens together. It writes the global totals into `cnt` and a
      split table that decode steps reuse.
3. After the last MoE layer has enqueued its experts, the main stream records
   an event, the copy stream waits for it, and `pclb_plan_and_pull` runs on the
   copy stream:
    - The planner runs one CTA per balanced layer. It updates the forecast
      `ema = decay * cos^6 * ema + hist`, where `cos` is the cosine similarity
      of the old forecast and the new histogram, and rescales it to the step's
      token count.
    - Starting from the current replicas, it repeatedly takes the most loaded
      rank, picks the coldest replica slot on another rank (idle slots first)
      and tries that rank's best-fitting expert there. It evaluates each
      candidate with a fractional water-fill and, with tensor-parallel EP, a
      whole-expert model of the router. Of up to four accepted moves (at most
      two away from one rank) it keeps the prefix with the largest peak-load
      gain net of `swap_cost * cos^2` (at least `swap_cost_floor`) per move.
    - It commits the new replicas to `cur_all` (the replicated directory of all
      ranks' replicas) and `own_cur`, publishes this rank's directory entries
      tagged with the next epoch, and writes the pull plan.
    - The pull kernel copies the owners' home rows of every new replica into
      this rank's replica slots through peer pointers.
4. The copy stream records an event, and the first balanced MoE layer of the
   next prefill step makes the main stream wait for it.

### Decode steps

Decode steps are not balanced, and their routing is capturable in CUDA
graphs. With tensor-parallel EP they route every token home
(`pclb_route_home`). With data-parallel EP they reuse the split of the last
prefill step (`pclb_route_split`), snapped to whole-expert moves: an expert
keeps its replica if the split moved at least half of its tokens there and the
replica still holds it after the end-of-step plan. At the first decode step
after a prefill step, the main stream waits for the copy stream.

## Streams and races

- **Pull versus experts of the current step.** The pull overwrites replica
  slots that the current step's experts read, so the copy stream waits for an
  event recorded after the last MoE layer's experts are enqueued.
- **Next step versus pull.** The routers read `cur_all` and the experts read
  the new replica weights, so the first balanced layer of the next prefill step
  waits for the copy stream's event; later layers follow by stream order, and
  decode steps are ordered by the wait at the transition.
- **Peers.** Pulls read only home rows, which never change in PCLB mode
  because periodic rearrangement is off. With data-parallel EP, a router
  accepts a peer's directory entry only if it carries the current epoch, and a
  peer publishes its histogram only after its main stream waited for its own
  end-of-step work, so seeing the published epoch also means the peer's
  directory and replica weights are ready. If a peer does not publish a layer
  within 200 ms, the rank routes that layer home and drops its counts.
- **Tensor-parallel agreement.** All ranks plan from identical counts, so they
  compute identical plans without communication.
- **Shared workspace.** All layers share one router workspace. This is safe
  because the routers run in order on the main stream and restore its zeroed
  parts.
- **CUDA graphs.** `pclb_route_home` and `pclb_route_split` are graph-safe.
  `pclb_route_tp`, `pclb_route_dp` and `pclb_plan_and_pull` take per-launch
  host values (a barrier generation or epochs) that a replayed graph would
  repeat, so they raise while the stream is being captured, and `begin_step`
  never balances a captured pass. PCLB therefore keeps only decode-only full
  CUDA graphs (`FULL_DECODE_ONLY` or `NONE`).
- **Quiescing.** Before the model runner synchronizes the device or frees
  cached memory outside a forward pass, `EplbState.quiesce` makes the current
  stream wait for in-flight copies.

## Memory

At startup, `PclbRuntime` moves the expert tensors of every MoE layer in place
into one symmetric-memory allocation per layer, which every EP rank can
address. The model keeps its tensor objects: they and their aliases are
re-pointed with `Tensor.set_`, and the old storage is freed layer by layer.
The pull addresses the slabs through two pointer tables: the base of every
rank's slab per layer and tensor, and the addresses of this rank's two replica
rows.

Each rank also allocates a symmetric board of int32 words, which the planner
and the data-parallel router address on the device:

| Region | Offset (words) | Size (words) |
| ------ | -------------- | ------------ |
| Header | 0 | 16 |
| Reserved | 16 | `4 * NL * E` |
| Done flags | `16 + 4 * NL * E` | `NL` |
| Replica directory, int64 `[2, NL, 2]` | `dir = (done + NL + 1) & ~1` | `8 * NL` |
| Data-parallel histograms `[2, NL, E]` | `(dir + 8 * NL + 3) & ~3` | `2 * NL * E` |
| Data-parallel epochs `[NL]` | histograms + `2 * NL * E` | `NL` |

`NL` is the number of MoE layers. A directory entry is `(epoch << 32) |
expert`, double-buffered by epoch parity, and so are the histograms. Nothing
uses the reserved region; the kernels still place the later regions after it.

## Ops

The kernels register in `torch.ops._moe_C` for the SM100 family and CUDA 12.9
or newer. They are built for 8 EP ranks with 256 or 384 routed experts, which
`pclb_supported(R, E)` reports; tensor-parallel EP supports 256 routed experts
only.

| Op | Used by | Graph-safe |
| -- | ------- | ---------- |
| `pclb_route_home(topk_ids, home_map)` | tensor-parallel decode steps, unbalanced layers | yes |
| `pclb_route_split(topk_ids, split_row, cnt_row, ep_size)` | data-parallel decode steps | yes |
| `pclb_route_tp(topk_ids, cur_all_row, cnt_row, workspace, block_m, mtile)` | tensor-parallel prefill steps | no |
| `pclb_route_dp(topk_ids, board_ptrs, split_row, cnt_row, workspace, rank, layer, num_layers, board_epoch, dir_epoch, block_m, min_quota, timeout_us)` | data-parallel prefill steps | no |
| `pclb_plan_and_pull(cnt, ema, own_cur, cur_all, plan, stats, scratch, own_dir, mirror_ptrs, dst_ptrs, slot_nbytes, rank, active_layers, next_dir_epoch, block_m, mtile, whole_expert, min_quota, swap_cost, swap_cost_floor, ema_decay)` | end of each prefill step, on the copy stream | no |

Settings that are not in `EPLBConfig.pclb` are fixed by the EP mode:

| Setting | Tensor-parallel EP | Data-parallel EP |
| ------- | ------------------ | ---------------- |
| Prefill threshold (largest DP rank) | 2048 tokens | 256 tokens |
| Load granularity (`block_m`) | 128 tokens | 16 tokens |
| Loads counted in `block_m` tiles | yes | no |
| Whole-expert planner model | yes | no |
| Peer timeout | — | 200 ms |

`tests/kernels/moe/pclb_reference.py` holds CPU references of all kernels,
which the kernel tests compare against.

## Observability

With `VLLM_NVTX_SCOPES_FOR_PROFILING=1`, PCLB wraps its host work in NVTX
ranges: `pclb.begin_step`, `pclb.route[<layer>]` and the end-of-step launch
`pclb.plan_and_pull`; otherwise the hot path only tests a precomputed flag.
The names of all PCLB kernels start with `pclb_`.

With `log_balancedness`, rank 0 logs the planner counters (planned layers,
layers that kept their replicas, expert copies, published directory entries
and replica slots left in place) every `log_balancedness_interval` steps,
read back from the device without a host synchronization.
