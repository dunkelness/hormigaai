# Research synthesis: what others proved, what HormigaAI mixes

Santos independently arrived at the same core problem: monster models do not fit local disk/RAM, so weights must be mapped, chunked, cached and fetched only when needed.

## Known lines of work

- **llama.cpp mmap:** GGUF weights page from SSD through the OS. Passive tier, simple and effective.
- **llama.cpp `--cpu-moe`:** routed experts stay in CPU/system memory while attention can use GPU. Experts in RAM, disk passive.
- **LLM in a Flash (Apple):** flash-resident weights, sparsity prediction, windowing and bundling.
- **PowerInfer / PowerInfer-2:** hot/cold neurons, power-law activation, overlap I/O and compute.
- **MoE-Infinity:** activation tracing, expert cache and prefetch on personal machines.
- **Fiddler / KTransformers:** compute experts where they live on CPU instead of moving weights.
- **EdgeMoE / Eliseev & Mazur:** statistical or next-layer-gate prediction of experts.
- **HOBBIT / mixed precision:** load experts at different precision by importance.
- **Recent SSD streaming engines:** explicit NVMe expert streaming, per-layer LRU, next-layer routing prediction.

## Bottlenecks

1. **Prefill:** many prompt tokens touch almost all experts. Decode streaming tricks degenerate during long prefill.
2. **Cold misses:** network/SSD latency dominates if cache hit rate is low.
3. **Placement:** where experts live matters more than small prefetch gains.
4. **Cache replacement:** profile heat beats naive LRU.
5. **Precision:** mixed precision can cut bytes with small quality loss.
6. **Compute placement:** sometimes compute on CPU where weights are, instead of moving them to GPU.
7. **Disk capacity:** DeepSeek-V4.1 smallest GGUF found was about 233 GB; local download is impossible for many users.

## HormigaAI mix

- Menu-first automatic UX for non-experts.
- Remote GGUF map by HTTP Range before downloading.
- RAM reserved for context/operations; bounded hot weights.
- Dynamic cache by frequency, recency, size, transitions and profile.
- SSD chunk store with admission policy: cold one-off chunks do not evict hot profile experts.
- Precision by importance: critical Q8/FP16, hot Q4/Q5, warm Q3/Q4, cold IQ1/IQ2 or remote-only.
- llama.cpp Settings AUTO: mmap, mlock off, cpu-moe, KV quantization, context/thread/batch tuning.
- Correctness-first agent harness: files, commands, verification.
- Honest benchmarks separating prefill and decode, RAM/swap, SSD/network bytes and cache hits.

## Next engineering steps

1. Split-GGUF remote map across all shards.
2. Router trace patch in llama.cpp.
3. Explicit expert cache inside inference.
4. CDN chunk fetch during generation with chunk store admission.
5. Next-layer gate prediction and transition prefetch.
6. Mixed-precision expert packs from source precision.
7. Profile packs learned from real use.
