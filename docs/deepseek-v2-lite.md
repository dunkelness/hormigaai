# DeepSeek-V2-Lite notes

DeepSeek-V2-Lite is the first HormigaAI target because it is a real MoE model that can plausibly fit the development hardware.

Relevant architecture:

- 27 layers
- Hidden size 2048
- Layer 0 dense
- Layers 1-26 MoE
- 64 routed experts per MoE layer
- 6 routed experts active per token
- 2 shared experts always active
- Expert intermediate size 1408
- 15.7B total parameters, about 2.4B active per token

## Expert size arithmetic

Each routed expert has gate, up and down matrices:

- gate: 2048 × 1408
- up: 2048 × 1408
- down: 1408 × 2048

That is about 8.65M parameters per expert. At Q4-like precision, roughly 5 MB per expert.

Per token: 26 MoE layers × 6 experts = 156 routed experts. If all were cold on SSD, the model would need to read roughly 800 MB per token just for routed experts. Therefore SSD streaming alone is not enough; cache locality is the core problem.

## GGUF warning

Use a recent conversion. Check for `attn_k_b` and `attn_v_b` tensors. Older DeepSeek conversions with only `attn_kv_b` may fail to use compact MLA KV cache and can waste several GiB at long context.

Run:

```bash
python3 tools/inspect_gguf.py model.gguf --experts --json experts.json
```
