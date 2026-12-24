# HormigaAI v0.1 architecture

## Goal

Run DeepSeek-V2-Lite on a Mac mini M1 with 16 GB RAM, with controlled resident memory, exact output, and measurable expert-cache behavior.

## Components

1. **GGUF inspector** (`tools/inspect_gguf.py`)
   - Parses GGUF header, metadata and tensor info.
   - Builds an expert index: layer, expert, gate/up/down offsets and byte sizes.
   - Checks DeepSeek MLA tensor layout.

2. **Router trace**
   - Patch llama.cpp to record layer, token position and selected experts.
   - Must not change model output.

3. **Expert arena**
   - Reorder routed experts so each expert is contiguous: gate, up and down together.
   - Align each expert to 16 KiB for Apple Silicon pages.

4. **Expert cache**
   - Explicit RAM budget in MiB.
   - LRU first; LFU and domain profiles later.
   - Metrics for hits, misses, evictions and estimated SSD bytes.

5. **Prefetch**
   - Start with temporal locality: experts used by the previous token.
   - Later test next-layer router prediction and domain profiles.

## Non-goals for v0.1

- Training a router.
- Pruning experts.
- Converting dense models to MoE.
- Supporting every MoE architecture.
- A graphical interface.

## Success criteria

- Runs on M1 16 GB with 4096 context without sustained swap.
- Exact-mode output matches upstream llama.cpp.
- Metrics are complete and reproducible.
- At least one measurable improvement: resident RAM, decode speed, time to first token, or SSD bytes read.
