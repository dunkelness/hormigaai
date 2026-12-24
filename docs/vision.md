# HormigaAI vision

HormigaAI is not “another Ollama”. It is a memory-hierarchy runtime for MoE models on ordinary machines.

## Core idea

A huge MoE model should not require a huge machine for every use. Most weights are routed experts. A given user, language, domain and session heats only part of them.

HormigaAI adapts the model to the device:

- **8 GB laptop:** small context, resident base, tiny hot cache, SSD/network cold experts, no swap.
- **16 GB Mac mini / laptop:** DeepSeek-V2-Lite class MoE with RAM expert cache and SSD arena.
- **32 GB creator machine:** larger MoE mostly resident, SSD for cold experts.
- **64-128 GB workstation:** most experts resident; SSD/network become archive, sharing and multi-model layers.
- **NVIDIA:** attention/router/KV and hot experts in VRAM; colder experts in RAM, SSD or network.
- **Android/Termux later:** same planner, smaller models, strict storage budget.

## Storage hierarchy

1. VRAM or unified-memory hot set.
2. RAM expert cache.
3. SSD expert arena: contiguous, aligned expert packs.
4. Network cold tier: HTTP Range fetches from Hugging Face or a mirror.

If the model fits on disk, local SSD wins. If it does not, HormigaAI can still index it remotely, fetch the GGUF header by range, download the resident base and hot packs, and request cold experts only when routed.

Network streaming will lose time. It still democratizes access: a user without terabytes of disk can experiment with a huge MoE, cache what their profile actually uses, and gradually turn network misses into a local SSD arena.

## Ideas that make it useful

- **One-command installer** for non-experts.
- **Hardware-aware model picker** instead of “download 40 GB and pray”.
- **Profile packs:** coding, Spanish, industrial IT, EDI/logistics, documents, legal, medical admin, etc.
- **Expert heat maps** from router traces.
- **Cache simulator** before touching the runtime: predict hit rate for 2/4/6/8 GiB budgets.
- **Remote GGUF header inspection** without downloading the model.
- **Expert-pack sharing:** publish indexes and heat maps, not private data.
- **Honest benchmark cards:** RAM, swap, SSD bytes, network bytes, prefill/decode, quality checks.
- **Local web console** with visible tools, like a coding-agent harness for model surgery.
- **llama.cpp patch** for router trace, explicit expert cache, prefetch and metrics.
- **Dense-to-MoE lab:** convert small dense models with MoEfication-style grouping and evaluate.
- **Precision packs:** optional FP16/BF16 experts for critical domains, from original weights.

## What would make AI creators notice

Not claims. Evidence:

- A clean demo on an 8 GB or 16 GB machine.
- Reproducible numbers against upstream llama.cpp/Ollama defaults.
- A simple install that works for non-experts.
- A clear explanation of the memory hierarchy.
- Benchmarks that admit where it loses.
- Issues/PRs to llama.cpp with traces and measurements, not hype.

## CV value

HormigaAI shows systems thinking: memory hierarchy, GGUF internals, MoE routing, Metal/CUDA/CPU tradeoffs, Hugging Face range streaming, product packaging and honest benchmarking. For a senior industrial IT profile, it connects legacy integration experience with modern local AI infrastructure.
