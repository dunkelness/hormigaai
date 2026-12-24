# Engine decision

## Decision

Build HormigaAI on **llama.cpp**, not on Ollama and not from scratch.

- **llama.cpp** is the right base: GGUF, mmap, Metal, CUDA, CPU, MoE support and direct access to graph/router internals.
- **Ollama** is a good user interface and model runner, but it hides the internals HormigaAI needs: expert selection, tensor placement, cache policy and prefetch.
- **Our own engine from scratch** would waste years reimplementing kernels, quantization, tokenizers, chat templates and backends.

HormigaAI should be a layer around and inside llama.cpp:

1. Python bootstrap for hardware, model discovery, download, analysis and plans.
2. GGUF inspector and expert-cache builder.
3. llama.cpp patch/fork for router traces, expert cache, prefetch and metrics.
4. Optional Ollama/OpenAI-compatible interface later, once the runtime works.

## Memory pruning, not disk pruning

The base GGUF can stay complete on SSD. Adaptation happens in memory:

- always-active tensors stay resident;
- hot experts live in an explicit RAM cache;
- cold experts stay in an SSD arena/cache file;
- experts that a domain never uses may never be loaded;
- if a prompt suddenly needs a cold expert, load it from SSD instead of failing.

That is safer than deleting experts from the model file. Disk pruning can come later for specialized packs, after router traces and evaluation prove it.

## Precision on load

A Q4 GGUF cannot recover FP16 precision by loading it unquantized. Dequantizing Q4 to FP16 only changes compute format; lost information stays lost.

Useful options:

- Keep hot experts in their GGUF quantization for speed and RAM.
- Dequantize selected hot experts to FP16/BF16 if Metal/CUDA kernels run faster that way.
- Ship optional high-precision expert packs from the original FP16/BF16 model for critical experts.
- Requantize cold experts more aggressively only after evaluation.

## Web tool chat

HormigaAI includes a local web console inspired by coding-agent harnesses: chat-like commands plus visible tools for hardware, model candidates, GGUF analysis, cache plans and files. It binds to localhost by default and does not expose arbitrary shell execution.
