#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:-models/DeepSeek-V2-Lite-Chat.Q4_K_M.gguf}"

python3 tools/inspect_gguf.py "$MODEL" --experts --json benchmarks/results/experts.json

echo
echo "Next: build llama.cpp with Metal, then run the same prompt with upstream"
echo "llama.cpp and the HormigaAI patch. Record RAM, swap, prefill and decode."
