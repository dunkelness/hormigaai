# Correctness first

Using all RAM to load a model is the wrong default.

RAM should be reserved for context, KV cache, activations, tools, the operating system and the user's apps. Weights belong in a hierarchy:

1. bounded hot expert set in RAM;
2. SSD temporary storage/cache;
3. CDN/Hugging Face cold chunks fetched by HTTP Range directly when routed.

If the model fits on SSD, keep it there. If it does not, keep the map, resident base and hot chunks locally, and fetch cold chunks on demand.

## Precision on download

A CDN can publish precision packs: Q3/Q4 for cold experts, Q8/FP16 for critical experts, original tensors for true requantization. HormigaAI chooses precision by space, importance and profile.

Important limit: a Q4 chunk cannot be expanded back into true FP16. Requantization needs higher-precision source data.

## Time

Streaming weights loses time. For chat, that hurts. For programming, correctness matters more: a large model may take minutes, but the result should be files created, commands executed, tests run and errors fixed or reported honestly.

HormigaAI therefore optimizes for:

- never running out of memory;
- transparent automatic budgets;
- high cache hit rate by profile;
- prefetch/prediction;
- verification before declaring done;
- honest progress instead of fake speed.
