# Dynamic expert cache

HormigaAI should not ask normal users for command-line options. It should inspect the machine, show total/free memory and disk, and offer choices.

## User experience

```bash
python3 hormiga.py
```

Menu:

1. Recommended local model for this machine.
2. Try a huge remote model from Hugging Face without downloading it all.
3. Analyze a GGUF already on disk.
4. Simulate dynamic RAM/SSD/network expert cache.
5. Open local web console.
6. Install optional dependencies.

## Remote model map

For models that do not fit on disk, HormigaAI fetches only GGUF header ranges from Hugging Face/CDN, parses metadata and tensor table, and builds a remote expert map: layer, expert, gate/up/down byte offsets and sizes.

Then the runtime can:

- download resident base tensors once;
- fetch hot experts into SSD/RAM;
- request cold experts by HTTP Range only when routed;
- promote reused remote experts into the local SSD arena;
- demote useless experts back to remote-only.

## Dynamic cache policy

The cache learns from use:

- frequency: experts used often stay hot;
- recency: experts used recently are protected;
- size: large experts must earn their RAM;
- transitions: if expert A in layer L often predicts expert B in layer L+1, prefetch B;
- profile: coding, Spanish, industrial, documents and chat heat different experts;
- budgets: RAM, SSD and network are explicit, so the system adapts to 8 GB laptops and 128 GB workstations.

## Bandwidth reality

At 300 Mbps:

- 5 MiB expert: about 0.14 s of raw transfer, plus latency.
- 100 MiB of cold experts: about 2.8 s.
- 1 GiB: about 27 s.

Network is therefore a cold tier. It makes huge models accessible and lets the local cache learn a profile, but fluid generation needs high RAM/SSD hit rates.
