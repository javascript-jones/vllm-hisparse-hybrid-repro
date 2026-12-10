# vllm-hisparse-hybrid-repro

Minimal reproduction scripts for testing **HiSparse + CPU KV offloading (`MultiConnector[HiSparseConnector, OffloadingConnector]`)** and **speculative decoding (MTP / n-gram)** on hybrid attention + linear-attention (Mamba/GDN/PLE) models in [vLLM](https://github.com/vllm-project/vllm).

Runs on a **single 16 GB GPU in about a minute** without downloading 35B weights (`--load-format dummy`). Because random weights produce deterministic gibberish at `temperature=0`, greedy tokens and top logprobs provide an exact, noise-free restore check after evicting a long prefix to host RAM and restoring it back to GPU.

## Related vLLM Issues & PRs

This harness was used to isolate and verify fixes for four issues in hybrid HiSparse + CPU-offload serving:

| Bug | Issue | PR |
|---|---|---|
| Non-MLA KV layout mismatch (`BLHNC` vs `BLNHC`) on startup | [#73206](https://github.com/vllm-project/vllm/issues/73206) | [#73213](https://github.com/vllm-project/vllm/pull/73213) |
| Offloading only the HiSparse indexer group (0 RAM hits on hybrid models) | [#72828](https://github.com/vllm-project/vllm/issues/72828) | [#73372](https://github.com/vllm-project/vllm/pull/73372) |
| HiSparse row-mirror staging overflow with MTP on long prompts | [#73207](https://github.com/vllm-project/vllm/issues/73207) | [#73397](https://github.com/vllm-project/vllm/pull/73397) |
| Spec-decode restore corruption (PLE Mamba page not padded when GDN matches attention page) | [#73433](https://github.com/vllm-project/vllm/issues/73433) | [#73440](https://github.com/vllm-project/vllm/pull/73440) |

## Quick Start

### 1. Generate the toy model config (config + tokenizer only, no weights)

```bash
pip install huggingface_hub
python make_toy_model.py --src Qwen/Qwen4-35B-A3B --out ./qwen4-toy
```

This keeps every dimension that kernels and KV cache layouts depend on (hidden size, head dims, sparse-attention indexer, GDN linear-attention dims, PLE short-conv, MTP head) while shrinking bulk to 8 layers (`LLL F LLL F`), 16 experts, and a small n-gram table.

### 2. Serve the toy model on one 16 GB GPU

```bash
# Reference: plain OffloadingConnector (restores are exact)
MODE=plain MTP=1 ./serve_toy.sh ./qwen4-toy

# HiSparse + OffloadingConnector (MTP off or on)
MODE=hisparse MTP=0 ./serve_toy.sh ./qwen4-toy
MODE=hisparse MTP=1 ./serve_toy.sh ./qwen4-toy
```

Override defaults with environment variables as needed:
- `IMAGE` (default: `vllm/vllm-openai:latest`)
- `GPU` (default: `0`)
- `PORT` (default: `8000`)
- `MODE` (`hisparse` or `plain`, default: `hisparse`)
- `MTP` (`1` or `0`, default: `1`)

### 3. Run the exact eviction + restore check

In a second terminal:

```bash
python evict_exact.py 1 6
```

Arguments: `evict_exact.py [seed] [num_flood_prompts] [prompt_chars]` (defaults: `1 4 60000`).

The script runs:
1. Initial read of a long prompt (`temperature=0`, 32 tokens with `top_logprobs`).
2. Immediate GPU-cache repeat (baseline numerical variance).
3. Eviction flood (`N × 80k` unique prompts) to push the probe context off the GPU into the CPU offload tier.
4. Restore read of the original prompt, comparing greedy tokens and max logprob delta against step 1, and printing `external_prefix_cache_hits_total` and `kv_offload_load_bytes_total` deltas from `/metrics`.

Always check that **`external_prefix_cache_hits_total > 0`** and **`kv_offload_load_bytes_total > 0`** so a full recomputation is not mistaken for a successful RAM restore.

### Expected Results (Toy Qwen4)

| Configuration | Restored tokens identical | Max Δlogprob | CPU-tier hit tokens |
|---|---:|---:|---:|
| Plain `OffloadingConnector`, MTP `k=1` | 32/32 | 0.000 | ~80,256 |
| Stock HiSparse + Offloading (before #73213) | fails at startup | — | — |
| With #73213 only (before #73372) | 32/32 *(recomputed)* | 0.000 | **0** |
| With #73213 + #73372, MTP off | 32/32 | ≤0.001 | ~67,584 |
| With #73213 + #73372 + #73397, MTP `k=1` (before #73440) | **0/32** (NaN logits) | — | ~63,360 |
| With #73213 + #73372 + #73397 + #73440, MTP `k=1` | **32/32** | ≤0.000001 | ~63,360 |

## Real-Model Needle Check

For a real-weight server, `needle_evict.py` plants three facts at 15%, 50%, and 85% of a ~60k-character prompt, floods the GPU cache to evict it, and verifies that all three facts are still retrieved after the CPU-tier restore:

```bash
BASE_URL=http://127.0.0.1:8000 MODEL=qwen4-35b-a3b python needle_evict.py 1
```

## Notes

- Built with AI assistance (Claude Code and Gemini/Antigravity) during debugging and testing; all scripts were reviewed and verified on local consumer GPU hardware (RTX 5060 Ti 16 GB).
- Licensed under Apache-2.0.
