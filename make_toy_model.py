"""Build a tiny random-weight Qwen4 that exercises the same HiSparse/offload code paths.

Keeps every dimension the kernels and KV layouts depend on (hidden size, head dims, sparse-attention
indexer, linear-attention dims, MTP head, per-layer embeddings) and shrinks only bulk: 8 layers
(LLL F LLL F), 16 experts, a small n-gram table, no vision tower. Weights are never downloaded:
serve it with `--load-format dummy`. Output is deterministic gibberish, which is what an exact
restore test needs.

    python make_toy_model.py --src Qwen/Qwen4-35B-A3B --out ./qwen4-toy
"""
import argparse, json, os, shutil
from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="Qwen/Qwen4-35B-A3B", help="HF repo or local dir with the real config + tokenizer")
ap.add_argument("--out", default="./qwen4-toy")
ap.add_argument("--layers", type=int, default=8)
ap.add_argument("--experts", type=int, default=16)
a = ap.parse_args()

src = a.src if os.path.isdir(a.src) else snapshot_download(a.src, allow_patterns=["*.json", "*.py", "*.model", "tokenizer*", "*.txt"], ignore_patterns=["*.safetensors"])
os.makedirs(a.out, exist_ok=True)
for name in os.listdir(src):
    p = os.path.join(src, name)
    if name.endswith(".safetensors") or name == "model.safetensors.index.json" or name == "config.json":
        continue
    (shutil.copytree if os.path.isdir(p) else shutil.copy2)(p, os.path.join(a.out, name))

c = json.load(open(os.path.join(src, "config.json")))
t = c.get("text_config", c)
t["num_hidden_layers"] = a.layers
t["layer_types"] = t["layer_types"][: a.layers]
t["num_experts"] = a.experts
t["num_experts_per_tok"] = min(4, t["num_experts_per_tok"])
t["ngram_vocab_size_base"] = 100_000
c.pop("quantization_config", None)
c["language_model_only"] = True
json.dump(c, open(os.path.join(a.out, "config.json"), "w"), indent=2)
print("toy model config written to", a.out, "layer_types:", t["layer_types"])
