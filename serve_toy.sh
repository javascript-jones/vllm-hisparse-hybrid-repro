#!/usr/bin/env bash
# Serve the toy Qwen4 model on one 16 GB GPU.
# Usage:
#   MODE=plain|hisparse  MTP=1|0  ./serve_toy.sh /path/to/qwen4-toy
#
#   plain    = OffloadingConnector only (reference: restores are exact)
#   hisparse = HiSparseConnector + OffloadingConnector under MultiConnector
#
# Optional env vars:
#   IMAGE=vllm/vllm-openai:latest  GPU=0  PORT=8000
set -euo pipefail
MODEL=${1:?path to toy model dir}
MODE=${MODE:-hisparse}
MTP=${MTP:-1}
IMAGE=${IMAGE:-vllm/vllm-openai:latest}
GPU=${GPU:-0}
PORT=${PORT:-8000}

offload='{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"CPUOffloadingSpec","cpu_bytes_to_use":4294967296}}'
if [ "$MODE" = hisparse ]; then
  kv='{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":{"connectors":[{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":4}},'"$offload"']}}'
  kvbytes=268435456      # small GPU cache so a 6x80k flood evicts the probe context
else
  kv=$offload
  kvbytes=644245094      # holds one full 128k request without HiSparse
fi

spec=()
if [ "$MTP" = 1 ]; then
  spec=(--speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}')
fi

exec docker run --rm --gpus "device=$GPU" --ipc host -p "$PORT:8000" \
  -v "$MODEL:/models:ro" "$IMAGE" \
  --model /models --served-model-name qwen4-toy --trust-remote-code --load-format dummy --seed 0 \
  --max-model-len 131072 --max-num-seqs 4 --max-num-batched-tokens 2048 \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --gpu-memory-utilization 0.55 --kv-cache-memory-bytes "$kvbytes" \
  --kv-transfer-config "$kv" --enable-chunked-prefill --enable-prefix-caching "${spec[@]}"
