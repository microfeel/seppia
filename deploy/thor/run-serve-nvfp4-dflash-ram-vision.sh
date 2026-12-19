#!/bin/sh
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/thor/targets/aarch64-linux/lib:/usr/local/cuda-12.8/targets/aarch64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export MALLOC_ARENA_MAX=2
export MALLOC_MMAP_THRESHOLD_=131072
exec /zeekr_data/seppia/build/seppia serve \
  /zeekr_data/nvfp4/Qwen4-35B-A3B-NVFP4 \
  --ple-io ram --ple-cache 1G \
  --quant kv=fp8 --ctx 128000 \
  --drafter dflash2 --drafter-path /zeekr_data/seppia/dflash2-agent \
  --kv-disk off --kv-host-budget off --no-kv-grow --no-qcache --vision on \
  --thinking-answer-reserve 512 --thinking-loop-guard on \
  --host 0.0.0.0 --port 8080 --model-id qwen4-35b-a3b-nvfp4
