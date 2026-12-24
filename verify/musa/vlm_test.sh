#!/bin/bash
# Run Qwen2-VL-7B-Instruct Q4_K_M (GGUF) on the local schematic image with llama.cpp on CPU.
BIN=/home/ubuntu/llama.cpp-build/llama.cpp-master/build/bin
GG=/home/ubuntu/.cache/huggingface/hub/models--lmstudio-community--Qwen2-VL-7B-Instruct-GGUF/blobs
MM=$GG/e315ed7aea5d835dd1dbee376b4f89478c240f56957901081d27e636a029e88b
MD=$GG/5e9d63f2419285a0d76c5da15f12a1e2f9f0f79096458a541d8c7f47efe5bc2e
IMG=${1:-/home/ubuntu/tmp/sch_before_small.png}
PROMPT=${2:-"这是一张电路原理图。请列出图中所有可见的元件标号（U/R/C/J/Y/SW 开头）及其型号或参数。"}
$BIN/llama-cli -m "$MD" --mmproj "$MM" --image "$IMG" \
  -ngl 0 -t 24 -c 8192 --temp 0 -st -n 512 \
  -p "$PROMPT" 2>&1 | tail -40