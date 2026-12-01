#!/bin/bash
for m in Qwen2.5-0.5B-Instruct-Q4_K_M Llama-3.2-1B-Instruct-Q4_K_M Qwen2.5-1.5B-Instruct-Q4_K_M; do
  python3 judge_study.py ../models/$m.gguf 120 results/$m.json
done
