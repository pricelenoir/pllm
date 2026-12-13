# pllm

A small LLM inference engine for Qwen3, written in C++23 with no PyTorch at runtime. On a given machine, a request's
logits are bit-identical whether it runs alone or in a batch, however its prompt is chunked, and on any number of
threads.

- Continuous batching, chunked prefill and preemption
- Paged KV cache with prefix caching
- bf16, int8 and int4 weights, with optional AWQ scales
- Perplexity evaluation, roofline estimates and Perfetto traces
- CPU backend for ARM (NEON) and x86-64 (portable code)
- CUDA backend: untested, never compiled with nvcc or run on a GPU

## Requirements

- CMake 3.25+
- A C++23 compiler: Apple clang on macOS; clang 18 with libc++, or GCC 14, on Linux
- Python 3, to download the model and run the scripts

## Setup

```sh
python3 -m venv .venv
.venv/bin/pip install torch transformers safetensors
.venv/bin/hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B

cmake --preset cpu
cmake --build --preset cpu
```

## Usage

```sh
# Chat prompt
./build/cpu/pllm run --prompt "Explain a KV cache." --chat --max-tokens 100

# int8 weights
./build/cpu/pllm run --prompt "Once upon a time" --weights int8

# One request per line of a file, sharing a system prompt
./build/cpu/pllm run --prompts demo/prompts.txt --system-file demo/system.txt --max-tokens 32

# Decode speed the hardware allows
./build/cpu/pllm roofline --hw m1-pro --weights int8
```

Run `./build/cpu/pllm` with no arguments to list every option.

To profile a run, use the traced build and open the file in [Perfetto](https://ui.perfetto.dev):

```sh
cmake --preset cpu-traced && cmake --build --preset cpu-traced
mkdir -p traces
./build/cpu-traced/pllm run --prompt "Hello" --max-tokens 64 --trace traces/run.json
```

## Tests

```sh
.venv/bin/python scripts/dump_golden.py   # Hugging Face reference outputs, needed once
ctest --preset cpu
```

Tests that need the model or the reference outputs are skipped when those are missing.

## License

[MIT](LICENSE)
