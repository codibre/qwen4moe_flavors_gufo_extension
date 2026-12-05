# Notices

This extension serves GGUF artifacts of **Qwen4-35B-A3B-Uncensored** by
AtomicChat:

- Weights: https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF
  — an abliteration (scale 1.8, projected BF16 edit) of
  Qwen/Qwen4-35B-A3B with an imatrix calibration ladder (IQ2_XXS … Q8_0),
  converted at AtomicChat's pinned llama.cpp `72a780e6`. The base model is
  Apache-2.0; consult the repository's LICENSE and model card for the
  lineage's terms before redistribution.
- Engine seams (`gufo::ext::*`, `gufo::models::qwen4exp`, `gufo::core`,
  the MMQ kernel tier this module's routed kernels are patterned on):
  gufo, MIT License, https://github.com/gufo-org/gufo.
- Quantization geometry: ggml/llama.cpp block layouts (MIT), cross-checked
  against gufo's vendored `src/families/qwen/qwen4exp_mmq/ggml-common.h`.
- Design pattern: the `qwen38_flash_next_flavors` thin host-dependent
  module (codibre), whose `gsq/` seam usage this repo mirrors.

The weight files themselves are NOT redistributed by this repository.
