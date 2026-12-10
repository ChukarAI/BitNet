#!/bin/sh
# Apply the SDT llama.cpp patch to the vendored submodule.
# Run from the BitNet repo root.
set -e
cd "$(dirname "$0")/../../../3rdparty/llama.cpp"
git apply ../../src/sdt/llama-patch/0001-sdt-ggml-registration-and-loader.patch
git status --short
