# Stage-1/2 SDT build: standalone C++ tests + benchmark, no ggml
# dependency. Binaries go to ./build/ (git-ignored via the repo's
# build/ rule).
CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra

BUILD := build
SRCS := sdt_kernel.cpp sdt_gguf.cpp

all: $(BUILD)/test_sdt $(BUILD)/sdt_check $(BUILD)/bench_sdt

$(BUILD)/test_sdt: test_sdt.cpp $(SRCS) sdt_kernel.h sdt_gguf.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) test_sdt.cpp $(SRCS) -o $@

$(BUILD)/sdt_check: sdt_check.cpp $(SRCS) sdt_kernel.h sdt_gguf.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) sdt_check.cpp $(SRCS) -o $@

$(BUILD)/bench_sdt: bench_sdt.cpp q4k_baseline.cpp $(SRCS) sdt_kernel.h \
		sdt_gguf.h q4k_baseline.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) bench_sdt.cpp q4k_baseline.cpp $(SRCS) -o $@

# Stage-3: llama.cpp smoke test. Needs the llama.cpp build (see
# src/sdt/llama-patch/README.md); the Python driver
# (utils/test_llama_load.py) builds it itself and is the entry point.
LLAMA_DIR := ../../3rdparty/llama.cpp
LLAMA_BUILD ?= $(LLAMA_DIR)/build
LLAMA_LIBS := $(LLAMA_BUILD)/bin/libllama.so $(LLAMA_BUILD)/bin/libggml.so \
	$(LLAMA_BUILD)/bin/libggml-cpu.so $(LLAMA_BUILD)/bin/libggml-base.so

$(BUILD)/test_llama_load: test_llama_load.cpp $(SRCS) sdt_kernel.h sdt_gguf.h $(LLAMA_LIBS)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(LLAMA_DIR)/src -I$(LLAMA_DIR)/include \
		-I$(LLAMA_DIR)/ggml/include -I$(LLAMA_DIR)/ggml/src \
		-I$(LLAMA_DIR)/common test_llama_load.cpp $(SRCS) $(LLAMA_LIBS) \
		-Wl,-rpath,$(abspath $(LLAMA_BUILD)/bin) -o $@ -lpthread -ldl

test: all
	./$(BUILD)/test_sdt

bench: $(BUILD)/bench_sdt
	./$(BUILD)/bench_sdt

clean:
	rm -rf $(BUILD)

.PHONY: all test bench clean
