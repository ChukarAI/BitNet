# Stage-1/2 SDT build: standalone C++ tests + benchmark, no ggml
# dependency. Binaries go to ./build/ (git-ignored via the repo's
# build/ rule).
CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra

BUILD := build
SRCS := sdt_kernel.cpp sdt_gguf.cpp sdt_kernel_simd.cpp sdt_kernel_neon.cpp \
	sdt_kernel_lut.cpp sdt_kernel_lut_neon.cpp
# The AVX2 file is compiled separately with -mavx2 -mfma; the scalar
# files are compiled WITHOUT it, so the scalar baseline in the
# benchmark is a true scalar baseline, not auto-vectorized code.
AVX2_SRC := sdt_kernel_avx2.cpp
OBJS := $(addprefix $(BUILD)/,$(SRCS:.cpp=.o)) $(BUILD)/sdt_kernel_avx2.o

all: $(BUILD)/test_sdt $(BUILD)/sdt_check $(BUILD)/bench_sdt $(BUILD)/test_tucy_loader $(BUILD)/test_tucy_graph $(BUILD)/test_ngram_adaptive $(BUILD)/tucy_phone_test $(BUILD)/tucy_chat $(BUILD)/test_tucy_tokenizer

$(BUILD)/%.o: %.cpp sdt_kernel.h sdt_gguf.h sdt_kernel_simd.h sdt_kernel_lut.h q4k_baseline.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/sdt_kernel_avx2.o: sdt_kernel_avx2.cpp sdt_kernel.h sdt_kernel_simd.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -mavx2 -mfma -c $< -o $@

$(BUILD)/test_sdt: test_sdt.cpp $(OBJS)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) test_sdt.cpp $(OBJS) -o $@

$(BUILD)/sdt_check: sdt_check.cpp $(OBJS)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) sdt_check.cpp $(OBJS) -o $@

$(BUILD)/bench_sdt: bench_sdt.cpp q4k_baseline.cpp $(OBJS)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) bench_sdt.cpp q4k_baseline.cpp $(OBJS) -o $@

# Stage-3: llama.cpp smoke test. Needs the llama.cpp build (see
# src/sdt/llama-patch/README.md); the Python driver
# (utils/test_llama_load.py) builds it itself and is the entry point.
LLAMA_DIR := ../../3rdparty/llama.cpp
LLAMA_BUILD ?= $(LLAMA_DIR)/build
LLAMA_LIBS := $(LLAMA_BUILD)/bin/libllama.so $(LLAMA_BUILD)/bin/libggml.so \
	$(LLAMA_BUILD)/bin/libggml-cpu.so $(LLAMA_BUILD)/bin/libggml-base.so

$(BUILD)/test_llama_load: test_llama_load.cpp $(OBJS) $(LLAMA_LIBS)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(LLAMA_DIR)/src -I$(LLAMA_DIR)/include \
		-I$(LLAMA_DIR)/ggml/include -I$(LLAMA_DIR)/ggml/src \
		-I$(LLAMA_DIR)/common test_llama_load.cpp $(OBJS) $(LLAMA_LIBS) \
		-Wl,-rpath,$(abspath $(LLAMA_BUILD)/bin) -o $@ -lpthread -ldl

$(BUILD)/test_ngram_adaptive: test_ngram_adaptive.cpp ../../3rdparty/llama.cpp/common/ngram-adaptive.h ../../3rdparty/llama.cpp/common/ngram-policy.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) test_ngram_adaptive.cpp -o $@

test: all
	./$(BUILD)/test_sdt
	./$(BUILD)/test_ngram_adaptive

bench: $(BUILD)/bench_sdt
	./$(BUILD)/bench_sdt

clean:
	rm -rf $(BUILD)

.PHONY: all test bench clean

$(BUILD)/test_tucy_loader: test_tucy_loader.cpp tucy_loader.cpp tucy_loader.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) test_tucy_loader.cpp tucy_loader.cpp -o $@

# Tucy quant kernels need the dot-product path compiled in: NEON
# sdot on arm64 (armv8.2-a+dotprod+fp16, the Phone 2a big cores;
# little A510 also has dotprod), AVX2 madd + F16C group-param
# conversion on x86_64. Without
# these flags tucy_graph.cpp falls back to scalar code and decode
# collapses (phone measured 0.2 tok/s). Any out-of-tree build of
# libtucy_chat.so must use the same flags.
TUCY_ARCH := $(shell uname -m)
ifeq ($(TUCY_ARCH),aarch64)
TUCY_FLAGS := -O3 -march=armv8.2-a+dotprod+fp16
else ifeq ($(TUCY_ARCH),x86_64)
TUCY_FLAGS := -O3 -mavx2 -mfma -mf16c
else
TUCY_FLAGS := -O3
endif

$(BUILD)/test_tucy_graph: test_tucy_graph.cpp tucy_graph.cpp tucy_graph.h tucy_loader.cpp tucy_loader.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(TUCY_FLAGS) test_tucy_graph.cpp tucy_graph.cpp tucy_loader.cpp -pthread -o $@

$(BUILD)/tucy_phone_test: tucy_phone_test.cpp tucy_graph.cpp tucy_graph.h tucy_loader.cpp tucy_loader.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(TUCY_FLAGS) tucy_phone_test.cpp tucy_graph.cpp tucy_loader.cpp -pthread -o $@

$(BUILD)/tucy_chat: tucy_chat.cpp tucy_graph.cpp tucy_graph.h tucy_loader.cpp tucy_loader.h tucy_tokenizer.cpp tucy_tokenizer.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $(TUCY_FLAGS) tucy_chat.cpp tucy_graph.cpp tucy_loader.cpp tucy_tokenizer.cpp -pthread -o $@

$(BUILD)/test_tucy_tokenizer: test_tucy_tokenizer.cpp tucy_tokenizer.cpp tucy_tokenizer.h
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) test_tucy_tokenizer.cpp tucy_tokenizer.cpp -o $@
