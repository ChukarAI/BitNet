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

test: all
	./$(BUILD)/test_sdt

bench: $(BUILD)/bench_sdt
	./$(BUILD)/bench_sdt

clean:
	rm -rf $(BUILD)

.PHONY: all test bench clean
