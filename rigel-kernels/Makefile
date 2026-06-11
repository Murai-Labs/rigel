# rigel-kernels — build and benchmark the fused MLP kernel.
# REQUIRES Xcode 27 + macOS 27.0 (Metal 4.1). If your Xcode 27 is not the active developer dir,
# override it:  make bench DEVELOPER_DIR=/path/to/Xcode.app/Contents/Developer
DEVELOPER_DIR ?= /Applications/Xcode.app/Contents/Developer
METAL    = DEVELOPER_DIR=$(DEVELOPER_DIR) xcrun metal
METALLIB = DEVELOPER_DIR=$(DEVELOPER_DIR) xcrun metallib
CXX      = clang++

BUILD = build
LIB   = $(BUILD)/fused_mlp.metallib
BENCH = $(BUILD)/bench
D       ?= 1024
REPS    ?= 100
WARMUPS ?= 20

all: $(BENCH) $(LIB)

$(BUILD):
	mkdir -p $(BUILD)

$(LIB): kernels/fused_mlp.metal | $(BUILD)
	$(METAL) -std=metal4.1 -c $< -o $(BUILD)/fused_mlp.air
	$(METALLIB) $(BUILD)/fused_mlp.air -o $@

$(BENCH): bench/bench.mm | $(BUILD)
	$(CXX) -std=c++17 -fobjc-arc -O2 -framework Metal -framework Foundation $< -o $@

# Run the fused-vs-decomposed benchmark (default D=1024, where the win clears the 1.10x bar).
bench: all
	./$(BENCH) $(LIB) $(D) $(REPS) $(WARMUPS)

clean:
	rm -rf $(BUILD)

.PHONY: all bench clean
