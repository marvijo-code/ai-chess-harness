CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -pthread -Wall -Wextra -Werror -I../src
LDFLAGS := -O3 -pthread

TARGET := bin/texel_tune
NNUE_TARGET := bin/nnue_train_cpu

COMMON_SRCS := \
	../src/bitboard.cpp \
	../src/zobrist.cpp \
	../src/position.cpp \
	../src/movegen.cpp \
	../src/eval.cpp

SRCS := texel_tune.cpp $(COMMON_SRCS)
NNUE_SRCS := nnue_train_cpu.cpp $(COMMON_SRCS) ../src/nnue.cpp ../src/tt.cpp ../src/search.cpp

.PHONY: all clean

all: $(TARGET) $(NNUE_TARGET)

$(TARGET): $(SRCS) ../src/eval_weights.inc
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET) $(LDFLAGS)

$(NNUE_TARGET): $(NNUE_SRCS) ../src/nnue.hpp ../src/eval_weights.inc
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $(NNUE_SRCS) -o $(NNUE_TARGET) $(LDFLAGS)

clean:
	rm -rf bin
