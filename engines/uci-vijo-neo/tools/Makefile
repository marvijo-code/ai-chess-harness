CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -pthread -Wall -Wextra -I../src
LDFLAGS := -O3 -pthread

TARGET := bin/texel_tune
SRCS := \
	texel_tune.cpp \
	../src/bitboard.cpp \
	../src/zobrist.cpp \
	../src/position.cpp \
	../src/movegen.cpp \
	../src/eval.cpp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS) ../src/eval_weights.inc
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET) $(LDFLAGS)

clean:
	rm -rf bin
