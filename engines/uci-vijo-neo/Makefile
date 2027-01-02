CXX := g++
NO_LTO ?= 0
LTO_FLAGS := $(if $(filter 1 true yes,$(NO_LTO)),,-flto=2)
CXXFLAGS := -O3 -std=c++20 -march=native $(LTO_FLAGS) -pthread -Wall -Wextra -Werror
LDFLAGS := -O3 $(LTO_FLAGS) -pthread -s

TARGET := bin/uci-vijo-neo
SRCS := \
	src/bitboard.cpp \
	src/zobrist.cpp \
	src/position.cpp \
	src/movegen.cpp \
	src/tt.cpp \
	src/eval.cpp \
	src/nnue.cpp \
	src/search.cpp \
	src/uci.cpp \
	src/main.cpp

OBJS := $(SRCS:.cpp=.o)

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS)
	@mkdir -p bin
	$(CXX) $(OBJS) -o $(TARGET) $(LDFLAGS)

HDRS := $(wildcard src/*.hpp)

src/eval.o: src/eval.cpp $(HDRS) src/eval_weights.inc
	$(CXX) $(CXXFLAGS) -c $< -o $@

src/%.o: src/%.cpp $(HDRS)
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) $(TARGET)
