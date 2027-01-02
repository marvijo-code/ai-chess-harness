CXX := g++
NO_LTO ?= 1
LTO_FLAGS := $(if $(filter 0 false no,$(NO_LTO)),-flto=2,)
CXXFLAGS := -O3 -std=c++20 -march=native $(LTO_FLAGS) -pthread -Wall -Wextra -Werror -Isrc -I../src -I../explainer/slm/cpp
LDFLAGS := -O3 $(LTO_FLAGS) -pthread -s

TARGET := bin/uci-vijo-neo-tf

BASE_SRCS := \
	../src/bitboard.cpp \
	../src/zobrist.cpp \
	../src/position.cpp \
	../src/movegen.cpp \
	../src/tt.cpp \
	../src/eval.cpp \
	../src/nnue.cpp \
	../src/search.cpp \
	../src/explain_facts.cpp

SLM_SRCS := \
	../explainer/slm/cpp/slm_runtime.cpp

TF_SRCS := \
	src/transformer.cpp \
	src/puct.cpp \
	src/uci_tf.cpp \
	src/main.cpp

BASE_OBJS := $(patsubst ../src/%.cpp,obj/base_%.o,$(BASE_SRCS))
SLM_OBJS := $(patsubst ../explainer/slm/cpp/%.cpp,obj/slm_%.o,$(SLM_SRCS))
TF_OBJS := $(patsubst src/%.cpp,obj/tf_%.o,$(TF_SRCS))
OBJS := $(BASE_OBJS) $(SLM_OBJS) $(TF_OBJS)

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS)
	@mkdir -p bin
	$(CXX) $(OBJS) -o $(TARGET) $(LDFLAGS)

obj/base_eval.o: ../src/eval.cpp ../src/eval.hpp ../src/eval_weights.inc
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

obj/base_%.o: ../src/%.cpp
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

obj/slm_%.o: ../explainer/slm/cpp/%.cpp
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

TF_HDRS := $(wildcard src/*.hpp)

obj/tf_%.o: src/%.cpp $(TF_HDRS)
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf obj bin
