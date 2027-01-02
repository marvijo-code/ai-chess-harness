CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -pthread -Wall -Wextra -I../src
LDFLAGS := -O3 -pthread

TARGET := bin/vijo_datagen
SHARD_TARGET := bin/build_gpu_shard
ENGINE_SRCS := \
	../src/bitboard.cpp \
	../src/zobrist.cpp \
	../src/position.cpp \
	../src/movegen.cpp \
	../src/tt.cpp \
	../src/eval.cpp \
	../src/search.cpp \
	$(wildcard ../src/nnue.cpp)

SHARD_ENGINE_SRCS := \
	../src/bitboard.cpp \
	../src/zobrist.cpp \
	../src/position.cpp \
	../src/movegen.cpp \
	../src/eval.cpp

ENGINE_OBJS := $(patsubst ../src/%.cpp,obj/%.o,$(ENGINE_SRCS))
SHARD_ENGINE_OBJS := $(patsubst ../src/%.cpp,obj/%.o,$(SHARD_ENGINE_SRCS))
DATAGEN_OBJ := obj/datagen.o
SHARD_OBJ := obj/build_gpu_shard.o
OBJS := $(ENGINE_OBJS) $(DATAGEN_OBJ)

.PHONY: all clean shard

all: $(TARGET) $(SHARD_TARGET)

shard: $(SHARD_TARGET)

$(TARGET): $(OBJS)
	@mkdir -p bin
	$(CXX) $(OBJS) -o $(TARGET) $(LDFLAGS)

$(SHARD_TARGET): $(SHARD_ENGINE_OBJS) $(SHARD_OBJ)
	@mkdir -p bin
	$(CXX) $(SHARD_ENGINE_OBJS) $(SHARD_OBJ) -o $(SHARD_TARGET) $(LDFLAGS)

obj/%.o: ../src/%.cpp
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

obj/datagen.o: datagen.cpp
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

obj/build_gpu_shard.o: build_gpu_shard.cpp
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf obj bin
