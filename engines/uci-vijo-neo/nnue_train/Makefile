CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -pthread -Wall -Wextra -I../src
LDFLAGS := -O3 -pthread

TARGET := bin/vijo_datagen
ENGINE_SRCS := \
	../src/bitboard.cpp \
	../src/zobrist.cpp \
	../src/position.cpp \
	../src/movegen.cpp \
	../src/tt.cpp \
	../src/eval.cpp \
	../src/search.cpp \
	$(wildcard ../src/nnue.cpp)

ENGINE_OBJS := $(patsubst ../src/%.cpp,obj/%.o,$(ENGINE_SRCS))
DATAGEN_OBJ := obj/datagen.o
OBJS := $(ENGINE_OBJS) $(DATAGEN_OBJ)

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS)
	@mkdir -p bin
	$(CXX) $(OBJS) -o $(TARGET) $(LDFLAGS)

obj/%.o: ../src/%.cpp
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

obj/datagen.o: datagen.cpp
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf obj bin
