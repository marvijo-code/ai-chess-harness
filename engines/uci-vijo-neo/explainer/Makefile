CXX := g++
CXXFLAGS := -O3 -std=c++20 -Wall -Wextra -I../src
LDFLAGS := -O3

TARGET := bin/test_explain_facts
SRCS := \
	../src/bitboard.cpp \
	../src/zobrist.cpp \
	../src/position.cpp \
	../src/movegen.cpp \
	../src/explain_facts.cpp \
	test_explain_facts.cpp

OBJS := \
	bin/bitboard.o \
	bin/zobrist.o \
	bin/position.o \
	bin/movegen.o \
	bin/explain_facts.o \
	bin/test_explain_facts.o

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(OBJS)
	@mkdir -p bin
	$(CXX) $(OBJS) -o $(TARGET) $(LDFLAGS)

bin/bitboard.o: ../src/bitboard.cpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -c $< -o $@

bin/zobrist.o: ../src/zobrist.cpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -c $< -o $@

bin/position.o: ../src/position.cpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -c $< -o $@

bin/movegen.o: ../src/movegen.cpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -c $< -o $@

bin/explain_facts.o: ../src/explain_facts.cpp ../src/explain_facts.hpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -c $< -o $@

bin/test_explain_facts.o: test_explain_facts.cpp ../src/explain_facts.hpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) -c $< -o $@

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf bin
