CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -Wall -Wextra
LDFLAGS := -O3

SLM_BIN := bin/vijo_explain_slm
EXTRACT_BIN := bin/extract_facts_cli

SLM_OBJS := obj/slm_runtime.o obj/main.o

ENGINE_SRC := ../../../src
ENGINE_OBJS := \
	obj/bitboard.o \
	obj/zobrist.o \
	obj/position.o \
	obj/movegen.o \
	obj/eval.o \
	obj/explain_facts.o

EXTRACT_OBJS := $(ENGINE_OBJS) obj/extract_facts_cli.o

.PHONY: all clean

all: $(SLM_BIN) $(EXTRACT_BIN)

$(SLM_BIN): $(SLM_OBJS)
	@mkdir -p bin
	$(CXX) $(SLM_OBJS) -o $(SLM_BIN) $(LDFLAGS)

$(EXTRACT_BIN): $(EXTRACT_OBJS)
	@mkdir -p bin
	$(CXX) $(EXTRACT_OBJS) -o $(EXTRACT_BIN) $(LDFLAGS)

obj/slm_runtime.o: slm_runtime.cpp slm_runtime.hpp
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

obj/main.o: main.cpp slm_runtime.hpp
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

obj/extract_facts_cli.o: extract_facts_cli.cpp $(ENGINE_SRC)/explain_facts.hpp
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -I$(ENGINE_SRC) -c $< -o $@

obj/bitboard.o: $(ENGINE_SRC)/bitboard.cpp
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -I$(ENGINE_SRC) -c $< -o $@

obj/zobrist.o: $(ENGINE_SRC)/zobrist.cpp
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -I$(ENGINE_SRC) -c $< -o $@

obj/position.o: $(ENGINE_SRC)/position.cpp
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -I$(ENGINE_SRC) -c $< -o $@

obj/movegen.o: $(ENGINE_SRC)/movegen.cpp
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -I$(ENGINE_SRC) -c $< -o $@

obj/eval.o: $(ENGINE_SRC)/eval.cpp
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -I$(ENGINE_SRC) -c $< -o $@

obj/explain_facts.o: $(ENGINE_SRC)/explain_facts.cpp $(ENGINE_SRC)/explain_facts.hpp
	@mkdir -p obj
	$(CXX) $(CXXFLAGS) -I$(ENGINE_SRC) -c $< -o $@

clean:
	rm -rf obj bin
