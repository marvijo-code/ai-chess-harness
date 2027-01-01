#pragma once

#include "position.hpp"
#include "types.hpp"

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace vijo {

constexpr int EXPLAIN_FACTS_SCHEMA_VERSION = 1;
constexpr int EXPLAIN_FACTS_MAX_PV_PLIES = 6;
constexpr int EXPLAIN_FACTS_MAX_KEY_SQUARES = 8;

struct ExplainContext {
    Move best_move = MOVE_NONE;
    int score = 0; // Side-to-move POV (cp, or SCORE_MATE-ply / -SCORE_MATE+ply)
    std::vector<Move> pv; // Optional PV starting at root (up to 6 plies used)
    Move runner_up_move = MOVE_NONE;
    int runner_up_score = SCORE_NONE;
    std::optional<std::array<int, 3>> wdl; // Optional [w, d, l] permille (0..1000)
    std::optional<double> policy_prob; // Optional Transformer/PUCT prior in [0.0, 1.0]
};

struct ExplainRunnerUp {
    std::string move_san;
    int margin_cp = 0;
};

struct ExplainFacts {
    int version = EXPLAIN_FACTS_SCHEMA_VERSION;
    std::string move_uci = "0000";
    std::string move_san = "0000";
    std::optional<int> score_cp;
    std::optional<int> mate_in;
    std::optional<std::array<int, 3>> wdl;
    std::optional<double> policy_prob;
    std::vector<std::string> pv_san;
    std::vector<std::string> tactical_tags;
    std::vector<std::string> positional_tags;
    std::vector<std::string> key_squares;
    std::optional<ExplainRunnerUp> runner_up;
    std::string plain_template;
};

// Format a legal move in Standard Algebraic Notation (SAN).
// Does not mutate the caller's Position.
std::string format_move_san(const Position& pos, Move m);

// Extract deterministic, search-grounded tactical and positional facts post-search.
// Uses a local Position copy; zero mutation of caller state and zero search overhead.
ExplainFacts extract_explain_facts(const Position& pos, const ExplainContext& ctx);

// Serialize ExplainFacts as compact single-line ASCII JSON (schema v1).
std::string format_explain_facts_json(const ExplainFacts& facts);

// Serialize full UCI info line: "info string EXPLAIN_FACTS <json>".
std::string format_explain_facts_info_line(const ExplainFacts& facts);

} // namespace vijo
