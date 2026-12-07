"""Tests for ai_natural_neon Rust core, Python UCI wrapper, and player_tools integration."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = ROOT / "engines" / "ai-natural-neon"
CORE_MANIFEST = ENGINE_DIR / "core" / "Cargo.toml"
UCI_SCRIPT = ENGINE_DIR / "ai_natural_neon_uci.py"
TOOLS_DIR = ENGINE_DIR / "tools"
MEMORY_PATH = ENGINE_DIR / "MEMORY.md"

sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ENGINE_DIR))
import ai_chess_memory  # noqa: E402
import ai_natural_neon_uci  # noqa: E402
import kotov_engine  # noqa: E402
import neural_oracle  # noqa: E402
import player_tools  # noqa: E402


def _run_uci_session(commands: list[str], *, env_extra: dict[str, str] | None = None, timeout: float = 30.0) -> list[str]:
    env = os.environ.copy()
    env.setdefault("NEON_ENGINE_MODE", "legacy")
    if env_extra:
        env.update(env_extra)
    payload = "\n".join(commands) + "\n"
    proc = subprocess.run(
        [sys.executable, str(UCI_SCRIPT)],
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
        cwd=str(ROOT),
    )
    if proc.returncode != 0:
        raise AssertionError(f"UCI process failed ({proc.returncode}): {proc.stderr}")
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


class AiNaturalNeonTests(unittest.TestCase):
    def test_rust_cargo_tests_pass(self) -> None:
        res = subprocess.run(
            ["cargo", "test", "--manifest-path", str(CORE_MANIFEST)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            cwd=str(ROOT),
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout + "\n" + res.stderr)
        self.assertIn("test result: ok.", res.stdout)

    def test_starter_tools_pass_validation_and_lint(self) -> None:
        tool_files = sorted(TOOLS_DIR.glob("*.py"))
        self.assertGreaterEqual(len(tool_files), 2)
        for path in tool_files:
            rel = f"tools/{path.name}"
            ok, reason = player_tools.validate_tool_edit(rel, path.read_text(encoding="utf-8"), lint=True)
            self.assertTrue(ok, msg=f"{rel} failed validation: {reason}")

    def test_memory_file_respects_caps_and_no_dashes(self) -> None:
        text = MEMORY_PATH.read_text(encoding="utf-8")
        self.assertLessEqual(len(text.encode("utf-8")), ai_chess_memory.MEMORY_MAX_BYTES)
        self.assertEqual(ai_chess_memory.line_problems("MEMORY.md", text, ""), [])
        self.assertNotIn("\u2013", text)
        self.assertNotIn("\u2014", text)

    def test_uci_handshake_and_options(self) -> None:
        lines = _run_uci_session(["uci", "isready", "quit"])
        self.assertIn("id name ai_natural_neon", lines)
        self.assertIn("id author Marvijo + Gemini 4 Neon", lines)
        self.assertIn("uciok", lines)
        self.assertIn("readyok", lines)
        self.assertTrue(any("option name ThinkingFile" in l for l in lines))
        self.assertTrue(any("option name ToolsDir" in l for l in lines))

    def test_startpos_legal_move_and_thinking_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tf = Path(tmp) / "think.txt"
            lines = _run_uci_session(
                [
                    "uci",
                    f"setoption name ThinkingFile value {tf}",
                    "isready",
                    "position startpos",
                    "go movetime 400",
                    "quit",
                ]
            )
            best = [l for l in lines if l.startswith("bestmove ")]
            self.assertEqual(len(best), 1)
            move_uci = best[0].split()[1]
            board = chess.Board()
            self.assertIn(chess.Move.from_uci(move_uci), board.legal_moves)
            self.assertTrue(any(l.startswith("info string COMMENT ") for l in lines))

            self.assertTrue(tf.is_file())
            trace = tf.read_text(encoding="utf-8")
            self.assertIn("Position Assessment & Strategic Plan", trace)
            self.assertIn("Opponent Threat Scan", trace)
            self.assertIn("Verification Tools Run", trace)
            self.assertIn("loose-piece-check", trace)
            self.assertIn("backrank-and-mate-check", trace)
            self.assertIn("fork-and-pin-watch", trace)
            self.assertIn("Candidate Moves & Variation Calculation", trace)
            self.assertIn("Final Move & Human Comment", trace)

    def test_mate_in_1_and_mate_in_2_and_free_queen(self) -> None:
        # Mate in 1: White Ra8#
        mate1_fen = "6k1/5ppp/8/8/8/8/5Q2/R5K1 w - - 0 1"
        lines1 = _run_uci_session(
            ["uci", "isready", f"position fen {mate1_fen}", "go movetime 350", "quit"]
        )
        bm1 = [l for l in lines1 if l.startswith("bestmove ")][0].split()[1]
        b1 = chess.Board(mate1_fen)
        b1.push(chess.Move.from_uci(bm1))
        self.assertTrue(b1.is_checkmate(), msg=f"Expected mate in 1, got {bm1}")

        # Mate in 2: Legal's mate (1. Nf6+ gxf6 2. Bxf7#)
        mate2_fen = "r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1"
        lines2 = _run_uci_session(
            ["uci", "isready", f"position fen {mate2_fen}", "go depth 5", "quit"]
        )
        bm2 = [l for l in lines2 if l.startswith("bestmove ")][0].split()[1]
        self.assertEqual(bm2, "d5f6")

        # Free hanging queen capture (either e4d5 or c3d5 captures the hanging queen on d5)
        queen_fen = "r1b1kbnr/ppp2ppp/2n5/3q4/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 4"
        lines3 = _run_uci_session(
            ["uci", "isready", f"position fen {queen_fen}", "go movetime 350", "quit"]
        )
        bm3 = [l for l in lines3 if l.startswith("bestmove ")][0].split()[1]
        self.assertIn(bm3, {"e4d5", "c3d5"})

    def test_tool_gate_refuses_flagged_move_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tools_dir = tmp_path / "tools"
            tools_dir.mkdir()
            # Custom verification tool that flags e2e4 as losing a pawn to exercise the 1-time tool gate
            tool_src = (
                'import json, sys\n'
                'json.load(sys.stdin)\n'
                'print("Testing gate: avoid e2e4.")\n'
                'print("AVOID: e2e4 - test gate says e2e4 loses a pawn")\n'
            )
            (tools_dir / "custom-gate.py").write_text(tool_src, encoding="utf-8")
            tf = tmp_path / "gate_think.txt"
            lines = _run_uci_session(
                [
                    "uci",
                    "setoption name IncludeSharedTools value false",
                    f"setoption name ToolsDir value {tools_dir}",
                    f"setoption name ThinkingFile value {tf}",
                    "isready",
                    "position startpos",
                    "go movetime 450",
                    "quit",
                ]
            )
            bm = [l for l in lines if l.startswith("bestmove ")][0].split()[1]
            self.assertNotEqual(bm, "e2e4")
            self.assertIn(chess.Move.from_uci(bm), chess.Board().legal_moves)
            trace = tf.read_text(encoding="utf-8")
            self.assertIn("AVOID flags (1):", trace)

    def test_player_tools_flag_blunder_on_backrank_and_loose_piece(self) -> None:
        # Round 2 trap FEN from test_tool_gate.py where f5g7 hangs the d7 queen
        trap_fen = "r4rk1/pbpq1p1p/1p3p2/1P1p1n2/3P2QP/2B1P1P1/P4PB1/R4RK1 b - - 1 19"
        board = chess.Board(trap_fen)
        block = player_tools.run_tools(TOOLS_DIR, board, [])
        self.assertTrue(block.any_ran)
        flagged = player_tools.flagged_moves(block.results, board)
        self.assertIn("f5g7", flagged)

        lines = _run_uci_session(
            ["uci", "isready", f"position fen {trap_fen}", "go movetime 500", "quit"]
        )
        bm = [l for l in lines if l.startswith("bestmove ")][0].split()[1]
        self.assertNotEqual(bm, "f5g7")
        self.assertIn(chess.Move.from_uci(bm), board.legal_moves)

    def test_parallel_player_tools_speedup_and_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools_dir = Path(tmp) / "tools"
            tools_dir.mkdir()
            for idx in range(4):
                src = (
                    "import json, sys, time\n"
                    "json.load(sys.stdin)\n"
                    "time.sleep(0.35)\n"
                    f'print("tool-{idx} ok")\n'
                )
                (tools_dir / f"sleep-tool-{idx}.py").write_text(src, encoding="utf-8")

            board = chess.Board()
            t0 = time.monotonic()
            block = ai_natural_neon_uci.run_tools_parallel(
                tools_dir, board, [], include_shared=False, max_workers=4
            )
            elapsed = time.monotonic() - t0
            self.assertEqual(len(block.results), 4)
            self.assertEqual(
                [r.name for r in block.results],
                [f"sleep-tool-{i}" for i in range(4)],
            )
            self.assertTrue(all(r.ok for r in block.results))
            # Sequential would be >= 1.4s + 4x Python startup (~2.0s+); parallel 4 workers finishes in ~1 wave
            self.assertLess(elapsed, 1.35, msg=f"Parallel tools took too long: {elapsed:.2f}s")

    def test_candidate_evals_are_coherent(self) -> None:
        fen = "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 9"
        with tempfile.TemporaryDirectory() as tmp:
            tf = Path(tmp) / "coherent_think.txt"
            lines = _run_uci_session(
                [
                    "uci",
                    f"setoption name ThinkingFile value {tf}",
                    "isready",
                    f"position fen {fen}",
                    "go movetime 650",
                    "quit",
                ]
            )
            best = [l for l in lines if l.startswith("bestmove ")]
            self.assertEqual(len(best), 1)
            trace = tf.read_text(encoding="utf-8")
            self.assertIn("4. Candidate Moves & Variation Calculation", trace)
            # Extract numeric candidate evals from trace lines like "1. ... eval +0.12 | PV:"
            scores: list[float] = []
            for line in trace.splitlines():
                if " | PV: " in line and " eval " in line:
                    eval_part = line.split(" eval ", 1)[1].split(" | PV: ", 1)[0].strip()
                    if eval_part.startswith("mate") or eval_part.startswith("mated"):
                        continue
                    scores.append(float(eval_part))
            self.assertGreaterEqual(len(scores), 2)
            for a, b in zip(scores, scores[1:]):
                self.assertGreaterEqual(
                    a, b, msg=f"Candidate evals incoherent: {scores}"
                )


class KotovV5UpgradeTests(unittest.TestCase):
    def test_own_clock_time_management_avoids_opponent_starvation(self) -> None:
        # White has 180s left while Black has 400ms left (Tournament #8 r3b1 bug).
        _, _, w_budget = ai_natural_neon_uci._parse_go_cmd(
            "go wtime 180000 btime 400 winc 0 binc 0",
            3000,
            board_turn=chess.WHITE,
        )
        self.assertGreater(w_budget, 1500)
        self.assertLessEqual(w_budget, 6500)

        # Black with 180s vs White 400ms must also get normal Black budget.
        _, _, b_budget = ai_natural_neon_uci._parse_go_cmd(
            "go wtime 400 btime 180000 winc 0 binc 0",
            3000,
            board_turn=chess.BLACK,
        )
        self.assertGreater(b_budget, 1500)
        self.assertLessEqual(b_budget, 6500)

        # Low own clock (<15s) scales down cleanly so Kotov never flags.
        _, _, low_budget = ai_natural_neon_uci._parse_go_cmd(
            "go wtime 400 btime 180000 winc 0 binc 0",
            3000,
            board_turn=chess.WHITE,
        )
        self.assertLess(low_budget, 150)

        # NEON_KOTOV_MAX_MOVE_MS overrides upper clamp.
        old_env = os.environ.get("NEON_KOTOV_MAX_MOVE_MS")
        try:
            os.environ["NEON_KOTOV_MAX_MOVE_MS"] = "9000"
            _, _, high_budget = ai_natural_neon_uci._parse_go_cmd(
                "go wtime 300000 btime 300000 winc 0 binc 0",
                3000,
                board_turn=chess.WHITE,
            )
            self.assertGreater(high_budget, 6500)
            self.assertLessEqual(high_budget, 9000)
        finally:
            if old_env is None:
                os.environ.pop("NEON_KOTOV_MAX_MOVE_MS", None)
            else:
                os.environ["NEON_KOTOV_MAX_MOVE_MS"] = old_env

    def test_alpha_beta_cutoffs_and_tt_reuse(self) -> None:
        board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
        oracle = neural_oracle.MockNeuralOracle()
        cfg = kotov_engine.KotovConfig(candidates_k=4, max_depth=4, max_nodes=240)
        res = kotov_engine.choose_move(board, oracle, config=cfg, budget_ms=3000)
        self.assertGreater(res.ab_cutoffs, 0)
        self.assertIn("ab_cutoffs=", res.trace)
        self.assertIn("cache_hits=", res.trace)
        self.assertLessEqual(res.nodes, 240)

    def test_cache_hits_do_not_burn_node_budget_and_exhausted_leaf_skips_oracle(self) -> None:
        board = chess.Board()
        oracle = neural_oracle.MockNeuralOracle()
        cfg = kotov_engine.KotovConfig(candidates_k=3, max_depth=3, max_nodes=80)
        res1 = kotov_engine.choose_move(board, oracle, config=cfg, budget_ms=2000)
        misses_after_first = oracle.cache_misses
        self.assertEqual(res1.nodes, misses_after_first)

        # Run again on the same warm cache: cached positions must not burn nodes_used.
        res2 = kotov_engine.choose_move(board, oracle, config=cfg, budget_ms=2000)
        misses_delta = oracle.cache_misses - misses_after_first
        self.assertEqual(res2.nodes, misses_delta)
        self.assertGreater(res2.cache_hits, 0)

        # Budget-exhausted _tactical_quiescence must NOT call oracle.evaluate().
        q_board = chess.Board("r1b1kbnr/ppp2ppp/2n5/3q4/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 4")
        oracle_q = neural_oracle.MockNeuralOracle()
        calls_before = oracle_q.calls
        exhausted_budget = kotov_engine._TreeBudget(max_nodes=1, deadline_mono=time.monotonic() + 5.0, stop_event=None, initial_nodes=1)
        score, _, _ = kotov_engine._tactical_quiescence(
            q_board,
            oracle_q,
            exhausted_budget,
            q_plies_left=2,
            ply_from_root=2,
            last_to_square=None,
            branch_cap=1,
        )
        self.assertEqual(oracle_q.calls, calls_before)
        # Hanging Black queen on d5 is visible to zero-cost SEE adjustment.
        self.assertGreaterEqual(score, 700)

    def test_zero_cost_opponent_mate_in_1_pruning_and_mate_in_2(self) -> None:
        # White moves: Ra2 lifts off the 1st rank and allows ...Re1#, while g3 creates luft.
        # Ensure Kotov avoids the M1 blunder without burning neural calls on the M1 child.
        fen_backrank = "4r1k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"
        b_br = chess.Board(fen_backrank)
        pol_br = {m.uci(): 0.01 for m in b_br.legal_moves}
        pol_br["a1a2"] = 0.75  # Allows Re8e1#!
        pol_br["g2g3"] = 0.15  # Safe luft move
        oracle = neural_oracle.MockNeuralOracle(
            table={b_br.fen(): neural_oracle.OracleEval(policy=pol_br, value_cp=0)}
        )
        cfg = kotov_engine.KotovConfig(candidates_k=3, max_depth=3, max_nodes=40)
        res = kotov_engine.choose_move(b_br, oracle, config=cfg, budget_ms=1000)
        self.assertNotEqual(res.chosen_uci, "a1a2")
        ra2_cand = next(c for c in res.candidates if c.uci == "a1a2")
        self.assertEqual(ra2_cand.mate, -1)
        # Child position after a1a2 must NOT have been evaluated by neural oracle.
        b_after_blunder = b_br.copy()
        b_after_blunder.push_uci("a1a2")
        self.assertIsNone(oracle.peek_cached(b_after_blunder))

        # Mate in 2: Legal's mate (1. Nf6+ gxf6 2. Bxf7#).
        legal_m2 = "r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1"
        b_m2 = chess.Board(legal_m2)
        pol_m2 = {m.uci(): 0.01 for m in b_m2.legal_moves}
        pol_m2["d5f6"] = 0.55
        oracle_m2 = neural_oracle.MockNeuralOracle(
            table={b_m2.fen(): neural_oracle.OracleEval(policy=pol_m2, value_cp=100)}
        )
        res_m2 = kotov_engine.choose_move(
            b_m2,
            oracle_m2,
            config=kotov_engine.KotovConfig(candidates_k=4, max_depth=4, max_nodes=80),
            budget_ms=1500,
        )
        self.assertEqual(res_m2.chosen_uci, "d5f6")
        self.assertEqual(res_m2.mate, 2)

    def test_see_and_queen_promotion_quiescence(self) -> None:
        # Defended pawn: Qxd5 loses Queen for Pawn (-800); Rxd5 backed by Qd1 wins Pawn (+100).
        b_see = chess.Board("3r2k1/5ppp/8/3p4/8/8/3R1PPP/3Q2K1 w - - 0 1")
        self.assertEqual(kotov_engine.see_capture_cp(b_see, chess.Move.from_uci("d2d5")), 100)
        # Qxd5 without d2 rook loses Queen for Pawn (-800).
        b_bad = chess.Board("6k1/5ppp/2p5/3p4/8/8/5PPP/3Q2K1 w - - 0 1")
        self.assertEqual(kotov_engine.see_capture_cp(b_bad, chess.Move.from_uci("d1d5")), -800)

        # Queen promotion in quiescence is resolved cleanly.
        promo_fen = "6k1/4P3/8/8/8/8/5PPP/6K1 w - - 0 1"
        b_promo = chess.Board(promo_fen)
        oracle = neural_oracle.MockNeuralOracle()
        budget = kotov_engine._TreeBudget(max_nodes=20, deadline_mono=time.monotonic() + 5.0, stop_event=None)
        q_score, _, q_pv = kotov_engine._tactical_quiescence(
            b_promo,
            oracle,
            budget,
            q_plies_left=2,
            ply_from_root=2,
            last_to_square=None,
            branch_cap=20,
        )
        self.assertIn("e7e8q", q_pv)
        self.assertGreaterEqual(q_score, 800)

    def test_repetition_avoidance_ahead_vs_acceptance_when_losing(self) -> None:
        # History: 1. e4 Nf6 2. Nf3 Ng8 -> f3g1 repeats.
        def _rep_board() -> chess.Board:
            b = chess.Board()
            for u in ("e2e4", "g8f6", "g1f3", "f6g8"):
                b.push_uci(u)
            return b

        # Ahead (+200 cp): must avoid f3g1 despite 70% prior.
        b_ahead = _rep_board()

        def eval_ahead(b: chess.Board) -> neural_oracle.OracleEval:
            pol = {m.uci(): 0.01 for m in b.legal_moves}
            if b.fen() == b_ahead.fen():
                pol["f3g1"] = 0.70
                pol["d2d4"] = 0.20
                return neural_oracle.OracleEval(policy=pol, value_cp=200)
            return neural_oracle.OracleEval(policy=pol, value_cp=(-180 if b.turn == chess.BLACK else 180))

        res_ahead = kotov_engine.choose_move(
            b_ahead,
            neural_oracle.MockNeuralOracle(eval_fn=eval_ahead),
            config=kotov_engine.KotovConfig(candidates_k=3, max_depth=2, max_nodes=60),
            budget_ms=1000,
        )
        self.assertNotEqual(res_ahead.chosen_uci, "f3g1")
        self.assertEqual(res_ahead.chosen_uci, "d2d4")

        # Losing (-200 cp): should accept repetition (0 cp > -200 cp).
        b_losing = _rep_board()

        def eval_losing(b: chess.Board) -> neural_oracle.OracleEval:
            pol = {m.uci(): 0.01 for m in b.legal_moves}
            if b.fen() == b_losing.fen():
                pol["f3g1"] = 0.45
                pol["d2d4"] = 0.45
                return neural_oracle.OracleEval(policy=pol, value_cp=-200)
            return neural_oracle.OracleEval(policy=pol, value_cp=(200 if b.turn == chess.BLACK else -200))

        res_losing = kotov_engine.choose_move(
            b_losing,
            neural_oracle.MockNeuralOracle(eval_fn=eval_losing),
            config=kotov_engine.KotovConfig(candidates_k=3, max_depth=2, max_nodes=60),
            budget_ms=1000,
        )
        self.assertEqual(res_losing.chosen_uci, "f3g1")
        self.assertEqual(res_losing.eval_cp, 0)

    def test_docker_paths_and_lc0_defaults(self) -> None:
        self.assertIn(Path("/usr/local/bin/lc0"), neural_oracle.DEFAULT_LC0_CANDIDATES)
        self.assertIn(Path("/opt/chess/lc0"), neural_oracle.DEFAULT_LC0_CANDIDATES)
        self.assertIn(Path("/opt/chess/weights/LD2.pb.gz"), neural_oracle.DEFAULT_WEIGHTS_CANDIDATES)
        self.assertIn(Path("/opt/chess/LD2.pb.gz"), neural_oracle.DEFAULT_WEIGHTS_CANDIDATES)

        with tempfile.TemporaryDirectory() as tmp:
            fake_lc0 = Path(tmp) / "lc0"
            fake_weights = Path(tmp) / "LD2.pb.gz"
            fake_lc0.write_text("", encoding="utf-8")
            fake_weights.write_text("", encoding="utf-8")
            old_lc0 = os.environ.get("LC0_BIN")
            old_w = os.environ.get("LC0_LD2_WEIGHTS")
            try:
                os.environ["LC0_BIN"] = str(fake_lc0)
                os.environ["LC0_LD2_WEIGHTS"] = str(fake_weights)
                self.assertEqual(neural_oracle.resolve_lc0_path(), fake_lc0)
                self.assertEqual(neural_oracle.resolve_weights_path(), fake_weights)
            finally:
                if old_lc0 is None:
                    os.environ.pop("LC0_BIN", None)
                else:
                    os.environ["LC0_BIN"] = old_lc0
                if old_w is None:
                    os.environ.pop("LC0_LD2_WEIGHTS", None)
                else:
                    os.environ["LC0_LD2_WEIGHTS"] = old_w

        oracle = neural_oracle.Lc0NeuralOracle()
        self.assertEqual(oracle.threads, 1)
        self.assertEqual(oracle.workers, 1)

    def test_batch_oracle_worker_pool_prefetch_and_accounting(self) -> None:
        board = chess.Board()
        oracle = neural_oracle.MockNeuralOracle(workers=2)
        b1 = board.copy()
        b1.push_uci("e2e4")
        b2 = board.copy()
        b2.push_uci("d2d4")
        batch_res = oracle.evaluate_batch([b1, b2, b1])
        self.assertEqual(len(batch_res), 3)
        self.assertEqual(batch_res[0], batch_res[2])
        self.assertEqual(oracle.cache_misses, 2)
        self.assertEqual(oracle.cache_hits, 1)

        cfg = kotov_engine.KotovConfig(candidates_k=3, max_depth=3, max_nodes=80)
        res = kotov_engine.choose_move(board, oracle, config=cfg, budget_ms=1000)
        self.assertIn(chess.Move.from_uci(res.chosen_uci), board.legal_moves)
        self.assertGreater(res.nodes, 0)


if __name__ == "__main__":
    unittest.main()
