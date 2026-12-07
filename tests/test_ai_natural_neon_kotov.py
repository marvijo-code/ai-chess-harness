"""Tests for ai_natural_neon v4 Kotov Neural Intuition + Tree of Analysis."""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = ROOT / "engines" / "ai-natural-neon"
TOOLS_DIR = ROOT / "tools"
for p in (str(ENGINE_DIR), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import aichess_relay as relay  # noqa: E402
import kotov_engine  # noqa: E402
import llm_tournament_viewer as viewer  # noqa: E402
import neural_oracle  # noqa: E402
import ai_natural_neon_uci  # noqa: E402
import run_ai_natural_neon_climb as climb  # noqa: E402


class Lc0ParserTests(unittest.TestCase):
    def test_parse_verbose_move_stats_and_wdl(self) -> None:
        board = chess.Board()
        lines = [
            "info string e2e4  (282 ) N:       1 (+ 0) (P: 28.22%) (WL:  0.07838) (D:  0.464) (Q:  0.07838) (V:  0.07838)",
            "info string d2d4  (252 ) N:       0 (+ 0) (P: 24.10%) (WL:  0.05000) (D:  0.470) (Q:  0.05000) (V: -.-----)",
            "info string g1f3  (192 ) N:       0 (+ 0) (P: 18.00%) (WL:  0.04000) (D:  0.480) (Q:  0.04000) (V: -.-----)",
            "info depth 1 seldepth 1 time 8 nodes 1 nps 125 score cp 19 wdl 307 464 229 pv e2e4",
            "bestmove e2e4",
        ]
        ev = neural_oracle.parse_lc0_output(lines, board)
        self.assertAlmostEqual(ev.policy["e2e4"], 0.2822, places=4)
        self.assertAlmostEqual(ev.policy["d2d4"], 0.2410, places=4)
        self.assertAlmostEqual(ev.policy["g1f3"], 0.1800, places=4)
        self.assertEqual(ev.value_cp, 19)
        self.assertIsNotNone(ev.wdl)
        assert ev.wdl is not None
        self.assertAlmostEqual(ev.wdl[0], 0.307, places=3)
        self.assertAlmostEqual(ev.wdl[1], 0.464, places=3)
        self.assertAlmostEqual(ev.wdl[2], 0.229, places=3)
        self.assertEqual(ev.best_policy_move, "e2e4")

    def test_parse_v_fallback_and_mate_lines(self) -> None:
        board = chess.Board("6k1/5ppp/8/8/8/8/5Q2/R5K1 w - - 0 1")
        mate_lines = [
            "info string a1a8  (100 ) N:       1 (+ 0) (P: 91.50%) (V:  0.99900)",
            "info depth 1 nodes 1 score mate 1 wdl 1000 0 0 pv a1a8",
            "bestmove a1a8",
        ]
        ev_mate = neural_oracle.parse_lc0_output(mate_lines, board)
        self.assertEqual(ev_mate.mate, 1)
        self.assertEqual(ev_mate.value_cp, 10000)
        self.assertAlmostEqual(ev_mate.policy["a1a8"], 0.9150, places=4)

        v_only_lines = [
            "info string e2e4  (282 ) N:       1 (+ 0) (P: 45.00%) (V:  0.25000)",
            "bestmove e2e4",
        ]
        ev_v = neural_oracle.parse_lc0_output(v_only_lines, chess.Board())
        self.assertEqual(ev_v.value_cp, neural_oracle.wl_to_cp(0.25))

        with self.assertRaises(neural_oracle.NeuralOracleError):
            neural_oracle.parse_lc0_output(["bestmove e2e4"], chess.Board())


class KotovEngineTests(unittest.TestCase):
    def test_candidate_selection_prunes_30_plus_moves_to_k(self) -> None:
        # Complex middlegame position with > 35 legal moves.
        fen = "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w - - 0 9"
        board = chess.Board(fen)
        legal_ucis = [m.uci() for m in board.legal_moves]
        self.assertGreater(len(legal_ucis), 30)

        policy = {u: 0.002 for u in legal_ucis}
        # Assign dominant priors to 4 quiet/normal moves.
        policy["d4c5"] = 0.001
        top4 = [u for u in legal_ucis if u not in ("d4c5",)][:4]
        for idx, u in enumerate(top4):
            policy[u] = [0.38, 0.25, 0.16, 0.10][idx]

        root_eval = neural_oracle.OracleEval(policy=policy, value_cp=25, wdl=(0.35, 0.45, 0.20))
        cfg = kotov_engine.KotovConfig(candidates_k=4, max_depth=3, max_nodes=80)
        selected = kotov_engine.select_kotov_candidates(board, root_eval, cfg)
        selected_ucis = [mv.uci() for mv, _ in selected]

        self.assertEqual(selected_ucis[:4], top4)
        self.assertLessEqual(len(selected), 6)

    def test_tree_of_analysis_rejects_high_policy_blunder_with_tactical_refutation(self) -> None:
        # White to move: e2e4 has huge 70% neural policy prior, but allows an immediate
        # devastating tactical reply d8h4 / f7f2 style blunder modeled by oracle values;
        # d2d4 has 20% prior and stays +40 cp.
        board = chess.Board()
        table: dict[str, neural_oracle.OracleEval] = {}

        # Root: e2e4 has 70% prior, d2d4 has 20% prior.
        root_policy = {m.uci(): 0.005 for m in board.legal_moves}
        root_policy["e2e4"] = 0.70
        root_policy["d2d4"] = 0.20
        root_policy["g1f3"] = 0.05
        table[board.fen()] = neural_oracle.OracleEval(policy=root_policy, value_cp=20, wdl=(0.31, 0.47, 0.22))

        # After 1. e4: Black has winning reply e7e5 -> Black is +550 cp (White -550 cp).
        b_e4 = board.copy()
        b_e4.push_uci("e2e4")
        e4_pol = {m.uci(): 0.01 for m in b_e4.legal_moves}
        e4_pol["e7e5"] = 0.80
        table[b_e4.fen()] = neural_oracle.OracleEval(policy=e4_pol, value_cp=550)

        b_e4_e5 = b_e4.copy()
        b_e4_e5.push_uci("e7e5")
        table[b_e4_e5.fen()] = neural_oracle.OracleEval(
            policy={m.uci(): 1.0 / b_e4_e5.legal_moves.count() for m in b_e4_e5.legal_moves},
            value_cp=-550,
        )

        # After 1. d4: balanced +35 cp for White (Black -35 cp).
        b_d4 = board.copy()
        b_d4.push_uci("d2d4")
        d4_pol = {m.uci(): 0.01 for m in b_d4.legal_moves}
        d4_pol["d7d5"] = 0.80
        table[b_d4.fen()] = neural_oracle.OracleEval(policy=d4_pol, value_cp=-35)

        b_d4_d5 = b_d4.copy()
        b_d4_d5.push_uci("d7d5")
        table[b_d4_d5.fen()] = neural_oracle.OracleEval(
            policy={m.uci(): 1.0 / b_d4_d5.legal_moves.count() for m in b_d4_d5.legal_moves},
            value_cp=35,
        )

        def eval_fn(b: chess.Board) -> neural_oracle.OracleEval:
            # Neutral fallback inside MockNeuralOracle only for deeper quiet nodes of d4/Nf3
            pol = {m.uci(): 1.0 / b.legal_moves.count() for m in b.legal_moves}
            if b.move_stack and b.move_stack[0].uci() == "e2e4":
                val = 550 if b.turn == chess.BLACK else -550
                return neural_oracle.OracleEval(policy=pol, value_cp=val)
            if b.move_stack and b.move_stack[0].uci() == "d2d4":
                val = -35 if b.turn == chess.BLACK else 35
                return neural_oracle.OracleEval(policy=pol, value_cp=val)
            val = 10 if b.turn == chess.WHITE else -10
            return neural_oracle.OracleEval(policy=pol, value_cp=val)

        oracle = neural_oracle.MockNeuralOracle(table=table, eval_fn=eval_fn)
        cfg = kotov_engine.KotovConfig(candidates_k=3, max_depth=3, max_nodes=80)
        res = kotov_engine.choose_move(board, oracle, config=cfg, budget_ms=2000)

        self.assertEqual(res.chosen_uci, "d2d4")
        self.assertLessEqual(res.nodes, 80)
        e4_cand = next(c for c in res.candidates if c.uci == "e2e4")
        self.assertTrue(e4_cand.status.startswith("REFUTED"), msg=e4_cand.status)
        self.assertIn("Eval: +35 cp", res.trace)
        self.assertIn("PV: d4", res.trace)

    def test_immediate_mate_in_1_detected_even_with_low_policy(self) -> None:
        mate1_fen = "6k1/5ppp/8/8/8/8/5Q2/R5K1 w - - 0 1"
        board = chess.Board(mate1_fen)
        policy = {m.uci(): 0.01 for m in board.legal_moves}
        policy["f2f7"] = 0.80
        policy["a1a8"] = 0.01  # Mate in 1 given tiny prior by neural head
        oracle = neural_oracle.MockNeuralOracle(
            table={board.fen(): neural_oracle.OracleEval(policy=policy, value_cp=400)}
        )
        res = kotov_engine.choose_move(board, oracle, budget_ms=1000)
        self.assertEqual(res.chosen_uci, "a1a8")
        self.assertEqual(res.mate, 1)
        self.assertEqual(res.eval_cp, 10000)
        self.assertIn("Eval: +M1", res.trace)

    def test_lru_cache_hits_on_repeated_position(self) -> None:
        oracle = neural_oracle.MockNeuralOracle()
        b = chess.Board()
        ev1 = oracle.evaluate(b)
        ev2 = oracle.evaluate(b)
        self.assertEqual(ev1, ev2)
        self.assertEqual(oracle.cache_misses, 1)
        self.assertEqual(oracle.cache_hits, 1)

    def test_avoids_repetition_when_ahead_above_80cp(self) -> None:
        # 1. e4 Nf6 2. Nf3 Ng8 -> now f3g1 returns to 1. e4 (2-fold repetition).
        board = chess.Board()
        for u in ("e2e4", "g8f6", "g1f3", "f6g8"):
            board.push_uci(u)
        self.assertFalse(board.is_repetition(2))

        def eval_fn(b: chess.Board) -> neural_oracle.OracleEval:
            pol = {m.uci(): 0.01 for m in b.legal_moves}
            if b.fen() == board.fen():
                pol["f3g1"] = 0.65
                pol["d2d4"] = 0.25
                return neural_oracle.OracleEval(policy=pol, value_cp=250)
            val = -240 if b.turn == chess.BLACK else 240
            return neural_oracle.OracleEval(policy=pol, value_cp=val)

        oracle = neural_oracle.MockNeuralOracle(eval_fn=eval_fn)
        cfg = kotov_engine.KotovConfig(candidates_k=3, max_depth=2, max_nodes=60)
        res = kotov_engine.choose_move(board, oracle, config=cfg, budget_ms=1000)
        self.assertNotEqual(res.chosen_uci, "f3g1")
        self.assertEqual(res.chosen_uci, "d2d4")

    def test_strict_failure_without_fallback_when_oracle_missing(self) -> None:
        # Direct Lc0NeuralOracle raises NeuralOracleError.
        bad_oracle = neural_oracle.Lc0NeuralOracle(
            lc0_path="/nonexistent/path/to/lc0_missing",
            weights_path="/nonexistent/path/to/LD2.pb.gz",
        )
        with self.assertRaises(neural_oracle.NeuralOracleError):
            kotov_engine.choose_move(chess.Board(), bad_oracle, budget_ms=500)

        # Subprocess UCI in default kotov mode fails loudly with bestmove 0000 (NO fallback!).
        env = os.environ.copy()
        env.pop("NEON_ENGINE_MODE", None)
        env["NEON_LC0_PATH"] = "/nonexistent/path/to/lc0_missing"
        env["NEON_LC0_WEIGHTS"] = "/nonexistent/path/to/LD2.pb.gz"
        proc = subprocess.run(
            [sys.executable, str(ENGINE_DIR / "ai_natural_neon_uci.py")],
            input="uci\nisready\nposition startpos\ngo movetime 300\nquit\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            env=env,
            cwd=str(ROOT),
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        self.assertIn("id name ai_natural_neon (Kotov Neural)", lines)
        self.assertTrue(any("ERROR:" in ln and "neural oracle" in ln for ln in lines), msg=lines)
        self.assertIn("bestmove 0000", lines)
        # Ensure no legal move was emitted as a fallback.
        best_lines = [ln for ln in lines if ln.startswith("bestmove ")]
        self.assertEqual(best_lines, ["bestmove 0000"])


class UciAndViewerCompatibilityTests(unittest.TestCase):
    def test_uci_loop_with_injected_oracle_emits_thinking_b64_and_file(self) -> None:
        oracle = neural_oracle.MockNeuralOracle()
        with tempfile.TemporaryDirectory() as tmp:
            tf = Path(tmp) / "kotov_think.txt"
            stdin = io.StringIO(
                "\n".join(
                    [
                        "uci",
                        f"setoption name ThinkingFile value {tf}",
                        "setoption name IncludeSharedTools value false",
                        "setoption name ToolsDir value ",
                        "isready",
                        "position startpos",
                        "go movetime 500",
                        "quit",
                    ]
                )
                + "\n"
            )
            stdout = io.StringIO()
            ai_natural_neon_uci.run_uci_loop(stdin=stdin, stdout=stdout, injected_oracle=oracle)
            lines = [ln.strip() for ln in stdout.getvalue().splitlines() if ln.strip()]
            self.assertIn("id name ai_natural_neon (Kotov Neural)", lines)
            self.assertIn("uciok", lines)
            self.assertIn("readyok", lines)
            b64_lines = [ln for ln in lines if ln.startswith("info string THINKING_B64 ")]
            self.assertEqual(len(b64_lines), 1)
            decoded = base64.b64decode(b64_lines[0].split(" ", 3)[3]).decode("utf-8")
            self.assertEqual(decoded, tf.read_text(encoding="utf-8"))
            self.assertIn("Engine: ai_natural_neon (Kotov Neural v5 - LD2 + Selective Tree)", decoded)
            self.assertIn("Kotov Tree of Analysis:", decoded)
            self.assertIn("cache_hits=", decoded)
            self.assertIn("ab_cutoffs=", decoded)
            self.assertNotIn("\u2013", decoded)
            self.assertNotIn("\u2014", decoded)

            best = [ln for ln in lines if ln.startswith("bestmove ")]
            self.assertEqual(len(best), 1)
            mv = chess.Move.from_uci(best[0].split()[1])
            self.assertIn(mv, chess.Board().legal_moves)

    def test_viewer_parse_thinking_eval_and_move_eval_compat(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node binary not installed")

        page = viewer.PAGE
        evalbar_js = page[page.index("// EVAL-BAR-START"):page.index("// EVAL-BAR-END")]

        oracle = neural_oracle.MockNeuralOracle()
        b_white = chess.Board()
        res_w = kotov_engine.choose_move(b_white, oracle, budget_ms=400)
        b_black = chess.Board()
        b_black.push_uci("e2e4")
        res_b = kotov_engine.choose_move(b_black, oracle, budget_ms=400)

        payload = {
            "w_trace": res_w.trace,
            "w_cp": res_w.eval_cp,
            "w_san": res_w.chosen_san,
            "b_trace": res_b.trace,
            "b_cp": res_b.eval_cp,
            "b_san": res_b.chosen_san,
        }
        js_harness = (
            "function esc(s) { return String(s === null || s === undefined ? '' : s); }\n"
            "function pn(n) { return String(n === null || n === undefined ? '' : n); }\n"
            "var data = { analysis_engine: null }, analysisOn = true, liveEvalHold = {}, replayEval = {}, replayFetchAt = 0;\n"
            "var API_BASE = '', archiveId = null;\n"
            "function fetch() { return Promise.reject(new Error('offline')); }\n"
            + evalbar_js
            + "\nconst p = "
            + json.dumps(payload)
            + ";\n"
            "const g = {\n"
            "  id: 'g1', status: 'live', white: 'ai_natural_neon', black: 'Stockfish 19', result: '*',\n"
            "  moves: [\n"
            "    { ply: 1, side: 'white', san: p.w_san, eval_cp: p.w_cp, comment: p.w_trace },\n"
            "    { ply: 2, side: 'black', san: p.b_san, eval_cp: p.b_cp, comment: p.b_trace }\n"
            "  ]\n"
            "};\n"
            "const pw = parseThinkingEval(p.w_trace, 'white', 'ai_natural_neon');\n"
            "const pb = parseThinkingEval(p.b_trace, 'black', 'ai_natural_neon');\n"
            "const mw = moveEval(g, g.moves[0]);\n"
            "const mb = moveEval(g, g.moves[1]);\n"
            "console.log(JSON.stringify({ pw, pb, mw, mb }));\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            js_file = Path(tmp) / "check_eval.js"
            js_file.write_text(js_harness, encoding="utf-8")
            proc = subprocess.run([node, str(js_file)], capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout.strip())
        self.assertEqual(out["pw"]["cp"], res_w.eval_cp)
        self.assertEqual(out["pb"]["cp"], -res_b.eval_cp)
        self.assertEqual(out["mw"]["cp"], res_w.eval_cp)
        self.assertEqual(out["mb"]["cp"], -res_b.eval_cp)
        self.assertTrue(bool(out["pw"]["pv"]))
        self.assertTrue(bool(out["pb"]["pv"]))

    def test_climb_relay_streams_both_neon_and_sf19_thinking(self) -> None:
        from tests.test_ai_natural_neon_climb import MOCK_UCI_SCRIPT

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mock_script = root / "mock_uci.py"
            mock_script.write_text(MOCK_UCI_SCRIPT, encoding="utf-8")

            store = relay.Store(root / "relay_data", log=lambda *_: None)
            pub, ing = relay.make_servers(store, b"test-ingest-token-123456", "127.0.0.1", 0, 0, log=lambda *_: None)
            ing_port = ing.server_address[1]
            t_ing = threading.Thread(target=ing.serve_forever, daemon=True)
            t_ing.start()
            try:
                client = climb.RelayClient(f"http://127.0.0.1:{ing_port}", "test-ingest-token-123456")

                def factory(cmd, name, is_sf=False):
                    role = "sf" if is_sf else "neon"
                    return climb.UciClient([sys.executable, str(mock_script), role], name=name, is_sf=is_sf)

                summary = climb.run_bo3_match(
                    depth=4,
                    attempt=1,
                    match_number=7,
                    target_depth=9,
                    engine_cmd=[sys.executable, str(mock_script), "neon"],
                    sf_path=str(mock_script),
                    live_dir=root / "live",
                    matches_dir=root / "matches",
                    climb_dir=root / "climb",
                    memory_repo=root / "mem",
                    engine_dir=root / "eng",
                    engine_factory=factory,
                    run_reflect=False,
                    relay_client=client,
                )
                self.assertEqual(summary["gate"], "PASSED")
                self.assertIsNotNone(store.state)
                assert store.state is not None
                self.assertEqual(store.state["id"], summary["slug"])
                # Verify relay received thinking for both ply 1 (neon) and ply 2 (sf19).
                t1 = store.read_thinking("r1b1", 1, 0)
                t2 = store.read_thinking("r1b1", 2, 0)
                self.assertTrue(t1["exists"])
                self.assertTrue(t2["exists"])
                self.assertIn("Engine: Stockfish 19", t2["text"])
            finally:
                ing.shutdown()
                ing.server_close()
                pub.server_close()


if __name__ == "__main__":
    unittest.main()
