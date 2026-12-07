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
import player_tools  # noqa: E402


def _run_uci_session(commands: list[str], *, env_extra: dict[str, str] | None = None, timeout: float = 30.0) -> list[str]:
    env = os.environ.copy()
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
        self.assertTrue(any("option name Threads type spin default 4" in l for l in lines))
        self.assertTrue(any("option name Hash type spin default 128" in l for l in lines))

    def test_smp_threads_and_clean_stop_quit(self) -> None:
        proc = subprocess.Popen(
            [sys.executable, str(UCI_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=str(ROOT),
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write("uci\nsetoption name Threads value 4\nsetoption name Hash value 32\nisready\n")
            proc.stdin.flush()
            ready = False
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                line = proc.stdout.readline().strip()
                if line == "readyok":
                    ready = True
                    break
            self.assertTrue(ready)
            proc.stdin.write("position startpos\ngo infinite\n")
            proc.stdin.flush()
            time.sleep(0.25)
            proc.stdin.write("stop\n")
            proc.stdin.flush()
            best_line = ""
            stop_deadline = time.monotonic() + 5.0
            while time.monotonic() < stop_deadline:
                line = proc.stdout.readline().strip()
                if line.startswith("bestmove "):
                    best_line = line
                    break
            self.assertTrue(best_line.startswith("bestmove "), msg="Engine did not stop cleanly")
            proc.stdin.write("quit\n")
            proc.stdin.flush()
            rc = proc.wait(timeout=5.0)
            self.assertEqual(rc, 0)
        finally:
            if proc.poll() is None:
                proc.kill()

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


if __name__ == "__main__":
    unittest.main()
