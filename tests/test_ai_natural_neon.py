"""Tests for ai_natural_neon Rust core, Python UCI wrapper, and player_tools integration."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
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
import ai_chess_memory  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()
