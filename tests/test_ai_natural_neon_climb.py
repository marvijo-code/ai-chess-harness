"""Unit tests for ai_natural_neon Bo3 ladder, reflector, and logo sprite."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import ai_chess_memory  # noqa: E402
import ai_natural_neon_reflect as reflector  # noqa: E402
import aichess_logos as logos  # noqa: E402
import llm_tournament_viewer as viewer  # noqa: E402
import player_tools  # noqa: E402
import run_ai_natural_neon_climb as climb  # noqa: E402


MOCK_UCI_SCRIPT = r'''
import sys
from pathlib import Path
import chess

WHITE_SCRIPT = ["e2e4", "f1c4", "d1h5", "h5f7"]
BLACK_SCRIPT = ["e7e5", "b8c6", "g8f6"]
SCRIPT_B_WHITE = ["e2e4", "a2a3", "b2b3", "c2c3"]
SCRIPT_B_BLACK = ["e7e5", "f8c5", "d8h4", "h4f2"]

role = sys.argv[1]
think_file = None

def parse_board(tokens):
    if "fen" in tokens:
        idx = tokens.index("fen")
        fen = " ".join(tokens[idx + 1 : idx + 7])
        board = chess.Board(fen)
        if "moves" in tokens:
            midx = tokens.index("moves")
            for u in tokens[midx + 1 :]:
                board.push_uci(u)
        return board
    return chess.Board()

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "uci":
        print(f"id name Mock_{role}")
        print("option name ThinkingFile type string default ")
        print("uciok", flush=True)
    elif line == "isready":
        print("readyok", flush=True)
    elif line.startswith("setoption name ThinkingFile value "):
        think_file = Path(line.split("value ", 1)[1].strip())
    elif line == "ucinewgame":
        pass
    elif line.startswith("position "):
        board = parse_board(line.split())
    elif line.startswith("go "):
        ply = len(board.move_stack)
        if role == "neon":
            # Win as white (attempt 1 game 1) and as black (attempt 1 game 2)
            # In game 1 neon is white; in game 2 neon is black.
            if board.turn == chess.WHITE:
                idx = ply // 2
                cand = WHITE_SCRIPT[idx] if idx < len(WHITE_SCRIPT) else None
            else:
                idx = ply // 2
                cand = SCRIPT_B_BLACK[idx] if idx < len(SCRIPT_B_BLACK) else None
        else:
            if board.turn == chess.BLACK:
                idx = ply // 2
                cand = BLACK_SCRIPT[idx] if idx < len(BLACK_SCRIPT) else None
            else:
                idx = ply // 2
                cand = SCRIPT_B_WHITE[idx] if idx < len(SCRIPT_B_WHITE) else None

        chosen = None
        if cand:
            m = chess.Move.from_uci(cand)
            if m in board.legal_moves:
                chosen = m
        if chosen is None:
            chosen = next(iter(board.legal_moves))
        if role == "neon" and think_file is not None:
            think_file.parent.mkdir(parents=True, exist_ok=True)
            think_file.write_text(f"Evaluating candidate {chosen.uci()} for tactical pressure.\n", encoding="utf-8")
        print(f"info depth 4 score cp 45 pv {chosen.uci()}")
        print(f"bestmove {chosen.uci()}", flush=True)
    elif line == "quit":
        break
'''


class Bo3GateTests(unittest.TestCase):
    def test_evaluate_bo3_match_all_outcomes(self):
        # Early-stop on any loss
        self.assertEqual(climb.evaluate_bo3_match(0, 0, 1), "FAILED")
        self.assertEqual(climb.evaluate_bo3_match(1, 0, 1), "FAILED")
        self.assertEqual(climb.evaluate_bo3_match(0, 1, 1), "FAILED")
        # Early-clinch on 2 wins with 0 losses
        self.assertEqual(climb.evaluate_bo3_match(2, 0, 0), "PASSED")
        self.assertEqual(climb.evaluate_bo3_match(2, 1, 0), "PASSED")
        # Full 3 games played
        self.assertEqual(climb.evaluate_bo3_match(1, 2, 0), "PASSED")
        self.assertEqual(climb.evaluate_bo3_match(0, 3, 0), "FAILED")
        # In progress
        self.assertEqual(climb.evaluate_bo3_match(0, 0, 0), "IN_PROGRESS")
        self.assertEqual(climb.evaluate_bo3_match(1, 0, 0), "IN_PROGRESS")
        self.assertEqual(climb.evaluate_bo3_match(1, 1, 0), "IN_PROGRESS")
        self.assertEqual(climb.evaluate_bo3_match(0, 2, 0), "IN_PROGRESS")


class ClimbAndViewerTests(unittest.TestCase):
    def test_bo3_match_emits_viewer_state_and_thinking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mock_script = root / "mock_uci.py"
            mock_script.write_text(MOCK_UCI_SCRIPT, encoding="utf-8")

            live_dir = root / "live"
            matches_dir = root / "matches"
            climb_dir = root / "climb"
            memory_repo = root / "memory_repo"
            engine_dir = root / "engine"

            def factory(cmd, name, is_sf=False):
                role = "sf" if is_sf else "neon"
                return climb.UciClient([sys.executable, str(mock_script), role], name=name, is_sf=is_sf)

            summary = climb.run_bo3_match(
                depth=4,
                attempt=1,
                match_number=1,
                target_depth=9,
                engine_cmd=[sys.executable, str(mock_script), "neon"],
                sf_path=str(mock_script),
                live_dir=live_dir,
                matches_dir=matches_dir,
                climb_dir=climb_dir,
                memory_repo=memory_repo,
                engine_dir=engine_dir,
                engine_factory=factory,
                run_reflect=True,
            )

            self.assertEqual(summary["gate"], "PASSED")
            self.assertEqual((summary["wins"], summary["draws"], summary["losses"]), (2, 0, 0))

            state_path = Path(summary["state_path"])
            pointer_path = live_dir / "current.json"
            self.assertTrue(state_path.is_file())
            self.assertTrue(pointer_path.is_file())
            self.assertEqual(viewer.pointer_state(pointer_path), state_path)

            state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertTrue(state["finished"])
            self.assertEqual(state["winner"], "ai_natural_neon")
            self.assertEqual(len(state["games"]), 2)  # Early clinch 2-0
            self.assertEqual(state["ladder"]["players"]["ai_natural_neon"]["depth"], 4)
            self.assertEqual(state["ladder"]["players"]["ai_natural_neon"]["streak"], 2)

            # Verify viewer header config keys (no undefined fields)
            cfg = state["config"]
            self.assertEqual(cfg["maxAttempts"], 1)
            self.assertEqual(cfg["startElo"], 1500)
            self.assertEqual(cfg["eloK"], 32)
            self.assertEqual(cfg["timeControlMs"], 600000)
            self.assertEqual(cfg["incrementMs"], 0)

            # Verify persistent climb.log milestones
            climb_log = climb_dir / "climb.log"
            self.assertTrue(climb_log.is_file())
            log_text = climb_log.read_text(encoding="utf-8")
            self.assertIn("attempt_start", log_text)
            self.assertIn("game_start", log_text)
            self.assertIn("game_finish", log_text)
            self.assertIn("attempt_finish", log_text)

            summary_row = viewer.tournament_summary(state)
            self.assertEqual(summary_row["champion"], "ai_natural_neon")
            self.assertTrue(summary_row["finished"])

            # Verify ThinkingFile was written and readable by viewer.read_thinking
            think_path = viewer.thinking_path(state_path, "r1b1", 1)
            self.assertTrue(think_path.is_file())
            think_res = viewer.read_thinking(think_path)
            self.assertTrue(think_res["exists"])
            self.assertIn("Evaluating candidate", think_res["text"])

            # Verify PGN archive
            self.assertTrue(Path(summary["pgn_path"]).is_file())


    def test_depth_scaled_movetime_helper(self):
        # Default step_ms=0 preserves backward-compatible constant movetime
        for d in range(4, 10):
            self.assertEqual(climb.compute_depth_movetime_ms(2500, d, start_depth=4, step_ms=0), 2500)

        # --movetime-ms 2500 --depth-movetime-step-ms 500 scales D4..D9 cleanly
        expected = {4: 2500, 5: 3000, 6: 3500, 7: 4000, 8: 4500, 9: 5000}
        for d, exp in expected.items():
            self.assertEqual(climb.compute_depth_movetime_ms(2500, d, start_depth=4, step_ms=500), exp)

        # Capped sensibly at high depths
        self.assertEqual(climb.compute_depth_movetime_ms(2500, 30, start_depth=4, step_ms=500, cap_ms=10000), 10000)


class ReflectorTests(unittest.TestCase):
    def test_reflector_diagnoses_blunder_creates_valid_tool_and_updates_memory(self):
        # White plays 1. f3 e5 2. g4 Qh4# (king_exposure + missed_mate_or_backrank)
        pgn = (
            '[Event "Test"]\n'
            '[White "ai_natural_neon"]\n'
            '[Black "Stockfish 19"]\n'
            '[Result "0-1"]\n\n'
            '1. f3 e5 2. g4 Qh4# 0-1\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine_dir = root / "engine"
            memory_repo = root / "memory_repo"
            report_path = root / "report.json"

            report = reflector.reflect_on_game(
                pgn,
                game_id="r1b1",
                engine_side="white",
                termination="checkmate",
                result="0-1",
                depth=4,
                engine_dir=engine_dir,
                memory_repo=memory_repo,
                report_path=report_path,
            )

            self.assertTrue(report_path.is_file())
            classes = {w["mistake_class"] for w in report.weaknesses}
            self.assertIn("missed_mate_or_backrank", classes)
            self.assertTrue(report.tools_created)
            self.assertTrue(report.memory_updated)

            # Validate every created tool with player_tools.validate_tool_edit
            for fname in report.tools_created:
                tpath = engine_dir / "tools" / fname
                self.assertTrue(tpath.is_file())
                ok, reason = player_tools.validate_tool_edit(
                    f"tools/{fname}", tpath.read_text(encoding="utf-8"), lint=True
                )
                self.assertTrue(ok, reason)

            # Validate MEMORY.md against ai_chess_memory caps and mirror
            mem_text = (engine_dir / "MEMORY.md").read_text(encoding="utf-8")
            self.assertLessEqual(len(mem_text.encode("utf-8")), ai_chess_memory.MEMORY_MAX_BYTES)
            self.assertEqual(ai_chess_memory.line_problems("MEMORY.md", mem_text, ""), [])
            mirrored_mem = memory_repo / "agents" / "ai-natural-neon" / "MEMORY.md"
            self.assertTrue(mirrored_mem.is_file())

    def test_reflector_respects_8_tool_cap_and_sharpens_existing(self):
        pgn = (
            '[Event "Test"]\n'
            '[White "ai_natural_neon"]\n'
            '[Black "Stockfish 19"]\n'
            '[Result "0-1"]\n\n'
            '1. f3 e5 2. g4 Qh4# 0-1\n'
        )
        dummy_tool = (
            '"""Custom tactical and king safety check."""\n'
            'import json, sys, chess\n'
            'def main():\n'
            '    _ = json.loads(sys.stdin.read() or "{}")\n'
            '    print("ok")\n'
            'if __name__ == "__main__":\n'
            '    main()\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine_dir = root / "engine"
            tools_dir = engine_dir / "tools"
            tools_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(player_tools.MAX_TOOL_FILES):
                name = "custom-king-watch.py" if idx == 0 else f"custom-tool-{idx}.py"
                (tools_dir / name).write_text(dummy_tool, encoding="utf-8")

            memory_repo = root / "memory_repo"
            report_path = root / "report.json"
            report = reflector.reflect_on_game(
                pgn,
                game_id="r1b1",
                engine_side="white",
                termination="checkmate",
                result="0-1",
                depth=5,
                engine_dir=engine_dir,
                memory_repo=memory_repo,
                report_path=report_path,
            )

            # Never exceed 8 tools
            tool_files = list(tools_dir.glob("*.py"))
            self.assertEqual(len(tool_files), player_tools.MAX_TOOL_FILES)
            self.assertEqual(report.tools_created, [])
            self.assertTrue(report.tools_updated or report.tools_skipped)
            if report.tools_updated:
                self.assertIn("custom-king-watch.py", report.tools_updated)
                updated_text = (tools_dir / "custom-king-watch.py").read_text(encoding="utf-8")
                ok, reason = player_tools.validate_tool_edit("tools/custom-king-watch.py", updated_text, lint=True)
                self.assertTrue(ok, reason)
            self.assertTrue(report.memory_updated)
            self.assertTrue((memory_repo / "agents" / "ai-natural-neon" / "MEMORY.md").is_file())

    def test_neon_logo_present_in_sprite(self):
        self.assertIn("neon", logos.LABELS)
        sprite = logos.sprite()
        self.assertIn('id="lg-neon"', sprite)
        self.assertIn('id="logo-neon"', sprite)


if __name__ == "__main__":
    unittest.main()
