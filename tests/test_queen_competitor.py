"""Zero-GPU, zero-network unit tests for engines/queen-competitor."""

from __future__ import annotations

import base64
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import threading
import unittest
import urllib.request

import chess

ROOT = Path(__file__).resolve().parent.parent
QUEEN_DIR = ROOT / "engines" / "queen-competitor"
TOOLS_DIR = ROOT / "tools"
for path in (QUEEN_DIR, TOOLS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import aichess_logos as logos  # noqa: E402
import llm_tournament_viewer as viewer  # noqa: E402
import queen_server  # noqa: E402
import queen_uci  # noqa: E402


class _MockQueenRuntime:
    def __init__(self, handler_fn) -> None:
        self.model_dir = "princeton-nlp/queen_pawn-8"
        self.device = "NVIDIA L4 (mock)"
        self.dtype = "bfloat16"
        self._handler_fn = handler_fn
        self.requests: list[dict] = []

    def infer_move(self, *, fen: str, history: list[str], game_id: int, max_tokens: int):
        req = {
            "fen": fen,
            "history": history,
            "game_id": game_id,
            "max_tokens": max_tokens,
        }
        self.requests.append(req)
        return self._handler_fn(req)


class QueenCompetitorTests(unittest.TestCase):
    def _start_server(self, handler_fn):
        runtime = _MockQueenRuntime(handler_fn)
        server = ThreadingHTTPServer(("127.0.0.1", 0), queen_server.make_handler(runtime))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        host, port = server.server_address
        return server, runtime, f"http://{host}:{port}"

    def _run_uci(self, commands: list[str]) -> list[str]:
        stdin = io.StringIO("\n".join(commands) + "\n")
        stdout = io.StringIO()
        queen_uci.run_uci_loop(stdin=stdin, stdout=stdout)
        return [ln for ln in stdout.getvalue().splitlines() if ln.strip()]

    def test_uci_handshake_and_queen_logo(self):
        lines = self._run_uci(
            [
                "uci",
                "setoption name ServerUrl value http://127.0.0.1:9999",
                "setoption name RequestTimeoutSec value 45",
                "setoption name MaxTokens value 640",
                "isready",
                "quit",
            ]
        )
        self.assertTrue(any(ln.startswith("id name Queen") for ln in lines))
        self.assertIn("option name ServerUrl type string default http://127.0.0.1:8787", lines)
        self.assertIn("uciok", lines)
        self.assertIn("readyok", lines)

        self.assertIn("queen", logos.LABELS)
        sprite = logos.sprite()
        self.assertIn('id="lg-queen"', sprite)
        self.assertIn('id="logo-queen"', sprite)
        self.assertRegex(viewer.PAGE, re.compile(r'\[/queen/i,\s*"queen"\]'))

    def test_position_history_reconstruction_and_valid_move_thinking_output(self):
        decoded = (
            "ANALYSIS: Black develops the knight to c6 to defend the e5 pawn.\n"
            "BEST_MOVE: b8c6\n"
            "CRITICAL_LINE: b8c6 f1b5 a7a6\n"
            "PROMISING_MOVES: b8c6, g8f6\n"
            "EVALUATION: Equal opening position (+0.05).\n"
        )

        def ok_handler(req: dict):
            return queen_server.build_move_response(
                fen=req["fen"],
                best_move_uci="b8c6",
                move_source="structured",
                decoded_text=decoded,
                generated_tokens=612,
                elapsed_ms=1450,
            )

        server, runtime, base_url = self._start_server(ok_handler)
        try:
            with urllib.request.urlopen(base_url + "/healthz", timeout=5) as resp:
                health = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(health["ok"])
            self.assertEqual(health["dtype"], "bfloat16")

            with tempfile.TemporaryDirectory() as tmp:
                think_path = Path(tmp) / "queen_thinking.txt"
                lines = self._run_uci(
                    [
                        "uci",
                        f"setoption name ServerUrl value {base_url}",
                        f"setoption name ThinkingFile value {think_path}",
                        "position startpos moves e2e4 e7e5 g1f3",
                        "go movetime 5000",
                        "quit",
                    ]
                )

                self.assertEqual(len(runtime.requests), 1)
                sent = runtime.requests[0]
                b0 = chess.Board()
                expected_h0 = b0.fen()
                b0.push_uci("e2e4")
                expected_h1 = b0.fen()
                b0.push_uci("e7e5")
                expected_h2 = b0.fen()
                b0.push_uci("g1f3")
                self.assertEqual(sent["fen"], b0.fen())
                self.assertEqual(sent["history"], [expected_h0, expected_h1, expected_h2])

                think_text = think_path.read_text(encoding="utf-8")
                self.assertIn("ANALYSIS: Black develops the knight", think_text)
                self.assertIn("EVALUATION: Equal opening position (+0.05).", think_text)

                b64_lines = [ln for ln in lines if ln.startswith("info string THINKING_B64 ")]
                self.assertEqual(len(b64_lines), 1)
                decoded_b64 = base64.b64decode(b64_lines[0].split(" ", 3)[3]).decode("utf-8")
                self.assertIn("ANALYSIS: Black develops the knight", decoded_b64)

                comment_lines = [ln for ln in lines if ln.startswith("info string COMMENT ")]
                self.assertEqual(len(comment_lines), 1)
                self.assertIn("Queen Nc6", comment_lines[0])

                self.assertIn("bestmove b8c6", lines)
        finally:
            server.shutdown()
            server.server_close()

    def test_no_fallback_boundary_for_fallback_422_500_and_illegal_move(self):
        scenarios = [
            (
                "random_legal_fallback",
                lambda req: (
                    200,
                    {
                        "best_move_uci": "e2e4",
                        "move_source": "random_legal_fallback",
                        "decoded_text": "ANALYSIS: fallback",
                    },
                ),
            ),
            (
                "http_422",
                lambda req: (
                    422,
                    {"error": "queen_fallback_or_illegal", "move_source": "random_legal_fallback"},
                ),
            ),
            (
                "http_500",
                lambda req: (_ for _ in ()).throw(RuntimeError("gpu oom")),
            ),
            (
                "illegal_uci",
                lambda req: (
                    200,
                    {
                        "best_move_uci": "e1e8",
                        "move_source": "structured",
                        "decoded_text": "ANALYSIS: illegal",
                    },
                ),
            ),
        ]

        for label, handler_fn in scenarios:
            with self.subTest(scenario=label):
                server, _, base_url = self._start_server(handler_fn)
                try:
                    lines = self._run_uci(
                        [
                            "uci",
                            f"setoption name ServerUrl value {base_url}",
                            "position startpos",
                            "go movetime 1000",
                            "quit",
                        ]
                    )
                    self.assertIn("bestmove 0000", lines)
                    self.assertTrue(
                        any(ln.startswith("info string engine failure:") for ln in lines),
                        f"Missing engine failure info line for {label}: {lines}",
                    )
                finally:
                    server.shutdown()
                    server.server_close()

    def test_server_helpers_validate_and_parse_sections(self):
        start_fen = chess.STARTING_FEN
        ok_valid, reason_valid = queen_server.validate_queen_move(start_fen, "e2e4", "structured")
        self.assertTrue(ok_valid, reason_valid)

        ok_fb, reason_fb = queen_server.validate_queen_move(
            start_fen, "e2e4", "random_legal_fallback"
        )
        self.assertFalse(ok_fb)
        self.assertIn("random_legal_fallback", reason_fb)

        ok_illegal, reason_illegal = queen_server.validate_queen_move(
            start_fen, "e2e5", "structured"
        )
        self.assertFalse(ok_illegal)
        self.assertIn("illegal_move", reason_illegal)

        sample = (
            "ANALYSIS: Control the center immediately.\n"
            "BEST_MOVE: e2e4\n"
            "CRITICAL_LINE: e2e4 e7e5 g1f3\n"
            "PROMISING_MOVES: e2e4, d2d4\n"
            "EVALUATION: Equal with rich play (+0.10).\n"
        )
        status_ok, payload_ok = queen_server.build_move_response(
            fen=start_fen,
            best_move_uci="e2e4",
            move_source="structured",
            decoded_text=sample,
            generated_tokens=500,
            elapsed_ms=900,
        )
        self.assertEqual(status_ok, 200)
        self.assertEqual(payload_ok["best_move_uci"], "e2e4")
        self.assertEqual(payload_ok["critical_line"], ["e2e4", "e7e5", "g1f3"])
        self.assertEqual(payload_ok["evaluation_text"], "Equal with rich play (+0.10).")

        status_422, payload_422 = queen_server.build_move_response(
            fen=start_fen,
            best_move_uci="e2e4",
            move_source="random_legal_fallback",
            decoded_text=sample,
        )
        self.assertEqual(status_422, 422)
        self.assertEqual(payload_422["error"], "queen_fallback_or_illegal")


if __name__ == "__main__":
    unittest.main()
