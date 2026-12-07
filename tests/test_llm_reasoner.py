"""Focused tests for ai_natural_neon Reasoning LLM and Human-vs-LLM match runner."""

from __future__ import annotations

import gzip
import http.server
import json
import sys
import threading
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import chess
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
ENGINE_DIR = ROOT_DIR / "engines" / "ai-natural-neon"
TOOLS_DIR = ROOT_DIR / "tools"
for p in (ENGINE_DIR, TOOLS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import llm_reasoner as lr  # noqa: E402
import run_human_vs_llm_match as runner  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Board rendering & objective python-chess facts (zero external engine)
# ---------------------------------------------------------------------------


def test_render_ascii_board_and_facts_detect_hanging_and_checks():
    # White queen on d4 attacked by Black knight on c6 (1 attacker, 0 defenders -> EN_PRISE)
    # Black bishop on f5 undefended, attacked by White rook on f1 -> UNDEFENDED
    # White also has checking moves (e.g. Qd4-d7+ or Qe4+ / Qe5+ depending on squares).
    fen = "4k3/8/2n5/5b2/3Q4/8/8/4KR2 w - - 0 1"
    board = chess.Board(fen)

    ascii_str = lr.render_ascii_board(board)
    assert "8 | . . . . k . . ." in ascii_str
    assert "4 | . . . Q . . . ." in ascii_str
    assert "1 | . . . . K R . ." in ascii_str
    assert "a b c d e f g h" in ascii_str
    assert "Side to move: White" in ascii_str
    assert "Castling: -" in ascii_str
    assert "En passant: none" in ascii_str

    facts = lr.build_board_facts(board)
    assert "Own pieces under attack:" in facts
    assert "Q on d4: 1 attackers (lowest: n), 0 defenders [EN_PRISE]" in facts
    assert "Opponent pieces undefended or attacked more than defended:" in facts
    assert "b on f5: 1 our attackers, 0 opp defenders [UNDEFENDED ATTACKED_GT_DEFENDED]" in facts
    assert "Legal checking moves:" in facts
    assert "Qe4+ (d4e4)" in facts or "Qd7+ (d4d7)" in facts
    assert "Legal captures (post-move destination counts):" in facts
    assert "Rxf5 (f1f5): captures b" in facts
    assert "Legal moves (SAN (uci)):" in facts
    assert "Qxd6" not in facts  # d6 is empty


def test_parse_llm_move_accepts_uci_and_san_and_rejects_illegal():
    board = chess.Board()
    mv_uci = lr.parse_llm_move("PLAN: take center\nBEST_MOVE: e2e4", board)
    assert mv_uci == chess.Move.from_uci("e2e4")

    mv_san = lr.parse_llm_move("BEST_MOVE: **Nf3**", board)
    assert mv_san == chess.Move.from_uci("g1f3")

    assert lr.parse_llm_move("BEST_MOVE: e2e5", board) is None
    assert lr.parse_llm_move("I like e2e4 maybe", board) is None


# ---------------------------------------------------------------------------
# 2. Live COACHING_PLAYBOOK.md hot-reload between moves
# ---------------------------------------------------------------------------


def test_playbook_hot_reloads_between_moves(tmp_path: Path):
    playbook = tmp_path / "COACHING_PLAYBOOK.md"
    dataset = tmp_path / "games.jsonl"
    playbook.write_text(
        "# Playbook\n- Step 1: Threat scan\n## Live Coaching Lessons (from Marvin)\n",
        encoding="utf-8",
    )

    seen_prompts: list[str] = []

    def fake_llm(prompt: str) -> str:
        seen_prompts.append(prompt)
        if len(seen_prompts) == 1:
            return "OPPONENT THREAT: none\nTACTICAL CHECK: safe\nPLAN: center\nBEST_MOVE: e2e4"
        return "OPPONENT THREAT: e5\nTACTICAL CHECK: safe\nPLAN: develop knight\nBEST_MOVE: g1f3"

    player = lr.ReasoningLLMPlayer(
        backend="opencode",
        playbook_path=playbook,
        dataset_path=dataset,
        llm_callable=fake_llm,
    )

    b = chess.Board()
    d1 = player.choose_move(b, game_id="g1", ply=1, history_san=[])
    assert d1.uci == "e2e4"
    b.push(d1.move)
    b.push_san("e5")

    # Edit playbook live before Move 2
    lesson = "- Lesson 1: Protect f2 and develop knights before queen sorties."
    playbook.write_text(
        playbook.read_text(encoding="utf-8") + lesson + "\n",
        encoding="utf-8",
    )

    d2 = player.choose_move(b, game_id="g1", ply=3, history_san=["e4", "e5"], last_move_san="e5")
    assert d2.uci == "g1f3"
    assert d2.playbook_hash != d1.playbook_hash
    assert lesson in seen_prompts[1]
    assert lesson not in seen_prompts[0]


# ---------------------------------------------------------------------------
# 3. Retry + strict ReasoningLLMError no-fallback boundary + 4. games.jsonl
# ---------------------------------------------------------------------------


def test_illegal_move_retries_and_succeeds_then_captures_jsonl(tmp_path: Path):
    playbook = tmp_path / "COACHING_PLAYBOOK.md"
    playbook.write_text("# Playbook\n- Check tactics\n", encoding="utf-8")
    dataset = tmp_path / "games.jsonl"

    calls: list[str] = []

    def flaky_llm(prompt: str) -> str:
        calls.append(prompt)
        if len(calls) == 1:
            return "PLAN: push pawn\nBEST_MOVE: e2e5"  # illegal from startpos
        return "OPPONENT THREAT: none\nTACTICAL CHECK: safe\nPLAN: control d5\nBEST_MOVE: d2d4"

    player = lr.ReasoningLLMPlayer(
        backend="codex",
        model="gpt-6.2-sol",
        playbook_path=playbook,
        dataset_path=dataset,
        max_retries=2,
        llm_callable=flaky_llm,
    )

    decision = player.choose_move(chess.Board(), game_id="retry-g1", ply=1)
    assert decision.uci == "d2d4"
    assert decision.san == "d4"
    assert decision.attempts == 2
    assert "'e2e5'" in calls[1]
    assert "Legal moves (SAN (uci)):" in calls[1]

    rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    rec = rows[0]
    for key in (
        "ts",
        "game_id",
        "ply",
        "side",
        "fen",
        "ascii",
        "facts",
        "playbook_hash",
        "backend",
        "model",
        "reasoning",
        "move_uci",
        "move_san",
        "attempts",
        "elapsed_ms",
    ):
        assert key in rec
    assert rec["game_id"] == "retry-g1"
    assert rec["move_uci"] == "d2d4"
    assert rec["move_san"] == "d4"
    assert rec["attempts"] == 2
    assert rec["backend"] == "codex"


def test_persistent_illegal_moves_raise_reasoning_llm_error_no_fallback(tmp_path: Path):
    playbook = tmp_path / "COACHING_PLAYBOOK.md"
    playbook.write_text("# Playbook\n", encoding="utf-8")
    dataset = tmp_path / "games.jsonl"

    calls = 0

    def always_bad(prompt: str) -> str:
        nonlocal calls
        calls += 1
        return "PLAN: impossible\nBEST_MOVE: a1h8"

    player = lr.ReasoningLLMPlayer(
        backend="opencode",
        playbook_path=playbook,
        dataset_path=dataset,
        max_retries=2,
        llm_callable=always_bad,
    )

    with pytest.raises(lr.ReasoningLLMError):
        player.choose_move(chess.Board(), game_id="bad-g1", ply=1)
    assert calls == 3
    assert not dataset.exists()


# ---------------------------------------------------------------------------
# 5. End-to-end mock-relay Human-vs-LLM match runner test
# ---------------------------------------------------------------------------


class _FakeRelayState:
    def __init__(self, expected_token: str) -> None:
        self.expected_token = expected_token
        self.lock = threading.Lock()
        self.seats: list[dict] = []
        self.states: list[dict] = []
        self.thinkings: list[dict] = []
        self.archives: list[dict] = []
        self.queued_human_replies: dict[tuple[str, int], dict] = {}


class _FakeRelayServer:
    def __init__(self, expected_token: str = "ingest-secret-token-123456") -> None:
        self.data = _FakeRelayState(expected_token)
        outer = self.data

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _auth(self) -> bool:
                tok = self.headers.get("X-Ingest-Token", "")
                if tok != outer.expected_token:
                    self.send_response(403)
                    self.end_headers()
                    return False
                return True

            def _send_json(self, obj: dict, code: int = 200) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):  # noqa: N802
                if not self._auth():
                    return
                parsed = urlparse(self.path)
                if parsed.path == "/ingest/human-move":
                    qs = parse_qs(parsed.query)
                    gid = (qs.get("game") or [""])[0]
                    ply = int((qs.get("ply") or ["0"])[0])
                    with outer.lock:
                        reply = outer.queued_human_replies.pop((gid, ply), None)
                    self._send_json(reply or {"ready": False})
                    return
                self._send_json({"error": "not found"}, 404)

            def do_POST(self):  # noqa: N802
                if not self._auth():
                    return
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length)
                if (self.headers.get("Content-Encoding") or "").lower() == "gzip":
                    body = gzip.decompress(body)
                payload = json.loads(body.decode("utf-8"))
                parsed = urlparse(self.path)
                with outer.lock:
                    if parsed.path == "/ingest/human-seat":
                        outer.seats.append(payload)
                        self._send_json({"ok": True})
                        return
                    if parsed.path == "/ingest/state":
                        outer.states.append(payload)
                        self._send_json({"ok": True})
                        return
                    if parsed.path == "/ingest/thinking":
                        outer.thinkings.append(payload)
                        self._send_json({"ok": True})
                        return
                    if parsed.path == "/ingest/archive":
                        outer.archives.append(payload)
                        self._send_json({"ok": True})
                        return
                self._send_json({"error": "not found"}, 404)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def test_human_vs_llm_match_runner_e2e_mock_relay(tmp_path: Path):
    srv = _FakeRelayServer()
    try:
        # Game 1: Marvin (White) plays e2e4 at ply 0, LLM plays e7e5 at ply 2, Marvin resigns at ply 2 (count=2).
        # Game 2: LLM (White) plays d2d4 at ply 1, Marvin (Black) resigns at ply 1 (count=1).
        srv.data.queued_human_replies[("r1b1", 0)] = {"ready": True, "uci": "e2e4"}
        srv.data.queued_human_replies[("r1b1", 2)] = {"ready": True, "action": "resign"}
        srv.data.queued_human_replies[("r2b1", 1)] = {"ready": True, "action": "resign"}

        playbook = tmp_path / "COACHING_PLAYBOOK.md"
        playbook.write_text("# Playbook\n- Play central pawns\n", encoding="utf-8")
        out_dir = tmp_path / "out"
        dataset = out_dir / "games.jsonl"
        play_url_file = out_dir / "play-url.txt"
        seat_token = "private-seat-token-abc123"

        llm_calls = 0

        def mock_llm(prompt: str) -> str:
            nonlocal llm_calls
            llm_calls += 1
            if llm_calls == 1:
                return "OPPONENT THREAT: e4 claims center\nTACTICAL CHECK: safe\nPLAN: reply e5\nBEST_MOVE: e7e5"
            return "OPPONENT THREAT: none\nTACTICAL CHECK: safe\nPLAN: queen pawn opening\nBEST_MOVE: d2d4"

        player = lr.ReasoningLLMPlayer(
            backend="opencode",
            model="opencode/hy4-flash-free",
            playbook_path=playbook,
            dataset_path=dataset,
            llm_callable=mock_llm,
        )
        relay = runner.RelayClient(f"http://127.0.0.1:{srv.port}", srv.data.expected_token)

        results = runner.run_human_vs_llm_match(
            relay=relay,
            player=player,
            seat_token=seat_token,
            games=2,
            human_color="alternate",
            time_control="900+10",
            out_dir=out_dir,
            play_url_file=play_url_file,
            poll_interval=0.01,
            slug="aichess-human-test",
            sleep_fn=lambda _: None,
        )

        # 1. Play URL file written privately; seat_token NEVER appears in any state.json
        assert play_url_file.read_text(encoding="utf-8").strip() == (
            f"https://marvijo.com/ai-chess?play={seat_token}"
        )
        all_states_json = json.dumps(srv.data.states)
        assert seat_token not in all_states_json

        # 2. /ingest/human-seat was registered with token, legal_moves, side, ply
        assert len(srv.data.seats) == 3
        assert srv.data.seats[0]["game_id"] == "r1b1"
        assert srv.data.seats[0]["ply"] == 0
        assert srv.data.seats[0]["side"] == "white"
        assert srv.data.seats[0]["token"] == seat_token
        assert "e2e4" in srv.data.seats[0]["legal_moves"]

        # 3. state.json had human_turn=True with legal_moves during human turn, then False
        human_turn_states = [
            st for st in srv.data.states if (st["games"].get("r1b1") or {}).get("human_turn") is True
        ]
        assert human_turn_states
        assert "e2e4" in human_turn_states[0]["games"]["r1b1"]["legal_moves"]

        final_state = srv.data.states[-1]
        assert final_state["finished"] is True
        assert final_state["winner"] == runner.LLM_NAME
        assert final_state["games"]["r1b1"]["result"] == "0-1"
        assert final_state["games"]["r1b1"]["termination"] == "resignation"
        assert final_state["games"]["r2b1"]["result"] == "1-0"
        assert final_state["games"]["r2b1"]["termination"] == "resignation"

        # 4. /ingest/thinking received LLM reasoning traces
        assert len(srv.data.thinkings) == 2
        assert srv.data.thinkings[0] == {
            "game": "r1b1",
            "ply": 2,
            "text": "OPPONENT THREAT: e4 claims center\nTACTICAL CHECK: safe\nPLAN: reply e5\nBEST_MOVE: e7e5",
            "done": True,
        }
        assert srv.data.thinkings[1]["game"] == "r2b1"
        assert srv.data.thinkings[1]["ply"] == 1

        # 5. /ingest/archive + PGN + results.json + games.jsonl all produced cleanly
        assert len(srv.data.archives) == 1
        assert srv.data.archives[0]["summary"]["id"] == "aichess-human-test"
        assert (out_dir / "match.pgn").is_file()
        assert (out_dir / "results.json").is_file()
        assert results["winner"] == runner.LLM_NAME
        assert len(dataset.read_text(encoding="utf-8").splitlines()) == 2
    finally:
        srv.close()
