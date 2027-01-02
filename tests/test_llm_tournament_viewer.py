import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import llm_tournament_viewer as viewer  # noqa: E402


class WinPercentTest(unittest.TestCase):
    def test_even_position_is_fifty(self):
        self.assertAlmostEqual(viewer.win_percent(0), 50.0)

    def test_matches_lichess_formula(self):
        for cp in (-700, -250, -40, 35, 120, 480):
            expected = 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)
            self.assertAlmostEqual(viewer.win_percent(cp), expected)

    def test_symmetric(self):
        self.assertAlmostEqual(viewer.win_percent(300) + viewer.win_percent(-300), 100.0)

    def test_clamped_at_1000(self):
        self.assertAlmostEqual(viewer.win_percent(5000), viewer.win_percent(1000))
        self.assertAlmostEqual(viewer.win_percent(-viewer.MATE_CP), viewer.win_percent(-1000))
        self.assertLess(viewer.win_percent(1000), 100.0)

    def test_mate_scores(self):
        self.assertEqual(viewer.score_cp(None, 3), viewer.MATE_CP)
        self.assertEqual(viewer.score_cp(None, -2), -viewer.MATE_CP)
        self.assertEqual(viewer.score_cp(None, 0), -viewer.MATE_CP)   # side to move is mated
        self.assertEqual(viewer.score_cp(57, None), 57)


def cp_for_win(target: float) -> float:
    """Inverse of win_percent, to build exact drops in the tests."""
    x = (target - 50) / 50
    return -math.log(2 / (x + 1) - 1) / 0.00368208


class ClassifyMoveTest(unittest.TestCase):
    def drop(self, before_win: float, drop: float, played="e2e4", best="d2d4") -> str:
        before = cp_for_win(before_win)
        after = cp_for_win(before_win - drop)
        return viewer.classify_move(before, None, best, played, after)

    def test_thresholds(self):
        self.assertEqual(self.drop(60, 35), "??")
        self.assertEqual(self.drop(60, 30.01), "??")
        self.assertEqual(self.drop(60, 29.9), "?")
        self.assertEqual(self.drop(60, 20.01), "?")
        self.assertEqual(self.drop(60, 19.9), "?!")
        self.assertEqual(self.drop(60, 10.01), "?!")
        self.assertEqual(self.drop(60, 9.9), "")
        self.assertEqual(self.drop(60, -5), "")   # improving on the engine's line is not an error

    def test_engine_best_move_is_never_an_error(self):
        self.assertEqual(self.drop(60, 35, played="d2d4", best="d2d4"), "")

    def test_good_move_needs_best_move_and_a_gap(self):
        before = cp_for_win(55)
        bad_second = cp_for_win(44)   # 11 win% worse
        close_second = cp_for_win(50)  # 5 win% worse
        self.assertEqual(viewer.classify_move(before, bad_second, "g1f3", "g1f3", before), "!")
        self.assertEqual(viewer.classify_move(before, close_second, "g1f3", "g1f3", before), "")
        self.assertEqual(viewer.classify_move(before, bad_second, "g1f3", "b1c3", before), "")   # not the best move
        self.assertEqual(viewer.classify_move(before, None, "g1f3", "g1f3", before), "")          # only one legal move

    def test_good_move_not_in_decided_positions(self):
        winning = cp_for_win(95)
        losing = cp_for_win(5)
        self.assertEqual(viewer.classify_move(winning, cp_for_win(60), "a1a8", "a1a8", winning), "")
        self.assertEqual(viewer.classify_move(losing, -viewer.MATE_CP, "a1a8", "a1a8", losing), "")
        edge = cp_for_win(89.5)
        self.assertEqual(viewer.classify_move(edge, cp_for_win(70), "a1a8", "a1a8", edge), "!")

    def test_mate_in_after_position(self):
        # Mover had +2.00 and walked into a forced mate: a blunder.
        self.assertEqual(viewer.classify_move(200, 150, "d2d4", "e2e4", -viewer.MATE_CP), "??")

    def test_only_standard_symbols(self):
        seen = set()
        for before in range(-1200, 1201, 150):
            for after in range(-1200, 1201, 150):
                seen.add(viewer.classify_move(before, before - 300, "a", "b", after))
                seen.add(viewer.classify_move(before, before - 300, "a", "a", after))
        self.assertTrue(seen <= {"", "??", "?", "?!", "!"})


class AnnotatePliesTest(unittest.TestCase):
    def test_marks_by_ply_from_side_to_move_scores(self):
        # Position i is after i plies; cp is from the side to move's point of view.
        records = [
            {"cp": 20, "second": 10, "best": "e2e4", "over": False},     # white to move
            {"cp": -30, "second": -40, "best": "e7e5", "over": False},   # black to move (white +0.30)
            {"cp": 600, "second": 580, "best": "d2d4", "over": False},   # white to move: black blundered
            None,                                                        # not analysed yet
        ]
        marks = viewer.annotate_plies(["e2e4", "g8h6", "d2d4"], records)
        self.assertNotIn("1", marks)
        self.assertEqual(marks.get("2"), "??")
        self.assertNotIn("3", marks)

    def test_checkmate_is_not_a_blunder(self):
        records = [
            {"cp": viewer.MATE_CP, "second": 0, "best": "d8h4", "over": False},
            {"cp": -viewer.MATE_CP, "second": None, "best": None, "over": True},
        ]
        self.assertEqual(viewer.annotate_plies(["d8h4"], records), {})


class SidecarTest(unittest.TestCase):
    def test_names(self):
        path = Path("out/live/llm-swiss-1-tournament.json")
        self.assertEqual(viewer.state_slug(path), "llm-swiss-1")
        self.assertEqual(viewer.annotations_path(path).name, "llm-swiss-1-annotations.json")

    def test_save_and_reload_skips_known_positions(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "t-tournament.json"
            state = {"games": {"r1b1": {"status": "finished", "moves": [{"uci": "e2e4"}, {"uci": "e7e5"}]}}}
            first = viewer.Annotator(Path("missing-engine.exe"))
            first.watch(state_path, state)
            fens = first.games[state_path]["r1b1"]["fens"]
            self.assertEqual(len(fens), 3)
            for fen in fens:
                first.positions[state_path][fen] = {"cp": 20, "second": 0, "best": "x", "over": False}
            first.save(state_path)
            self.assertTrue((Path(tmp) / "t-annotations.json").exists())
            second = viewer.Annotator(Path("missing-engine.exe"))
            second.watch(state_path, state)
            self.assertIsNone(second._next())      # everything came from the sidecar
            self.assertEqual(second.progress(state_path)["done"], 3)
            self.assertIn("r1b1", second.annotations(state_path))

    def test_new_moves_extend_positions(self):
        annotator = viewer.Annotator(Path("missing-engine.exe"))
        path = Path("x-tournament.json")
        annotator.watch(path, {"games": {"g": {"status": "live", "moves": [{"uci": "e2e4"}]}}})
        annotator.watch(path, {"games": {"g": {"status": "live", "moves": [{"uci": "e2e4"}, {"uci": "c7c5"}]}}})
        self.assertEqual(annotator.games[path]["g"]["uci"], ["e2e4", "c7c5"])
        self.assertEqual(len(annotator.games[path]["g"]["fens"]), 3)
        self.assertTrue(annotator.games[path]["g"]["live"])


class CommentaryOffTest(unittest.TestCase):
    """The commentary endpoints with --commentary off (or the module missing)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        state = Path(cls.tmp.name) / "t-tournament.json"
        state.write_text(json.dumps({"id": "t", "games": {"r1b1": {"status": "live", "moves": []}}}), encoding="utf-8")

        class H(viewer.Handler):
            pass

        H.state_path = state
        H.live_dir = Path(cls.tmp.name)
        H.analyzer = None
        H.annotator = None
        H.commentator = None
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def get(self, path, method="GET"):
        req = urllib.request.Request(self.base + path, method=method, data=b"" if method == "POST" else None)
        with urllib.request.urlopen(req, timeout=5) as res:
            return res.status, json.loads(res.read())

    def test_clips_disabled(self):
        self.assertEqual(self.get("/api/commentary?game=r1b1&after=0"), (200, {"enabled": False, "clips": []}))

    def test_focus_disabled(self):
        self.assertEqual(self.get("/api/commentary/focus?game=r1b1")[1], {"enabled": False})
        self.assertEqual(self.get("/api/commentary/focus?game=r1b1", method="POST")[1], {"enabled": False})

    def test_audio_404(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(self.base + "/api/commentary/audio/clip-1.mp3", timeout=5)
        self.assertEqual(ctx.exception.code, 404)

    def test_tournament_reports_commentary_off(self):
        status, state = self.get("/api/tournament")
        self.assertEqual(status, 200)
        self.assertFalse(state["commentary"])
        self.assertEqual(state["annotations"], {})

    def test_tournament_reports_how_old_the_state_is(self):
        # A paused tournament (state not written for minutes) must not trigger the round preview card.
        status, state = self.get("/api/tournament")
        self.assertGreater(state["state_age_s"], 1e6, "no updated_epoch_ms = very old")
        self.assertIsInstance(state["server_now_ms"], int)

    def test_title_gets_the_byline_once(self):
        self.assertEqual(viewer.with_byline("Chess Tournament but with AI Players #1", "By Marvijo"),
                         "Chess Tournament but with AI Players #1 - By Marvijo")
        self.assertEqual(viewer.with_byline("X #2 - By Marvijo", "By Marvijo"), "X #2 - By Marvijo")
        self.assertEqual(viewer.with_byline("X #3", ""), "X #3")
        self.assertEqual(viewer.with_byline("", "By Marvijo"), "")
        state = Path(self.tmp.name) / "t-tournament.json"
        saved = json.loads(state.read_text(encoding="utf-8"))
        state.write_text(json.dumps({**saved, "title": "Chess Tournament but with AI Players #7"}), encoding="utf-8")
        try:
            self.assertEqual(self.get("/api/tournament")[1]["title"], "Chess Tournament but with AI Players #7 - By Marvijo")
        finally:
            state.write_text(json.dumps(saved), encoding="utf-8")

    def test_champion_banner_counts_down_30_s_on_every_page(self):
        page = viewer.PAGE
        self.assertIn("const CHAMP_AUTOCLOSE_MS = 30000;", page)
        self.assertIn("Back to the games in", page)
        self.assertIn("champTimer = setInterval(champTick, 250);", page)
        self.assertNotIn("if (STREAM || (data && data.viewer_follow)) champTimer", page, "must not be stream-only")

    def test_page_has_round_cards_and_a_standings_strip(self):
        page = viewer.PAGE
        for needle in ('id="ticker"', "function showRoundCard", "function renderTicker", "Match of the round",
                       "data.state_age_s", "clip.got", "function clipTag", "function startTour", "TIME LAPSE x",
                       "acl-director", "function showKoCard", "/api/commentary/tour"):
            self.assertIn(needle, page)

    def test_start_commentator_without_module(self):
        saved = sys.modules.get("llm_commentary")
        sys.modules["llm_commentary"] = None   # makes the import fail
        try:
            logs = []
            self.assertIsNone(viewer.start_commentator(Path(self.tmp.name) / "t-tournament.json", log=logs.append))
            self.assertTrue(any("commentary off" in line for line in logs))
            self.assertIsNone(viewer.start_commentator(None, log=logs.append))
        finally:
            if saved is None:
                sys.modules.pop("llm_commentary", None)
            else:
                sys.modules["llm_commentary"] = saved

    def test_audio_names(self):
        self.assertTrue(viewer.safe_audio_name("r1b1-0003.mp3"))
        for bad in ("../x.mp3", "a/b.mp3", "a\\b.mp3", "", "..", ".hidden.mp3", "C:x.mp3"):
            self.assertFalse(viewer.safe_audio_name(bad), bad)


class CommentaryOnTest(unittest.TestCase):
    """The endpoints talk to the Commentator contract (clips, audio_path, focus)."""

    def test_clips_audio_and_focus(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "c1.mp3"
            audio.write_bytes(b"ID3fake")

            class Fake:
                focused = None
                calls = []

                def clips(self, game, after):
                    return [{"seq": 1, "ply": 4, "text": "hi", "audio": "c1.mp3"}] if after < 1 else []

                def clips_all(self, after):
                    every = [{"seq": 1, "game": "r1b1", "ply": 4, "text": "a", "audio": "c1.mp3", "seconds": 3.0, "final": False},
                             {"seq": 2, "game": "r1b2", "ply": 7, "text": "b", "audio": None, "seconds": 0, "final": True}]
                    return [c for c in every if c["seq"] > after]

                def audio_path(self, name):
                    return audio if name == "c1.mp3" else None

                def focus(self, game_id, pinned=False):
                    Fake.focused = game_id
                    Fake.calls.append((game_id, pinned))

                tours = []

                def tour(self, on):
                    Fake.tours.append(on)

            class H(viewer.Handler):
                pass

            H.state_path, H.analyzer, H.annotator, H.commentator = None, None, None, Fake()
            server = ThreadingHTTPServer(("127.0.0.1", 0), H)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                with urllib.request.urlopen(base + "/api/commentary?game=r1b1&after=0", timeout=5) as res:
                    self.assertEqual(json.loads(res.read())["clips"][0]["seq"], 1)
                with urllib.request.urlopen(base + "/api/commentary?game=r1b1&after=1", timeout=5) as res:
                    self.assertEqual(json.loads(res.read()), {"enabled": True, "clips": [], "quiet_s": 0, "held": False})
                with urllib.request.urlopen(base + "/api/commentary/audio/c1.mp3", timeout=5) as res:
                    self.assertEqual(res.headers["Content-Type"], "audio/mpeg")
                    self.assertEqual(res.read(), b"ID3fake")
                with self.assertRaises(urllib.error.HTTPError):
                    urllib.request.urlopen(base + "/api/commentary/audio/..%2Fc1.mp3", timeout=5)
                # No game: every board's clips in seq order (auto mode).
                with urllib.request.urlopen(base + "/api/commentary?after=0", timeout=5) as res:
                    clips = json.loads(res.read())["clips"]
                self.assertEqual([(c["seq"], c["game"]) for c in clips], [(1, "r1b1"), (2, "r1b2")])
                with urllib.request.urlopen(base + "/api/commentary?after=1", timeout=5) as res:
                    self.assertEqual([c["seq"] for c in json.loads(res.read())["clips"]], [2])
                # Focus mode pins the board; leaving it (no game) hands the choice back.
                req = urllib.request.Request(base + "/api/commentary/focus?game=r2b1", method="POST", data=b"")
                with urllib.request.urlopen(req, timeout=5) as res:
                    self.assertTrue(json.loads(res.read())["enabled"])
                self.assertEqual(Fake.focused, "r2b1")
                req = urllib.request.Request(base + "/api/commentary/focus", method="POST", data=b"")
                with urllib.request.urlopen(req, timeout=5) as res:
                    self.assertTrue(json.loads(res.read())["enabled"])
                self.assertEqual(Fake.calls, [("r2b1", True), (None, False)])
                req = urllib.request.Request(base + "/api/commentary/focus?game=..%2Fx", method="POST", data=b"")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, 400)
                self.assertEqual(len(Fake.calls), 2)
                # The viewer starts and ends a time-lapse tour: the host is held, then sums up.
                for on, want in (("1", True), ("0", False)):
                    req = urllib.request.Request(base + f"/api/commentary/tour?on={on}", method="POST", data=b"")
                    with urllib.request.urlopen(req, timeout=5) as res:
                        self.assertEqual(json.loads(res.read()), {"enabled": True, "tour": want})
                self.assertEqual(Fake.tours, [True, False])
            finally:
                server.shutdown()
                server.server_close()


class ThinkingEndpointTest(unittest.TestCase):
    """GET /api/thinking reads <slug>-<game>-ply<N>.thinking.txt next to the state file."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        # The slug is the state's "id", not the file name.
        state = cls.dir / "named-differently-tournament.json"
        state.write_text(json.dumps({"id": "swiss-1", "games": {"r1b1": {"status": "live", "moves": []}}}), encoding="utf-8")
        (cls.dir / "other-tournament.json").write_text(json.dumps({"id": "other", "games": {}}), encoding="utf-8")
        (cls.dir / "other-r1b1-ply1.thinking.txt").write_text("from the other tournament", encoding="utf-8")
        (cls.dir / "swiss-1-r1b1-ply3.thinking.txt").write_text("I consider e4.\n[thinking stopped at the move cap - answering from its own thoughts]\n", encoding="utf-8")
        (cls.dir / "swiss-1-r1b1-ply4.thinking.txt").write_bytes(("x" * 70_000 + "END").encode("utf-8"))
        (cls.dir / "swiss-1-r1b1-ply5.thinking.txt").write_bytes("abé€".encode("utf-8")[:-1])   # live writer mid-character
        (cls.dir / "secret.txt").write_text("nope", encoding="utf-8")

        class H(viewer.Handler):
            pass

        H.state_path = state
        H.live_dir = cls.dir
        H.analyzer = H.annotator = H.commentator = None
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def get(self, query):
        with urllib.request.urlopen(self.base + "/api/thinking?" + query, timeout=5) as res:
            return json.loads(res.read())

    def status(self, query):
        try:
            with urllib.request.urlopen(self.base + "/api/thinking?" + query, timeout=5) as res:
                return res.status
        except urllib.error.HTTPError as exc:
            return exc.code

    def test_reads_whole_small_file(self):
        j = self.get("game=r1b1&ply=3")
        self.assertTrue(j["exists"])
        self.assertFalse(j["truncated"])
        self.assertEqual(j["from"], 0)
        self.assertIn("[thinking stopped at the move cap", j["text"])
        self.assertEqual(j["size"], (self.dir / "swiss-1-r1b1-ply3.thinking.txt").stat().st_size)

    def test_since_returns_only_new_text(self):
        full = self.get("game=r1b1&ply=3")
        j = self.get(f"game=r1b1&ply=3&since={len('I consider ')}")
        self.assertEqual(j["from"], len("I consider "))
        self.assertTrue(j["text"].startswith("e4."))
        self.assertEqual(j["size"], full["size"])
        self.assertEqual(self.get(f"game=r1b1&ply=3&since={full['size']}")["text"], "")

    def test_since_past_the_end_starts_over(self):
        j = self.get("game=r1b1&ply=3&since=999999")
        self.assertEqual(j["from"], 0)
        self.assertTrue(j["text"].startswith("I consider"))

    def test_large_file_returns_the_tail(self):
        j = self.get("game=r1b1&ply=4")
        self.assertTrue(j["truncated"])
        self.assertEqual(j["size"], 70_003)
        self.assertEqual(j["from"], 70_003 - viewer.THINK_CHUNK)
        self.assertEqual(len(j["text"]), viewer.THINK_CHUNK)
        self.assertTrue(j["text"].endswith("END"))
        # Close behind: everything new, not truncated.
        k = self.get("game=r1b1&ply=4&since=69000")
        self.assertFalse(k["truncated"])
        self.assertEqual((k["from"], k["text"]), (69000, "x" * 1000 + "END"))
        # Far behind: only the last 60,000 bytes.
        self.assertTrue(self.get("game=r1b1&ply=4&since=5")["truncated"])

    def test_unfinished_character_waits_for_the_next_read(self):
        j = self.get("game=r1b1&ply=5")
        self.assertEqual(j["text"], "abé")
        self.assertEqual(j["size"], 4)   # the cut euro sign is read next time from byte 4
        self.assertNotIn("�", j["text"])

    def test_missing_file(self):
        self.assertEqual(self.get("game=r1b1&ply=1"), {"exists": False, "size": 0, "text": "", "from": 0, "truncated": False})
        self.assertFalse(self.get("game=r9b9&ply=7")["exists"])

    def test_other_tournament_by_id(self):
        self.assertEqual(self.get("game=r1b1&ply=1&id=other")["text"], "from the other tournament")

    def test_rejects_bad_input(self):
        for query in (
            "game=..%2Fsecret&ply=1", "game=r1b1%2F..&ply=1", "game=r1b1.txt&ply=1", "game=&ply=1", "ply=1",
            "game=r1b1&ply=0", "game=r1b1&ply=1001", "game=r1b1&ply=-1", "game=r1b1&ply=abc", "game=r1b1",
            "game=r1b1&ply=1&since=-5", "game=r1b1&ply=1&since=x", "game=r1b1&ply=1&id=..%2F..%2Fx",
            "game=r1b1%00&ply=1", "game=r%C3%A9&ply=1", "game=" + "a" * 81 + "&ply=1",
        ):
            self.assertEqual(self.status(query), 400, query)

    def test_unknown_tournament_id(self):
        self.assertEqual(self.status("game=r1b1&ply=1&id=nope"), 404)

    def test_read_thinking_helper_never_starts_mid_character(self):
        path = self.dir / "multi.txt"
        path.write_bytes(("€" * 30).encode("utf-8"))   # 90 bytes, 3 per character
        j = viewer.read_thinking(path, 0, limit=10)
        self.assertTrue(j["truncated"])
        self.assertEqual(j["text"], "€" * 3)
        self.assertEqual(j["from"], 81)
        self.assertEqual(j["size"], 90)


class PageTest(unittest.TestCase):
    def test_commentary_follows_all_boards(self):
        self.assertIn("/api/commentary?after=", viewer.PAGE)
        self.assertNotIn("/api/commentary?game=", viewer.PAGE)
        self.assertIn("On commentary", viewer.PAGE)

    def test_thinking_panel_present(self):
        for needle in ("/api/thinking?", "data-think-toggle", 'class="think-body"', "swissThinking.", "No visible thinking for this move.",
                       "Thinking shows what each model chose to reveal while deciding: raw reasoning for most API models, summaries for GPT and Claude, search lines for Stockfish."):
            self.assertIn(needle, viewer.PAGE, needle)

    def test_no_long_dashes(self):
        text = Path(viewer.__file__).read_text(encoding="utf-8")
        self.assertNotIn("—", text)
        self.assertNotIn("–", text)

    def test_rules_note_present(self):
        self.assertIn("Move marks (?? ? ?! !) come from Stockfish 19 for viewers only.", viewer.PAGE)

    def test_round_robin_and_knockout_pieces_present(self):
        for needle in (
            # header stage chip and rules
            "Round robin - round <b>", "Semifinals", "Champion: <b>", "data-show-champion",
            "Round robin, everyone plays everyone once; top ${koSize} to the knockouts.",
            "Knockout draw: an Armageddon decider with colours swapped; White ${clock(cfg.armageddonWhiteMs || 600000)}, Black ${clock(cfg.armageddonBlackMs || 450000)}, a draw counts as a Black win.",
            # board card label and Armageddon tag
            "pairingOf(game.id)", "<b>ARMAGEDDON</b>", "draw = Black wins",
            # bracket (and its round-robin preview)
            'id="bracketCard"', "Road to the final", "Knockout bracket", "Champion: to be crowned", "data-bk-game", "Won in Armageddon",
            "Winner of Semifinal 1", "Third place",
            # champion moment
            'id="champOverlay"', 'id="confetti"', "is the champion", "Runner-up", "Back to the boards", "data-close-champion", "#champion",
            # opening hook
            "1 crown.", "Click or press Esc to skip", "intro", "Draw? Armageddon decides",
        ):
            self.assertIn(needle, viewer.PAGE, needle)

    def test_tournament_trophies_read_across_the_top(self):
        # Tournament wins (crowns) and runner-up totals per model: the data is built by
        # tournament_wins() and shown on each engine's header tile.
        for needle in ('class="climbs" id="climbs"', "function renderClimbs()", "data.tournament_wins", "et-wins"):
            self.assertIn(needle, viewer.PAGE, needle)
        self.assertIn('state["tournament_wins"] = tournament_wins(',
                      Path(viewer.__file__).read_text(encoding="utf-8"))
        self.assertEqual(viewer.tournament_wins(
            [{"id": "a", "finished": True, "champion": "Alpha", "runner_up": "Beta", "players": ["Alpha", "Beta"]}],
            [{"name": "Alpha"}, {"name": "Beta"}])["players"][0]["wins"], 1)

    def test_auto_focus_present(self):
        for needle in ("data-toggle-autofocus", "Auto-focus: <b>", 'store("swissAutoFocus"', "following the commentary",
                       "function chooseFocus(s)", "history.replaceState", "focusPinned", 'params.get("dwell")', 'params.get("minDwell")',
                       'data-part="strip"', "function liveStripGrid(curId)", "the only game still playing"):
            self.assertIn(needle, viewer.PAGE, needle)
        # auto switches never pin the commentator: only a focus the viewer chose is sent as a pin
        self.assertIn("const want = focusId && focusPinned && data.games && data.games[focusId] ? focusId : null;", viewer.PAGE)
        self.assertIn("if (focusId && focusPinned && clip.game !== focusId) return false;", viewer.PAGE)

    def test_road_to_the_final_reads_across_the_top(self):
        # one bracket model drives the top band and the stream's side panel
        for needle in ("function bracketSlots()", "function miniBracketHtml(curId)", 'id="topBracket"', 'id="bracketTop"',
                       'setHTML(topBox, sl ? miniBracketHtml(focusId || selected || null) : "");', "Armageddon live", "To be crowned"):
            self.assertIn(needle, viewer.PAGE, needle)
        # the panel sits above the boards and nowhere else: no duplicate strip in the header, no copy in the card
        self.assertLess(viewer.PAGE.index('id="topBracket"'), viewer.PAGE.index('<main>'))
        self.assertNotIn("hdrRoad", viewer.PAGE)
        self.assertNotIn("hdr-road", viewer.PAGE)
        self.assertNotIn("mini-bk", viewer.PAGE)
        self.assertNotIn("data-part=\"minibk\"", viewer.PAGE)
        # wide screens only, so phones keep a small top; the stream keeps it in its side column
        self.assertIn("body:not(.stream) .topbracket:not([hidden]) { display: block; }", viewer.PAGE)
        self.assertIn("@media (max-width: 1279px) { .topbracket { display: none !important; } }", viewer.PAGE)
        # a wrapped header or a tall top band shrinks the focused board, so the card still fits the screen
        self.assertIn("calc(100vh - 250px - var(--hdr-extra, 0px))", viewer.PAGE)
        self.assertIn('const top = document.getElementById("topBracket");      // the road to the final across the top', viewer.PAGE)
        # compact matches reuse the bracket click (a manual pick: pins the commentator, Auto-focus off)
        mini = viewer.PAGE[viewer.PAGE.index("function miniMatch("):viewer.PAGE.index("function miniBracketHtml(")]
        self.assertIn("data-bk-game", mini)

    def test_split_handle_between_the_board_and_its_panel(self):
        page = viewer.PAGE
        for needle in ('data-part="vsplit"', "function wireSplitter(el)", "function applySplit()", "applySplit();",
                       'const SPLIT_KEY = "aichessFocusBoard";', 'const SPLIT_OVERVIEW_KEY = "aichessOverviewBoard";',
                       "splitLimits(card)", 'card.style.setProperty("--fboard", w + "px");',
                       "ev.stopPropagation();", 'removeProperty("--fboard");'):
            self.assertIn(needle, page, needle)
        # the handle sits between the left analysis panel and the board column on the right
        self.assertIn('grid-template-columns: minmax(280px, 1fr) 12px var(--fboard) clamp(240px, 18vw, 300px); grid-template-areas: "head head head head" "infocol split boardcol lbcol";', page)
        self.assertIn('body:not(.stream) .boards > .card[data-game]:only-child:not(.focused)', page)
        self.assertIn('grid-template-areas: "head head head" "infocol split boardcol";', page)
        # never on a phone, never on the stream (one fixed 1920x1080 geometry there)
        self.assertIn("body.stream .card.focused .vsplit { display: none; }", page)
        self.assertIn(".vsplit { display: none; position: relative; grid-area: split;", page)
        # the thinking panel takes the larger share of the info column
        self.assertIn(".card.focused .infocol > .thinking { flex: 1.6 1 0; min-height: 60px; overflow: hidden; }", page)

    def test_focus_mode_leaderboard_always_visible(self):
        page = viewer.PAGE
        for needle in ("function leaderboardHtml(game)", 'data-part="lbside"', 'data-part="lbunder"',
                       "knockout zone", "Round robin table (final)", 'class="sd"', "lb-r ${side ? \"me\" : \"\"}",
                       'const lb = focused ? leaderboardHtml(game) : "";'):
            self.assertIn(needle, page, needle)
        # wide screens: a third column beside the board, same height as the info column
        self.assertIn('grid-template-areas: "head head head head" "infocol split boardcol lbcol"', page)
        self.assertIn(".card.focused .lb-side:not(:empty) { display: flex; flex-direction: column; grid-area: lbcol; height: max(calc(var(--fboard) + 84px), 480px); }", page)
        # the third column comes out of the width, never the height: a 1080p board keeps its size
        self.assertIn("calc(100vh - 250px - var(--hdr-extra, 0px)), calc(100vw - 720px)", page)
        # narrow screens: under the board (inside the board column, so above the move list)
        board_col = page[page.index('<div class="boardcol">'):page.index('<div class="infocol">')]
        self.assertIn('data-part="lbunder"', board_col)
        # the grid view keeps the full standings panel
        self.assertIn('id="standingsCard"', page)

    def test_stream_starts_with_auto_focus_on(self):
        # the stream's Chrome profile may hold an old "off": stream mode never reads it
        self.assertIn('let autoFocus = STREAM || store("swissAutoFocus") !== "off";', viewer.PAGE)
        # the live stream never runs the recorder's time-lapse tour
        self.assertIn("if (HOSTED || STREAM) { tourPending = false; return; }", viewer.PAGE)
        # stream focus keeps the side column (standings, notes and cache) and drops the in-card copies
        self.assertIn("body.stream.focus-mode .side { display: flex; }", viewer.PAGE)
        self.assertIn("body.stream .card.focused .lb-side, body.stream .card.focused .lb-under { display: none; }", viewer.PAGE)
        self.assertIn("body.stream .card.focused .vsplit { display: none; }", viewer.PAGE)

    def test_page_publishes_a_poll_health_beacon(self):
        # Chrome can lose its network while its timers keep running; the stream watchdog needs a stamp
        # that only moves when a real answer from the viewer arrived, not when the page merely repaints.
        page = viewer.PAGE
        self.assertIn("window.__aichessHealth = {", page)
        self.assertIn("h.pollOkAt = Date.now(); h.pollOk++;", page)
        self.assertIn("h.pollErrAt = Date.now(); h.pollErr++;", page)
        body = page[page.index("async function poll() {"):page.index("// A header that wraps")]
        self.assertIn("healthOk();", body)
        self.assertLess(body.index("await fetch"), body.index("healthOk();"), "the stamp must follow the answer")
        self.assertGreater(body.index("healthErr();"), body.index("catch (e) {"), "a failed fetch must move the error stamp")

    def test_stream_watchdog_reloads_a_frozen_page_then_restarts_chrome(self):
        script = (Path(__file__).resolve().parents[1] / "tools" / "aichess_stream" / "stream.sh").read_text(encoding="utf-8")
        self.assertIn("Math.round((Date.now()-window.__aichessHealth.pollOkAt)/1000) : null", script)
        self.assertIn('PAGE_STALE_SECONDS="${AICHESS_PAGE_STALE_SECONDS:-120}"', script)
        self.assertIn("page has not polled the viewer for", script)
        self.assertIn("page still frozen", script)
        self.assertIn("restarting chrome", script)
        self.assertIn('"page_poll_age_s":%s', script)

    def test_no_external_assets(self):
        self.assertNotIn("http://", viewer.PAGE.replace("http://www.w3.org", ""))
        self.assertNotIn("https://", viewer.PAGE)


def chooser_source() -> str:
    page = viewer.PAGE
    return page[page.index("// FOCUS-CHOOSER-START"):page.index("// FOCUS-CHOOSER-END")]


NODE = shutil.which("node")
MIN, MAX, LINGER, FRESH = 15000, 45000, 8000, 20000
SIMULATION_JS = """
let seed = 7; const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
const ids = ["a", "b", "c", "d"], shown = {}, moved = {}, ev = {};
let current = null, since = 0, liveAt = 0, clip = null, clipEnd = 0;
const dwells = [];
for (let t = 0; t < 3600 * 1000; t += 1000) {
  const n = t < 1200000 ? 2 : t < 2400000 ? 3 : 4;
  const live = ids.slice(0, n).map((id, i) => {
    if (rnd() < 0.05) { moved[id] = t; ev[id] = rnd() < 0.3 ? "check" : ""; }
    return { id, board: i + 1, movedAt: moved[id] || 0, event: ev[id] || "", shownAt: shown[id] || 0 };
  });
  if (t >= clipEnd) { clip = rnd() < 0.5 ? ids[Math.floor(rnd() * n)] : null; clipEnd = t + 8000 + Math.floor(rnd() * 12000); }
  if (current) { shown[current] = t; liveAt = t; }
  const p = chooseFocus({ now: t, current, since, currentLiveAt: liveAt, live, clip, minMs: 15000, maxMs: 45000, lingerMs: 8000, freshMs: 20000 });
  if (p.id !== current) { if (current) dwells.push(t - since); current = p.id; since = t; shown[current] = t; }
}
const seen = {}; for (const id of ids) seen[id] = !!shown[id];
console.log(JSON.stringify({ dwells, seen }));
"""


@unittest.skipUnless(NODE, "node is not installed")
class FocusChooserTest(unittest.TestCase):
    """chooseFocus() from the page, run in node: which board the stream camera shows."""

    def run_js(self, body: str):
        script = chooser_source() + "\n" + body
        out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=60, check=True).stdout
        return json.loads(out)

    def choose(self, **s):
        s.setdefault("now", 1_000_000)
        s.setdefault("current", None)
        s.setdefault("since", 0)
        s.setdefault("currentLiveAt", 0)
        s.setdefault("clip", None)
        s.setdefault("live", [])
        s.update(minMs=MIN, maxMs=MAX, lingerMs=LINGER, freshMs=FRESH)
        return self.run_js(f"console.log(JSON.stringify(chooseFocus({json.dumps(s)})));")

    @staticmethod
    def g(gid, board, moved_at=0, event="", shown_at=0):
        return {"id": gid, "board": board, "movedAt": moved_at, "event": event, "shownAt": shown_at}

    def test_no_game_live_shows_all_boards(self):
        self.assertIsNone(self.choose()["id"])
        # a focused game that just ended keeps its result up for a moment, then the overview
        now = 1_000_000
        self.assertEqual(self.choose(current="r1b1", currentLiveAt=now - 3000)["id"], "r1b1")
        self.assertIsNone(self.choose(current="r1b1", currentLiveAt=now - LINGER - 1)["id"])

    def test_one_live_game_is_focused_and_kept(self):
        now = 1_000_000
        live = [self.g("r1b2", 2)]
        self.assertEqual(self.choose(live=live), {"id": "r1b2", "why": "the only game still playing"})
        # no dwell limit when it is the only one: it stays for as long as it plays
        self.assertEqual(self.choose(live=live, current="r1b2", since=now - 30 * 60000)["id"], "r1b2")
        # the board that just ended shows its result first, then the last live game
        self.assertEqual(self.choose(live=live, current="r1b1", currentLiveAt=now - 2000)["id"], "r1b1")
        self.assertEqual(self.choose(live=live, current="r1b1", currentLiveAt=now - LINGER - 1)["id"], "r1b2")

    def test_minimum_dwell_beats_the_commentary(self):
        now = 1_000_000
        live = [self.g("a", 1), self.g("b", 2)]
        self.assertEqual(self.choose(live=live, current="a", since=now - 10000, clip="b")["id"], "a")
        self.assertEqual(self.choose(live=live, current="a", since=now - MIN, clip="b"), {"id": "b", "why": "following the commentary"})

    def test_maximum_dwell_is_a_hard_cap(self):
        now = 1_000_000
        live = [self.g("a", 1), self.g("b", 2)]
        self.assertEqual(self.choose(live=live, current="a", since=now - 30000)["id"], "a")
        self.assertEqual(self.choose(live=live, current="a", since=now - MAX)["id"], "b")
        # even while the commentary talks about the board on screen
        self.assertEqual(self.choose(live=live, current="a", since=now - MAX, clip="a")["id"], "b")
        # the commentary's board stays inside the limits
        self.assertEqual(self.choose(live=live, current="a", since=now - 30000, clip="a"), {"id": "a", "why": "following the commentary"})

    def test_fresh_event_switches_early(self):
        now = 1_000_000
        quiet_a = self.g("a", 1, moved_at=now - 60000)
        hot_b = self.g("b", 2, moved_at=now - 3000, event="capture")
        self.assertEqual(self.choose(live=[quiet_a, hot_b], current="a", since=now - 20000), {"id": "b", "why": "a fresh capture"})
        # not before the minimum dwell
        self.assertEqual(self.choose(live=[quiet_a, hot_b], current="a", since=now - 5000)["id"], "a")
        # a fresh event on the board on screen keeps it
        hot_a = self.g("a", 1, moved_at=now - 2000, event="check")
        self.assertEqual(self.choose(live=[hot_a, hot_b], current="a", since=now - 20000)["id"], "a")
        # a plain new move elsewhere does not pull the camera before the cap
        moved_b = self.g("b", 2, moved_at=now - 3000)
        self.assertEqual(self.choose(live=[quiet_a, moved_b], current="a", since=now - 20000)["id"], "a")

    def test_rotation_visits_the_longest_unseen_board(self):
        now = 1_000_000
        live = [self.g("a", 1, shown_at=now), self.g("b", 2, shown_at=now - 10000), self.g("c", 3, shown_at=now - 100000)]
        self.assertEqual(self.choose(live=live, current="a", since=now - MAX)["id"], "c")
        # a fresh event wins unless a board has waited a whole rotation (boards x max dwell)
        live[1] = self.g("b", 2, moved_at=now - 1000, event="check", shown_at=now - 10000)
        self.assertEqual(self.choose(live=live, current="a", since=now - MAX)["id"], "b")
        live[2] = self.g("c", 3, shown_at=now - 3 * MAX)
        self.assertEqual(self.choose(live=live, current="a", since=now - MAX)["id"], "c")

    def test_simulated_hour_never_breaks_the_dwell_limits(self):
        # Two to four live boards, random moves, checks and commentary clips, 1 s ticks for an hour.
        out = self.run_js(SIMULATION_JS)
        dwells = out["dwells"]
        self.assertGreater(len(dwells), 60)
        self.assertLessEqual(max(dwells), MAX)
        self.assertGreaterEqual(min(dwells), MIN)
        self.assertTrue(all(out["seen"].values()), out["seen"])


KNOCKOUT_STATE = {
    "id": "ko-1",
    "title": "AI Chess Championship",
    "config": {"rounds": 9, "timeControlMs": 600000, "incrementMs": 0, "maxAttempts": 3, "startElo": 1500, "eloK": 32},
    "format": {"type": "round-robin+knockout", "rr_rounds": 9, "ko_size": 4},
    "stage": "semifinals",
    "current_round": 10,
    "players": [{"name": n} for n in ("A", "B", "C", "D")],
    "standings": [{"name": n, "rank": i + 1, "points": 9 - i} for i, n in enumerate("ABCD")],
    "rounds": [
        {"round": 9, "pairings": [{"board": 1, "white": "A", "black": "B", "game_id": "r9b1"}], "status": "finished"},
        {"round": 10, "stage": "semifinals", "label": "Semifinals", "status": "live", "pairings": [
            {"board": 1, "white": "A", "black": "D", "game_id": "r10b1", "match": "sf1", "label": "Semifinal 1 - Game 1"},
            {"board": 2, "white": "B", "black": "C", "game_id": "r10b2", "match": "sf2", "label": "Semifinal 2 - Game 1"},
            {"board": 3, "white": "D", "black": "A", "game_id": "r10b3", "match": "sf1", "label": "Semifinal 1 - Armageddon decider", "armageddon": True},
        ]},
    ],
    "games": {
        "r9b1": {"id": "r9b1", "status": "finished", "result": "1-0", "white": "A", "black": "B", "moves": []},
        "r10b1": {"id": "r10b1", "status": "finished", "result": "1/2-1/2", "white": "A", "black": "D", "moves": [], "match": "sf1"},
        "r10b2": {"id": "r10b2", "status": "live", "result": "*", "white": "B", "black": "C", "moves": [], "match": "sf2"},
        "r10b3": {"id": "r10b3", "status": "live", "result": "*", "white": "D", "black": "A", "moves": [], "match": "sf1",
                  "armageddon": True, "draw_odds": "black", "clocks": {"white": 600000, "black": 450000, "running": "white"}},
    },
    "knockout": {
        "seeds": [{"seed": i + 1, "name": n, "points": 9 - i} for i, n in enumerate("ABCD")],
        "matches": [
            {"id": "sf1", "stage": "semifinals", "label": "Semifinal 1", "a": "A", "b": "D", "games": ["r10b1", "r10b3"], "winner": None, "decided_by": None},
            {"id": "sf2", "stage": "semifinals", "label": "Semifinal 2", "a": "B", "b": "C", "games": ["r10b2"], "winner": None, "decided_by": None},
        ],
        "champion": None, "runner_up": None, "third": None,
    },
}


class KnockoutStateTest(unittest.TestCase):
    """A round robin + knockout state passes through /api/tournament untouched, next to the page."""

    def serve(self, state):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / f"{state['id']}-tournament.json"
        path.write_text(json.dumps(state), encoding="utf-8")

        class H(viewer.Handler):
            pass

        H.state_path, H.live_dir = path, Path(tmp.name)
        H.analyzer = H.annotator = H.commentator = None
        server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def fetch(self, url):
        with urllib.request.urlopen(url, timeout=5) as res:
            return res.status, res.headers.get("Content-Type", ""), res.read()

    def test_knockout_fields_pass_through(self):
        base = self.serve(KNOCKOUT_STATE)
        status, kind, body = self.fetch(base + "/api/tournament")
        self.assertEqual(status, 200)
        self.assertIn("application/json", kind)
        state = json.loads(body)
        for key in ("format", "stage", "knockout", "rounds", "games", "standings"):
            self.assertEqual(state[key], KNOCKOUT_STATE[key], key)
        self.assertTrue(state["games"]["r10b3"]["armageddon"])
        self.assertEqual(state["games"]["r10b3"]["draw_odds"], "black")

    def test_champion_state_and_page(self):
        crowned = json.loads(json.dumps(KNOCKOUT_STATE))
        crowned.update(stage="finished", finished=True, winner="A")
        crowned["knockout"].update(champion="A", runner_up="B", third="C")
        base = self.serve(crowned)
        status, _, body = self.fetch(base + "/api/tournament")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["knockout"]["champion"], "A")
        status, kind, page = self.fetch(base + "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", kind)
        self.assertIn(b'id="bracketCard"', page)
        self.assertIn(b'id="champOverlay"', page)

    def test_old_state_without_new_fields(self):
        old = {k: v for k, v in KNOCKOUT_STATE.items() if k not in ("format", "stage", "knockout")}
        old["rounds"] = old["rounds"][:1]
        base = self.serve(old)
        status, _, body = self.fetch(base + "/api/tournament")
        self.assertEqual(status, 200)
        state = json.loads(body)
        self.assertNotIn("knockout", state)
        self.assertNotIn("format", state)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(NODE, "node is not installed")
class PerModelLadderPageTest(unittest.TestCase):
    """ladderDepth / ladderTag / ladderLine from the page, run in node: every AI has its own Stockfish depth."""

    def run_js(self, ladder, body: str):
        page = viewer.PAGE
        src = page[page.index("// Stockfish ladder: the player keeps one name"):page.index("function renderAgents()")]
        script = ("const esc = s => String(s);\n" + f"let data = {{ladder: {json.dumps(ladder)}}};\n" + src + "\n" + body)
        return subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=60, check=True).stdout.strip()

    def test_one_line_per_ai_and_the_game_depth(self):
        ladder = {"player": "Stockfish 19", "start_depth": 4, "wins_to_step": 2,
                  "players": {"Sonnet 5.5": {"depth": 5, "streak": 1}, "GPT-6.1 Sol": {"depth": 4, "streak": 0}}}
        out = self.run_js(ladder, 'console.log([ladderLine("Sonnet 5.5"), ladderLine("Stockfish 19"), '
                                  'ladderTag("Stockfish 19", {stockfish_depth: 5}), ladderTag("Stockfish 19")].join("|"));')
        line, sf_line, game_tag, row_tag = out.split("|")
        self.assertIn('class="ladder-line"', line)
        self.assertIn("v SF depth 5, 1 of 2 wins", line)
        self.assertEqual(sf_line, "")
        self.assertIn("depth 5", game_tag)
        self.assertEqual(row_tag, "", "no single Stockfish depth in the standings any more")

    def test_an_old_shared_ladder_state_still_shows_its_depth(self):
        out = self.run_js({"player": "Stockfish 19", "depth": 6}, 'console.log(ladderTag("Stockfish 19") + "|" + ladderLine("Sonnet 5.5"));')
        tag, line = out.split("|")
        self.assertIn("depth 6", tag)
        self.assertEqual(line, "")

    def test_series_score_over_3_ladder_line(self):
        ladder = {
            "player": "Stockfish 19",
            "start_depth": 1,
            "wins_to_step": 2,
            "series_games": 3,
            "players": {
                "uci_carlsen_mind v0.9": {"depth": 2, "score": 1.5, "games": 2, "series_games": 3, "streak": 1},
                "uci_natural_theory": {"depth": 1, "score": 1.0, "games": 1, "series_games": 3, "streak": 1},
                "Playbook-chess": {"depth": 1, "score": 0.0, "games": 0, "series_games": 3, "streak": 0},
            },
        }
        out = self.run_js(
            ladder,
            'console.log([ladderLine("uci_carlsen_mind v0.9"), ladderLine("uci_natural_theory"), '
            'ladderLine("Playbook-chess"), ladderLine("Stockfish 19")].join("|"));',
        )
        c_line, t_line, p_line, sf_line = out.split("|")
        self.assertIn("v SF depth 2 \u00b7 1.5/3 vs SF", c_line)
        self.assertIn("unbeaten score 1.5/3 carries across tournaments", c_line)
        self.assertIn("v SF depth 1 \u00b7 1/3 vs SF", t_line)
        self.assertIn("v SF depth 1 \u00b7 0/3 vs SF", p_line)
        self.assertEqual(sf_line, "")

    def test_focus_leaderboard_includes_ladder_line(self):
        page = viewer.PAGE
        lad_src = page[page.index("// Stockfish ladder: the player keeps one name"):page.index("function renderAgents()")]
        lb_src = page[page.index("function leaderboardHtml(game)"):page.index("// ---- auto-focus: which board")]
        state = {
            "standings": [
                {"rank": 1, "name": "uci_carlsen_mind v0.9", "points": 2.5, "elo": 1525, "elo_delta": 25},
                {"rank": 2, "name": "Stockfish 19", "points": 1.5, "elo": 1495, "elo_delta": -5},
            ],
            "ladder": {
                "player": "Stockfish 19",
                "start_depth": 1,
                "wins_to_step": 2,
                "series_games": 3,
                "players": {
                    "uci_carlsen_mind v0.9": {"depth": 3, "score": 1.5, "games": 2, "series_games": 3, "streak": 1},
                },
            },
        }
        script = (
            "const esc = s => String(s);\n"
            "const pn = n => `<span class=\"pn-wrap\">${n}</span>`;\n"
            "const fmtInfo = () => null;\n"
            "const ko = () => null;\n"
            "const crownSvg = () => '';\n"
            f"let data = {json.dumps(state)};\n"
            + lad_src
            + "\n"
            + lb_src
            + "\nconsole.log(leaderboardHtml({white: 'uci_carlsen_mind v0.9', black: 'Stockfish 19'}));"
        )
        html = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=60, check=True).stdout.strip()
        self.assertIn('class="lb-name-row"', html)
        self.assertIn('class="ladder-line"', html)
        self.assertIn("v SF depth 3 \u00b7 1.5/3 vs SF", html)

    def test_round_robin_tournament_summary_runner_up_fallback(self):
        row = viewer.tournament_summary({
            "id": "rr-1",
            "finished": True,
            "winner": "uci_carlsen_mind v0.9",
            "standings": [
                {"name": "uci_carlsen_mind v0.9", "points": 5.0},
                {"name": "uci_natural_theory", "points": 3.5},
            ],
        })
        self.assertEqual(row["champion"], "uci_carlsen_mind v0.9")
        self.assertEqual(row["runner_up"], "uci_natural_theory")


@unittest.skipUnless(NODE, "node is not installed")
class EngineMatchWordingTest(unittest.TestCase):
    """render() from the page, run in node with a stub document: a match between two UCI engines gets its own chips
    and rules, a tournament with AI models keeps its text."""

    def render(self, state: dict) -> dict:
        page = viewer.PAGE
        ladder = page[page.index("// Stockfish ladder: the player keeps one name"):page.index("// DISK-CHIP-START")]
        body = page[page.index("function render() {"):page.index("function pairingOf(gid)")]
        chip = page[page.index("function stageChip(cfg) {"):page.index("function matchGameList(m) {")]
        script = (
            "const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/\"/g, '&quot;');\n"
            f"const data = {json.dumps(state)}, out = {{}};\n"
            "const document = { title: '', body: { classList: { toggle() {} } }, getElementById: id => ({ id }) };\n"
            "const setHTML = (el, html) => { out[el.id] = html; };\n"
            "const STREAM = false, HOSTED = true, focusId = null, selected = null, autoFocus = false, analysisOn = true;\n"
            "const soundOn = false, commentaryOn = false, needGesture = false, FOCUS_MIN_MS = 1, FOCUS_MAX_MS = 1;\n"
            "const isArchive = () => true, pn = esc, route = () => '', clock = String, publishChip = () => '';\n"
            "const isGameLive = () => false, isGameAborted = () => false;\n"
            "const noop = () => {}, renderLinks = noop, renderArchiveBar = noop, syncHumanGameHash = noop,\n"
            "  renderBanner = noop, renderBoards = noop, applySplit = noop, renderTicker = noop, renderBracket = noop,\n"
            "  renderAgents = noop, syncCommentaryTarget = noop;\n"
            + ladder + body + chip + "\nrender();\nconsole.log(JSON.stringify(out));")
        out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
        return json.loads(out.stdout)

    def test_engine_match(self):
        state = {
            "id": "vijo-op-d1-a1-x", "title": "A vs B", "finished": False, "current_round": 2, "games_total": 60,
            "players": [{"name": "uci-vijo-op", "provider": "uci", "model": "200,000 nodes per move, net <b>x</b>"},
                        {"name": "Stockfish 19", "provider": "uci", "model": "fixed depth 1"}],
            "config": {"format": "match", "timeControlMs": 0, "maxAttempts": 1, "startElo": 1500, "eloK": 32, "rounds": 30},
            "standings": [{"name": "uci-vijo-op", "rank": 1, "points": 3}],
            "ladder": {"player": "Stockfish 19", "players": {"uci-vijo-op": {"depth": 1, "score": 3, "games": 4, "series_games": 8}}},
        }
        out = self.render(state)
        self.assertIn("Pair <b>2</b> of up to 30", out["chips"])
        self.assertIn("No clock", out["chips"])
        self.assertIn("Match, up to <b>60</b> games", out["chips"])
        self.assertIn("v SF depth 1 \u00b7 3 of 4 points", out["standings"])
        for wrong in ("min", "tries per move", "Swiss", "K=", "carries across", "3 invalid replies"):
            self.assertNotIn(wrong, out["chips"] + out["standings"])
        rules = out["rules"]
        self.assertIn("<li>uci-vijo-op: 200,000 nodes per move, net &lt;b&gt;x&lt;/b&gt;.</li>", rules)
        self.assertIn("<li>Stockfish 19: fixed depth 1.</li>", rules)
        self.assertIn("at least 99% likelihood that it is the stronger side, after 8 to 60 games", rules)
        for wrong in ("no chess engine", "thinking time", "High effort", "Swiss", "bye", "Each AI", "Stockfish analysis"):
            self.assertNotIn(wrong, rules)
        other = {**state, "id": "other-engine-1", "config": {**state["config"], "timeControlMs": 300000, "incrementMs": 3000}}
        out = self.render(other)
        self.assertIn("<b>5 min + 3 s</b> per player", out["chips"])
        self.assertNotIn("99%", out["rules"], "the ladder rule belongs to uci-vijo-op only")

    def test_single_game_rounds_are_not_called_pairs(self):
        out = self.render({
            "id": "vijo-neo-x", "title": "N", "format": "match", "finished": False, "current_round": 1, "games_total": 3,
            "players": [{"name": "uci-vijo-neo", "provider": "uci", "model": "uci-vijo-neo (Threads=1)"},
                        {"name": "Stockfish 19", "provider": "uci"}],
            "config": {"timeControlMs": 60000, "incrementMs": 1000, "rounds": 3}})
        self.assertIn("Round <b>1</b> of up to 3", out["chips"])
        self.assertIn("<li>uci-vijo-neo (Threads=1).</li>", out["rules"])
        self.assertNotIn("pairs", out["rules"])

    def test_engine_climbs_row(self):
        page = viewer.PAGE
        src = page[page.index("// CLIMBS-START"):page.index("// CLIMBS-END")]

        def rows(tours, live=None):
            script = f"{src}\nconsole.log(JSON.stringify(climbRows({json.dumps(tours)}, {json.dumps(live)}, 1000000)));"
            out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
            return [(r["id"], r["engine"], r["status"], r["live"]) for r in json.loads(out.stdout)]

        op = {"id": "vijo-op-d1-a1-x", "title": "ladder depth 1", "finished": True, "champion": "uci-vijo-op v0.1.0", "created_at": "2027-01-01"}
        newer = {"id": "vijo-op-d2-a1-x", "title": "ladder depth 2", "finished": True, "champion": "Stockfish 19", "created_at": "2027-01-02"}
        ai = {"id": "ai-1", "title": "AI", "finished": True}
        neo = {"id": "vijo-neo-sf19-d3-a2-x", "title": "Depth 3", "finished": False, "updated_epoch_ms": 900000}
        self.assertEqual(rows({"current": "ai-2", "tournaments": [ai]}), [], "no engine match: no row")
        self.assertEqual(rows({"current": "ai-2", "tournaments": [op, ai, newer]}), [(newer["id"], "uci-vijo-op", "match lost, depth 2", False)])
        self.assertEqual(rows({"current": neo["id"], "tournaments": [op]}, neo),
                         [(op["id"], "uci-vijo-op", "match won, depth 1", False), (neo["id"], "uci-vijo-neo", "LIVE, depth 3", True)])
        self.assertEqual(rows({"current": neo["id"], "tournaments": []}, {**neo, "updated_epoch_ms": 600000}),
                         [(neo["id"], "uci-vijo-neo", "not finished, depth 3", False)], "a silent runner is not LIVE")
        self.assertEqual(rows({"current": neo["id"], "tournaments": []}), [(neo["id"], "uci-vijo-neo", "depth 3", False)],
                         "the list has only the id of the current match: LIVE needs its state")

    def test_ai_tournament_keeps_its_text(self):
        state = {
            "id": "swiss-1", "title": "AI", "finished": False, "current_round": 2, "games_total": 60,
            "players": [{"name": "GPT", "provider": "codex"}, {"name": "Stockfish 19", "provider": "uci"}],
            "config": {"format": "match", "timeControlMs": 600000, "incrementMs": 5000, "maxAttempts": 3, "startElo": 1500,
                       "eloK": 32, "rounds": 5},
        }
        out = self.render(state)
        self.assertEqual(
            out["chips"],
            '<span class="chip live">Round <b>2</b> of 5</span><span class="chip"><b>10 min + 5 s</b> per player</span>'
            '<span class="chip"><b>3</b> tries per move, then forfeit</span>'
            '<span class="chip">Swiss, Elo start <b>1500</b>, K=32</span>'
            '<span class="chip btn " data-toggle-sound title="A short click whenever a new move appears on a visible board">'
            'Move sound: <b>off</b></span>')
        self.assertEqual(out["rules"].count("<li>"), 8)
        for text in ("Each AI picks every move itself: no tools, no code, no chess engine.", "10 minutes of model thinking time",
                     "Every model thinks at High effort.", "Swiss pairing: same score meets same score",
                     "Stockfish analysis is for viewers only: the AI players never see it."):
            self.assertIn(text, out["rules"])


class StateClassClashTest(unittest.TestCase):
    """2026-10-16: the Commentary chip's "click to start" state and the hosted "Connecting" banner used the class
    `wait`, which is also the full-width waiting screen (`.wait { grid-column: 1 / -1; display: flex; ... }`).
    The chip turned into a giant pill and stretched the Move sound chip beside it."""

    def test_chip_and_banner_states_do_not_reuse_the_waiting_screen_class(self):
        page = viewer.PAGE
        self.assertIn(".wait { grid-column: 1 / -1;", page)
        self.assertIn('(needGesture ? "gesture" : "on")', page)
        self.assertIn(".chip.btn.gesture {", page)
        self.assertNotIn(".chip.btn.wait", page)
        self.assertIn('cls = feedFailed ? "off" : "connecting";', page)


@unittest.skipUnless(NODE, "node is not installed")
class EvalBarAndSingleEngineTest(unittest.TestCase):
    """Regression tests for eval bar POV/flip stability, single-line .pbar names, and single-engine .infocol lock."""

    def run_eval_js(self, body: str):
        page = viewer.PAGE
        src = page[page.index("// EVAL-BAR-START"):page.index("// EVAL-BAR-END")]
        # Provide minimal stubs for globals referenced inside eval helpers.
        stub = (
            "let data = {analysis_engine: null, annotation_engine: null, eval_track: {}, analysis: {}};\n"
            "let analysisOn = true, replayEval = {}, replayFetchAt = 0, liveEvalHold = {};\n"
            "const API_BASE = '', archiveId = '';\n"
            "function esc(s){ return String(s || ''); }\n"
            "function pn(s){ return String(s || ''); }\n"
        )
        script = stub + src + "\n" + body
        return subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=60, check=True).stdout.strip()

    def test_tournament8_side_pov_plies_never_flip_sign(self):
        js = r"""
        const r1b2 = { id: "r1b2", white: "Leela (Lc0)", black: "Maia-2 (Strong)", moves: [
          { ply: 70, side: "black", eval_cp: -482, comment: "Engine: Maia-2 Strong\nEval: -482 cp" },
          { ply: 71, side: "white", eval_cp: 2625, comment: "Engine: Leela Chess Zero\nEval: +26.25 pawns (+2625 cp)" },
          { ply: 75, side: "white", eval_cp: 10000, mate: 2, comment: "Engine: Leela Chess Zero\nEval: Mate in 2" },
          { ply: 76, side: "black", eval_cp: -502, comment: "Engine: Maia-2 Strong\nEval: -502 cp" },
          { ply: 77, side: "white", eval_cp: 10000, mate: 1, comment: "Engine: Leela Chess Zero\nEval: Mate in 1" },
        ]};
        const r2b1 = { id: "r2b1", white: "Stockfish 19 (D4)", black: "ai_natural_neon (Kotov)", moves: [
          { ply: 36, side: "black", eval_cp: -1390, comment: "Engine: ai_natural_neon (Kotov)\nEval: -1390 cp" },
          { ply: 37, side: "white", eval_cp: 684, comment: "Engine: Stockfish 19\nEval: +6.84 pawns (+684 cp)" },
        ]};
        const r1b1 = { id: "r1b1", white: "ai_natural_neon (Kotov)", black: "Stockfish 19 (D4)", moves: [
          { ply: 176, side: "black", eval_cp: 710, comment: "Engine: Stockfish 19\nEval: +7.10 pawns (+710 cp)" },
          { ply: 177, side: "white", eval_cp: -3897, comment: "Intuition: -3897 cp\nEval: -3897 cp" },
          { ply: 178, side: "black", eval_cp: 695, comment: "Engine: Stockfish 19\nEval: +6.95 pawns (+695 cp)" },
        ]};
        const r2b2 = { id: "r2b2", white: "Maia-2 (Strong)", black: "Leela (Lc0)", moves: [
          { ply: 21, side: "white", eval_cp: -74, comment: "Engine: Maia-2 Strong\nEval: -74 cp" },
          { ply: 22, side: "black", eval_cp: 275, comment: "Engine: Leela Chess Zero\nEval: +275 cp" },
          { ply: 44, side: "black", eval_cp: 10000, mate: 3, comment: "Engine: Leela Chess Zero\nEval: Mate in 3" },
        ]};
        const whiteLegacy = { id: "old", white: "LLM A", black: "LLM B", moves: [
          { ply: 2, side: "black", eval_cp: 180, comment: "I develop the knight." },
          { ply: 4, side: "black", eval_cp: 220, eval_pov: "white", comment: "Engine: Custom\nEval: +220 cp" },
          { ply: 6, side: "black", eval_cp: 250, eval_pov: "side", comment: "plain comment" },
        ]};
        const sfMateNeg = parseThinkingEval("Engine: Stockfish 19\nEval: Mate in -1", "white", "Stockfish 19");
        console.log(JSON.stringify({
          r1b2_70: moveEval(r1b2, r1b2.moves[0]).cp,
          r1b2_71: moveEval(r1b2, r1b2.moves[1]).cp,
          r1b2_75_share: whiteShare(moveEval(r1b2, r1b2.moves[2])),
          r1b2_76: moveEval(r1b2, r1b2.moves[3]).cp,
          r2b1_36: moveEval(r2b1, r2b1.moves[0]).cp,
          r2b1_37: moveEval(r2b1, r2b1.moves[1]).cp,
          r1b1_176: moveEval(r1b1, r1b1.moves[0]).cp,
          r1b1_177: moveEval(r1b1, r1b1.moves[1]).cp,
          r1b1_178: moveEval(r1b1, r1b1.moves[2]).cp,
          r2b2_21: moveEval(r2b2, r2b2.moves[0]).cp,
          r2b2_22: moveEval(r2b2, r2b2.moves[1]).cp,
          r2b2_44_mate: moveEval(r2b2, r2b2.moves[2]).mate,
          r2b2_44_share: whiteShare(moveEval(r2b2, r2b2.moves[2])),
          legacy_plain: moveEval(whiteLegacy, whiteLegacy.moves[0]).cp,
          legacy_white_pov: moveEval(whiteLegacy, whiteLegacy.moves[1]).cp,
          explicit_side_pov: moveEval(whiteLegacy, whiteLegacy.moves[2]).cp,
          sf_mate_neg: sfMateNeg.mate,
          sf_mate_neg_share: whiteShare(sfMateNeg),
        }));
        """
        res = json.loads(self.run_eval_js(js))
        self.assertEqual(res["r1b2_70"], 482)
        self.assertEqual(res["r1b2_71"], 2625)
        self.assertEqual(res["r1b2_75_share"], 100)
        self.assertEqual(res["r1b2_76"], 502)
        self.assertEqual(res["r2b1_36"], 1390)
        self.assertEqual(res["r2b1_37"], 684)
        self.assertEqual(res["r1b1_176"], -710)
        self.assertEqual(res["r1b1_177"], -3897)
        self.assertEqual(res["r1b1_178"], -695)
        self.assertEqual(res["r2b2_21"], -74)
        self.assertEqual(res["r2b2_22"], -275)
        self.assertEqual(res["r2b2_44_mate"], -3)
        self.assertEqual(res["r2b2_44_share"], 0)
        self.assertEqual(res["legacy_plain"], 180)
        self.assertEqual(res["legacy_white_pov"], 220)
        self.assertEqual(res["explicit_side_pov"], -250)
        self.assertEqual(res["sf_mate_neg"], -1)
        self.assertEqual(res["sf_mate_neg_share"], 0)

    def test_fetch_thinking_preserves_flipped_evalbar(self):
        self.assertIn("paintEval(c, c.game, ev, t.mode, isBoardFlipped(c.game));", viewer.PAGE)

    def test_playwright_evalbar_flip_and_pbar_single_engine_lock(self):
        try:
            from playwright.sync_api import sync_playwright
        except Exception:
            self.skipTest("playwright python package not installed")
        exe = next(Path(r"C:\Users\marvi\AppData\Local\ms-playwright").glob("chromium_headless_shell-*/chrome-headless-shell-win64/chrome-headless-shell.exe"), None)
        launch_kw = {"executable_path": str(exe), "headless": True} if exe and exe.exists() else {"headless": True}

        state = {
            "id": "evalbar-ui-test",
            "title": "Eval Bar & Single Engine Lock Test",
            "format": "drr",
            "players": [{"name": "Stockfish 19 (D4)"}, {"name": "ai_natural_neon (Kotov)"}],
            "standings": [
                {"name": "Stockfish 19 (D4)", "points": 1.0, "played": 1, "wins": 1, "draws": 0, "losses": 0, "elo": 2600, "rank": 1},
                {"name": "ai_natural_neon (Kotov)", "points": 0.0, "played": 1, "wins": 0, "draws": 0, "losses": 1, "elo": 1800, "rank": 2},
            ],
            "current_round": 1,
            "rounds": [{"round": 1, "label": "Round 1", "status": "live", "pairings": [{"game_id": "r2b1", "label": "R2B1"}]}],
            "games": {
                "r2b1": {
                    "id": "r2b1",
                    "round": 1,
                    "board": 1,
                    "white": "Stockfish 19 (D4)",
                    "black": "ai_natural_neon (Kotov)",
                    "status": "live",
                    "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                    "moves": [
                        {"ply": 1, "side": "white", "san": "e4", "uci": "e2e4", "eval_cp": 684, "elapsed_ms": 1000,
                         "comment": "Engine: Stockfish 19 (sf_19)\nEval: +6.84 pawns (+684 cp)\nPV: e4 e5\nDecision: e4 (e2e4)"},
                        {"ply": 2, "side": "black", "san": "e5", "uci": "e7e5", "eval_cp": -1390, "elapsed_ms": 2000,
                         "comment": "Engine: ai_natural_neon (Kotov)\nEval: -1390 cp\nPV: e5\nDecision: e5 (e7e5)"},
                    ],
                    "thinking": {"side": "white", "since_epoch_ms": 1700000000000},
                }
            },
        }
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / f"{state['id']}-tournament.json"
        path.write_text(json.dumps(state), encoding="utf-8")

        class H(viewer.Handler):
            pass

        H.state_path, H.live_dir = path, Path(tmp.name)
        H.analyzer = H.annotator = H.commentator = None
        server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_address[1]}"

        with sync_playwright() as p:
            browser = p.chromium.launch(**launch_kw)
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 900})
                page.goto(base, wait_until="domcontentloaded")
                card = page.locator('[data-game="r2b1"]')
                card.wait_for(state="visible")
                # Flipped by default (Stockfish 19 White, ai_natural_neon Black at bottom): .evalbar.flipped -> white fill at top: 0
                evalbar = card.locator('[data-part="evalbar"]')
                self.assertIn("flipped", evalbar.get_attribute("class") or "")
                top_val = card.locator('[data-part="evalwhite"]').evaluate("el => getComputedStyle(el).top")
                self.assertEqual(top_val, "0px")
                # .pbar .name single-line ellipsis
                name_ws = card.locator('.pbar .name').first.evaluate("el => getComputedStyle(el).whiteSpace")
                self.assertEqual(name_ws, "nowrap")

                # Click Black's .pbar -> locks entire .infocol to Black only
                card.locator('.pbar[data-eng-side="black"]').click()
                self.assertIn("eng-selected", card.locator('.pbar[data-eng-side="black"]').get_attribute("class") or "")
                self.assertIn("ai_natural_neon (Kotov)", card.locator('[data-part="comment"]').inner_text())
                self.assertNotIn("Stockfish 19", card.locator('[data-part="comment"]').inner_text())
                self.assertIn("ai_natural_neon (Kotov)", card.locator('[data-part="thinkhead"]').inner_text())
                self.assertNotIn("Stockfish 19", card.locator('[data-part="thinkhead"]').inner_text())
                self.assertEqual(card.locator('[data-eng-view="black"]').get_attribute("aria-pressed"), "true")

                # Click Black's .pbar again -> toggles back to Running
                card.locator('.pbar[data-eng-side="black"]').click()
                self.assertEqual(card.locator('[data-eng-view="running"]').get_attribute("aria-pressed"), "true")

                # Click White's .pbar -> locks entire .infocol to White only
                card.locator('.pbar[data-eng-side="white"]').click()
                self.assertIn("Stockfish 19 (D4)", card.locator('[data-part="comment"]').inner_text())
                self.assertNotIn("ai_natural_neon", card.locator('[data-part="comment"]').inner_text())
            finally:
                browser.close()


class LeaderboardAndClockTest(unittest.TestCase):
    """Focused checks for 3+0 vijo-neo clock, 2s round cards, grouped trophies, expanded climbs, and Engine Leaderboard."""

    def test_vijo_neo_default_clock_is_3_plus_0(self):
        import run_vijo_neo_climb as neo_climb

        self.assertEqual(neo_climb.DEFAULT_BASE_MS, 180_000)
        self.assertEqual(neo_climb.DEFAULT_INC_MS, 0)
        args = neo_climb.build_parser().parse_args([])
        self.assertEqual(args.base_ms, 180_000)
        self.assertEqual(args.inc_ms, 0)
        self.assertEqual(
            neo_climb._go_cmd_for_clock("white", {"white": 180_000, "black": 180_000}, inc_ms=0, movetime_ms=0),
            "go wtime 180000 btime 180000 winc 0 binc 0",
        )
        pgn = neo_climb._game_to_pgn(
            {"white": "uci-vijo-neo", "black": "Stockfish 19", "result": "*", "moves": []},
            "uci-vijo-neo vs Stockfish 19",
            base_ms=neo_climb.DEFAULT_BASE_MS,
            inc_ms=neo_climb.DEFAULT_INC_MS,
            movetime_ms=0,
        )
        self.assertIn('[TimeControl "180+0"]', pgn)

    def test_rcard_duration_is_2_seconds(self):
        page = viewer.PAGE
        self.assertIn("const RCARD_MIN_MS = 2000, RCARD_WAIT_MS = 2000, RCARD_MAX_MS = 2000;", page)
        self.assertEqual(page.count('el.style.setProperty("--dur", RCARD_MIN_MS / 1000 + "s");'), 2)
        self.assertIn("if (age >= RCARD_MAX_MS || (age >= RCARD_MIN_MS && !talking && !coming)) { hideRoundCard(); return; }", page)

    def test_engine_tiles_and_leaderboard_card_present(self):
        page = viewer.PAGE
        self.assertIn(".climbs { grid-area: climbs; display: grid;", page)
        self.assertIn('id="engineLeaderboardCard"', page)
        self.assertIn("Engine Leaderboard (vs Stockfish 19)", page)
        self.assertLess(page.index('id="standingsCard"'), page.index('id="engineLeaderboardCard"'))
        self.assertIn("#engineLeaderboardCard .elb-wrap { overflow-x: auto; max-width: 100%; }", page)
        self.assertIn("body.stream .side > .card:not(#standingsCard):not(#agentsCard):not(#bracketCard) { display: none; }", page)

    @unittest.skipUnless(NODE, "node is not installed")
    def test_engine_tile_shows_climb_progress(self):
        """Owner 2027-01-02: the tile says what was beaten, what comes next and how the current try goes."""
        page = viewer.PAGE
        src = (page[page.index("// CLIMBS-START"):page.index("// CLIMBS-END")]
               + page[page.index("function agoLabel("):page.index("const TILE_NAMES")]
               + page[page.index("// Line 2 of an engine tile"):page.index("// One tile per engine")])
        now = 100_000_000

        def tiles(tours, live):
            tours = {"current": live["id"], "tournaments": tours}
            script = (f"{src}\nconsole.log(JSON.stringify(engineLeaderboardRows({json.dumps(tours)}, {json.dumps(live)}, [], {{}}, {now})"
                      f".map(r => [r.model, climbRungText(r), climbNowText(r, {now})])));")
            out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
            return {m: (rung, f"{n['live']} {n['text']}".strip()) for m, rung, n in json.loads(out.stdout)}

        def match(mid, champion, minutes_ago, **more):
            return {"id": mid, "finished": True, "champion": champion, "created_at": f"2027-01-02T{20 - minutes_ago // 60:02d}:{59 - minutes_ago % 60:02d}",
                    "updated_epoch_ms": now - minutes_ago * 60000, **more}

        neo, op = "uci-vijo-neo", "uci-vijo-op"
        won = match("vijo-neo-sf19-d12-a20-x", neo, 30)
        lost = match("vijo-neo-sf19-d13-a7-x", "Stockfish 19", 6)
        op_lost = match("vijo-op-d8-a1-x", "Stockfish 19", 420)
        show = match("vijo-op-turn-d8-x", None, 2, finished=False, players=[op, "Stockfish 19"])
        got = tiles([won, lost, op_lost], show)
        self.assertEqual(got[neo], ("Beat depth 12, trying 13", "Try 7 lost 6 min ago"))
        self.assertEqual(got[op], ("Beat depth 7, next is 8", "LIVE friendly match"))
        # A friendly match that was won never counts as a beaten depth.
        got = tiles([won, lost, op_lost], {**show, "finished": True, "champion": op})
        self.assertEqual(got[op], ("Beat depth 7, next is 8", "Paused, friendly 2 min ago"))
        live = match("vijo-neo-sf19-d13-a8-x", None, 0, finished=False,
                     ladder={"wins_to_step": 2, "players": {neo: {"depth": 13, "score": 0.5, "games": 1}}})
        self.assertEqual(tiles([won, lost], live)[neo], ("Beat depth 12, trying 13", "LIVE try 8: 0.5 of 2 points"))
        self.assertEqual(tiles([lost], won)[neo], ("Beat depth 12, trying 13", "Try 20 won 30 min ago"))
        self.assertEqual(tiles([], won)[neo], ("Beat depth 12, trying 13", "Try 20 won 30 min ago"), "right after a win")
        self.assertEqual(tiles([op_lost], won)[op], ("Beat depth 7, next is 8", "Paused 7 h ago"))

    @unittest.skipUnless(NODE, "node is not installed")
    def test_canonical_names_grouped_trophies_climbs_and_leaderboard(self):
        page = viewer.PAGE
        src = page[page.index("// CLIMBS-START"):page.index("// CLIMBS-END")]
        script = src + r"""
const canonCases = [
  ["uci-vijo-neo v0.2.0", "uci-vijo-neo"],
  ["uci-vijo-neo-tf", "uci-vijo-neo"],
  ["uci-vijo-op v0.1.1", "uci-vijo-op"],
  ["uci_carlsen_mind v0.47", "uci_carlsen_mind"],
  ["uci_natural_theory v0.3", "uci_natural_theory"],
  ["Queen (pawn-8)", "Queen (pawn-8 4-bit)"],
  ["Queen (pawn-8 4-bit)", "Queen (pawn-8 4-bit)"],
  ["ai_natural_neon (Reasoning LLM)", "ai_natural_neon"],
  ["Stockfish 19", "Stockfish 19"],
].map(([inp, exp]) => ({ inp, got: canonicalModelName(inp), exp }));

const grouped = groupTrophies([
  { name: "Stockfish 19", wins: 4, runners_up: 1 },
  { name: "uci_carlsen_mind v0.47", wins: 3, runners_up: 1 },
  { name: "uci_carlsen_mind v0.46", wins: 2, runners_up: 2 },
  { name: "uci-vijo-op v0.1.0", wins: 1, runners_up: 0 },
  { name: "uci-vijo-op v0.1.1", wins: 1, runners_up: 1 },
  { name: "uci_natural_theory", wins: 0, runners_up: 2 },
  { name: "uci-vijo-neo", wins: 2, runners_up: 0 },
  { name: "Queen (pawn-8 4-bit)", wins: 3, runners_up: 2 },
  { name: "ZeroWins", wins: 0, runners_up: 0 },
]);

const tours = {
  current: "vijo-neo-sf19-d3-a1-x",
  tournaments: [
    {
      id: "vijo-op-d2-a1-x",
      title: "uci-vijo-op ladder depth 2",
      finished: true,
      champion: "uci-vijo-op v0.1.1",
      players: ["uci-vijo-op v0.1.1", "Stockfish 19"],
      created_at: "2027-01-01T12:00:00Z",
    },
    {
      id: "carlsen-mind-v0.47-c10-20270101",
      title: "Carlsen Mind v0.47 vs Natural Theory vs Queen vs SF19",
      finished: true,
      champion: "uci_carlsen_mind v0.47",
      runner_up: "Queen (pawn-8 4-bit)",
      players: ["uci_carlsen_mind v0.47", "uci_natural_theory", "Queen (pawn-8 4-bit)", "Stockfish 19"],
      created_at: "2027-01-01T10:00:00Z",
    },
    {
      id: "aichess-neon-d1-a1-20270101",
      title: "ai_natural_neon vs SF19 depth 1",
      finished: true,
      champion: "Stockfish 19",
      players: ["ai_natural_neon (Reasoning LLM)", "Stockfish 19"],
      created_at: "2027-01-01T08:00:00Z",
    },
  ],
};
const live = {
  id: "vijo-neo-sf19-d3-a1-x",
  title: "uci-vijo-neo vs Stockfish 19 Depth 3",
  finished: false,
  updated_epoch_ms: 950000,
  players: [{ name: "uci-vijo-neo" }, { name: "Stockfish 19" }],
};
const ladderCache = {
  "carlsen-mind-v0.47-c10-20270101": {
    id: "carlsen-mind-v0.47-c10-20270101",
    ladder: {
      players: {
        "uci_carlsen_mind v0.47": { depth: 7, score: 2.0 },
        "uci_natural_theory": { depth: 5, score: 1.5 },
        "Queen (pawn-8 4-bit)": { depth: 4, score: 1.0 },
      },
    },
  },
};
const winsTotals = {
  players: [
    { name: "Stockfish 19", wins: 5, runners_up: 1 },
    { name: "uci_carlsen_mind v0.47", wins: 6, runners_up: 1 },
    { name: "uci_carlsen_mind v0.46", wins: 4, runners_up: 2 },
    { name: "Queen (pawn-8 4-bit)", wins: 3, runners_up: 2 },
    { name: "uci_natural_theory", wins: 0, runners_up: 2 },
    { name: "uci-vijo-neo", wins: 2, runners_up: 0 },
    { name: "uci-vijo-op v0.1.0", wins: 1, runners_up: 0 },
    { name: "uci-vijo-op v0.1.1", wins: 1, runners_up: 0 },
  ],
};
const climbs = climbRows(tours, live, 1000000, ladderCache);
const board = engineLeaderboardRows(tours, live, winsTotals, ladderCache, 1000000);
console.log(JSON.stringify({ canonCases, grouped, climbs, board }));
"""
        out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
        res = json.loads(out.stdout)

        for case in res["canonCases"]:
            self.assertEqual(case["got"], case["exp"], case["inp"])

        by_trophy = {p["name"]: p for p in res["grouped"]}
        self.assertEqual(by_trophy["uci_carlsen_mind"], {"name": "uci_carlsen_mind", "wins": 5, "runners_up": 3})
        self.assertEqual(by_trophy["uci-vijo-op"], {"name": "uci-vijo-op", "wins": 2, "runners_up": 1})
        self.assertEqual(by_trophy["uci_natural_theory"], {"name": "uci_natural_theory", "wins": 0, "runners_up": 2})
        self.assertNotIn("ZeroWins", by_trophy)

        climb_map = {r["engine"]: r for r in res["climbs"]}
        self.assertEqual(climb_map["uci-vijo-op"]["status"], "match won, depth 2")
        self.assertEqual(climb_map["uci-vijo-neo"]["status"], "LIVE, depth 3")
        self.assertTrue(climb_map["uci-vijo-neo"]["live"])
        self.assertEqual(climb_map["uci_carlsen_mind"]["status"], "won, depth 7")
        self.assertEqual(climb_map["uci_natural_theory"]["status"], "finished, depth 5")
        self.assertEqual(climb_map["Queen (pawn-8 4-bit)"]["status"], "finished, depth 4")
        self.assertEqual(climb_map["ai_natural_neon"]["status"], "match lost, depth 1")

        board_models = [r["model"] for r in res["board"]]
        self.assertEqual(
            board_models,
            ["uci_carlsen_mind", "uci_natural_theory", "Queen (pawn-8 4-bit)", "uci-vijo-neo", "uci-vijo-op", "ai_natural_neon"],
        )
        self.assertNotIn("Stockfish 19", board_models)
        board_map = {r["model"]: r for r in res["board"]}
        self.assertEqual(board_map["uci_carlsen_mind"]["depthLabel"], "Beat D6 \u00b7 at D7")
        self.assertEqual(board_map["uci_carlsen_mind"]["beatenDepth"], 6)
        self.assertEqual(board_map["uci_carlsen_mind"]["activeDepth"], 7)
        self.assertEqual(board_map["uci_carlsen_mind"]["wins"], 10)
        self.assertEqual(board_map["uci_carlsen_mind"]["runners_up"], 3)
        self.assertEqual(board_map["uci_natural_theory"]["depthLabel"], "Beat D4 \u00b7 at D5")
        self.assertEqual(board_map["uci_natural_theory"]["runners_up"], 2)
        self.assertEqual(board_map["Queen (pawn-8 4-bit)"]["depthLabel"], "Beat D3 \u00b7 at D4")
        self.assertEqual(board_map["uci-vijo-neo"]["depthLabel"], "Beat D2 \u00b7 at D3")
        self.assertEqual(board_map["uci-vijo-neo"]["status"], "LIVE")
        self.assertEqual(board_map["uci-vijo-op"]["depthLabel"], "Beat D2")
        self.assertEqual(board_map["uci-vijo-op"]["beatenDepth"], 2)
        self.assertEqual(board_map["uci-vijo-op"]["wins"], 2)
        self.assertEqual(board_map["ai_natural_neon"]["depthLabel"], "Trying D1")
        self.assertEqual(board_map["ai_natural_neon"]["beatenDepth"], 0)

    @unittest.skipUnless(NODE, "node is not installed")
    def test_vijo_neo_3m0_renders_cleanly_in_viewer(self):
        helper = EngineMatchWordingTest()
        out = helper.render({
            "id": "vijo-neo-sf19-d3-a1-x",
            "title": "uci-vijo-neo vs Stockfish 19 Depth 3",
            "finished": False,
            "current_round": 1,
            "games_total": 3,
            "players": [
                {"name": "uci-vijo-neo", "provider": "uci", "model": "uci-vijo-neo (Threads=1)"},
                {"name": "Stockfish 19", "provider": "uci"},
            ],
            "config": {"format": "match", "timeControlMs": 180000, "incrementMs": 0, "rounds": 3},
        })
        self.assertIn("<b>3 min</b> per player", out["chips"])
        self.assertNotIn("No clock", out["chips"])
        self.assertIn("3 min per player, no increment; the clock runs out = loss on time.", out["rules"])

    @unittest.skipUnless(NODE, "node is not installed")
    def test_ladder_archive_fetch_includes_older_queen_archive_and_skips_negative_cache(self):
        page = viewer.PAGE
        src = page[page.index("// CLIMBS-START"):page.index("// CLIMBS-END")]
        poll_start = page.index("async function pollLadderArchives()")
        poll_end = page.index("function tourLabel(t)", poll_start)
        poll_src = page[poll_start:poll_end]
        self.assertNotIn("ladderArchiveCache[id] = null", poll_src)
        self.assertIn('if (got && typeof got === "object" && got.id)', poll_src)

        script = src + r"""
const tours = {
  current: "vijo-neo-sf19-d3-a1-x",
  tournaments: [
    {
      id: "vijo-op-d2-a1-x",
      title: "uci-vijo-op ladder depth 2",
      finished: true,
      champion: "uci-vijo-op v0.1.1",
      players: ["uci-vijo-op v0.1.1", "Stockfish 19"],
      created_at: "2027-01-01T12:00:00Z",
    },
    {
      id: "carlsen-mind-v0-47-c38-20261215-110039",
      title: "Carlsen Mind v0.47 vs Natural Theory vs SF19",
      finished: true,
      champion: "uci_carlsen_mind v0.47",
      players: ["uci_carlsen_mind v0.47", "uci_natural_theory", "Stockfish 19"],
      created_at: "2026-12-15T11:00:39Z",
    },
    {
      id: "carlsen-mind-v0-39-c19-20261213-173611",
      title: "Carlsen Mind v0.39 vs Queen vs Natural Theory vs SF19",
      finished: true,
      champion: "Queen (pawn-8 4-bit)",
      players: ["Queen (pawn-8 4-bit)", "uci_carlsen_mind v0.39", "uci_natural_theory", "Stockfish 19"],
      created_at: "2026-12-13T17:36:11Z",
    },
  ],
};
const live = {
  id: "vijo-neo-sf19-d3-a1-x",
  title: "uci-vijo-neo vs Stockfish 19 Depth 3",
  finished: false,
  updated_epoch_ms: 950000,
  players: [{ name: "uci-vijo-neo" }, { name: "Stockfish 19" }],
};
const idsBefore = ladderArchiveIdsToFetch(tours, live, {});
const cache = {
  "carlsen-mind-v0-47-c38-20261215-110039": {
    id: "carlsen-mind-v0-47-c38-20261215-110039",
    ladder: {
      players: {
        "uci_carlsen_mind v0.47": { depth: 7 },
        "uci_natural_theory": { depth: 5 },
      },
    },
  },
  "carlsen-mind-v0-39-c19-20261213-173611": {
    id: "carlsen-mind-v0-39-c19-20261213-173611",
    ladder: {
      players: {
        "Queen (pawn-8 4-bit)": { depth: 5 },
        "uci_carlsen_mind v0.39": { depth: 6 },
        "uci_natural_theory": { depth: 4 },
      },
    },
  },
};
const idsAfter = ladderArchiveIdsToFetch(tours, live, cache);
const board = engineLeaderboardRows(tours, live, null, cache, 1000000);
console.log(JSON.stringify({ idsBefore, idsAfter, board }));
"""
        out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
        res = json.loads(out.stdout)
        self.assertEqual(
            res["idsBefore"],
            ["carlsen-mind-v0-47-c38-20261215-110039", "carlsen-mind-v0-39-c19-20261213-173611"],
        )
        self.assertEqual(res["idsAfter"], [])
        board_map = {r["model"]: r for r in res["board"]}
        self.assertEqual(board_map["Queen (pawn-8 4-bit)"]["depthLabel"], "Beat D4 \u00b7 at D5")
        self.assertEqual(board_map["uci_carlsen_mind"]["depthLabel"], "Beat D6 \u00b7 at D7")
        self.assertEqual(board_map["uci_natural_theory"]["depthLabel"], "Beat D4 \u00b7 at D5")

    @unittest.skipUnless(NODE, "node is not installed")
    def test_leaderboard_beaten_vs_active_depth_sorting_and_labels(self):
        page = viewer.PAGE
        self.assertIn('<th class="num">SF19 Rung</th>', page)
        self.assertIn("#engineLeaderboardCard td.elb-depth {", page)
        self.assertIn('class="elb-depth" title="${esc(r.depthTitle)}"', page)

        src = page[page.index("// CLIMBS-START"):page.index("// CLIMBS-END")]
        script = src + r"""
const tours = {
  current: "vijo-neo-sf19-d8-a1-x",
  tournaments: [
    // Explicit steps: beat 1..7, currently live at 8
    {
      id: "vijo-neo-sf19-d8-a1-x",
      title: "uci-vijo-neo vs Stockfish 19 Depth 8",
      finished: false,
      updated_epoch_ms: 990000,
      players: ["uci-vijo-neo", "Stockfish 19"],
      created_at: "2027-01-02T00:00:00Z",
    },
    // Won D5 cleanly, no higher rung -> Beat D5 (must outrank Beat D4 * at D6!)
    {
      id: "vijo-op-d5-a1-x",
      title: "uci-vijo-op ladder depth 5",
      finished: true,
      champion: "uci-vijo-op v0.2.0",
      players: ["uci-vijo-op v0.2.0", "Stockfish 19"],
      created_at: "2027-01-01T18:00:00Z",
    },
    // Won D4, lost D6 -> Beat D4 * at D6 (ranks BELOW Beat D5, ABOVE Beat D4 * at D5)
    {
      id: "carlsen-mind-v0.50-c1-x",
      title: "Carlsen Mind v0.50",
      finished: true,
      champion: "Stockfish 19",
      players: ["uci_carlsen_mind v0.50", "Stockfish 19"],
      created_at: "2027-01-01T15:00:00Z",
    },
    // Multi-player archive at D5 without steps -> Beat D4 * at D5
    {
      id: "carlsen-mind-v0.40-c2-x",
      title: "Queen vs Natural Theory",
      finished: true,
      champion: "Queen (pawn-8 4-bit)",
      players: ["Queen (pawn-8 4-bit)", "uci_natural_theory", "Stockfish 19"],
      created_at: "2027-01-01T12:00:00Z",
    },
    // Abandoned match with champion set must NOT count as beaten
    {
      id: "aichess-neon-d4-a1-x",
      title: "ai_natural_neon vs SF19 depth 4",
      finished: true,
      abandoned: true,
      champion: "ai_natural_neon",
      players: ["ai_natural_neon", "Stockfish 19"],
      created_at: "2027-01-01T10:00:00Z",
    },
    // Lost D1 -> Trying D1 (1v1 match ladder state with no steps cleared)
    {
      id: "other-no-win-d1",
      title: "NoWinEngine vs SF19 depth 1",
      finished: true,
      champion: "Stockfish 19",
      players: ["NoWinEngine", "Stockfish 19"],
      created_at: "2027-01-01T08:00:00Z",
    },
    // No ladder or depth recorded anywhere -> "-"
    {
      id: "other-no-depth",
      title: "NoDepthEngine vs Stockfish 19",
      finished: true,
      champion: "Stockfish 19",
      players: ["NoDepthEngine", "Stockfish 19"],
      created_at: "2027-01-01T06:00:00Z",
    },
  ],
};
const live = {
  id: "vijo-neo-sf19-d8-a1-x",
  title: "uci-vijo-neo vs Stockfish 19 Depth 8",
  finished: false,
  updated_epoch_ms: 990000,
  players: [{ name: "uci-vijo-neo" }, { name: "Stockfish 19" }],
  ladder: {
    player: "Stockfish 19",
    start_depth: 1,
    players: {
      "uci-vijo-neo": {
        depth: 8,
        steps: [{ depth: 1 }, { depth: 2 }, { depth: 3 }, { depth: 4 }, { depth: 5 }, { depth: 6 }, { depth: 7 }],
      },
    },
  },
};
const cache = {
  "carlsen-mind-v0.50-c1-x": {
    id: "carlsen-mind-v0.50-c1-x",
    ladder: {
      start_depth: 1,
      players: {
        "uci_carlsen_mind v0.50": {
          depth: 6,
          steps: [{ depth: 1 }, { depth: 2 }, { depth: 3 }, { depth: 4 }],
        },
      },
    },
  },
  "carlsen-mind-v0.40-c2-x": {
    id: "carlsen-mind-v0.40-c2-x",
    ladder: {
      start_depth: 1,
      players: {
        "Queen (pawn-8 4-bit)": { depth: 5 },
        "uci_natural_theory": { depth: 3 },
      },
    },
  },
  "aichess-neon-d4-a1-x": {
    id: "aichess-neon-d4-a1-x",
    abandoned: true,
    ladder: {
      start_depth: 4,
      players: {
        "ai_natural_neon": { depth: 4, steps: [] },
      },
    },
  },
  "other-no-win-d1": {
    id: "other-no-win-d1",
    ladder: {
      start_depth: 1,
      players: {
        "NoWinEngine": { depth: 1, steps: [] },
      },
    },
  },
};
const board = engineLeaderboardRows(tours, live, null, cache, 1000000);
const labels = {
  none: formatDepthLabel(null, null),
  d7_d8: formatDepthLabel(7, 8),
  d5_same: formatDepthLabel(5, 5),
  d5_only: formatDepthLabel(5, null),
  try_d1: formatDepthLabel(0, 1),
  d8_unl: formatDepthLabel(8, "unlimited"),
  unl: formatDepthLabel("unlimited", "unlimited"),
};
console.log(JSON.stringify({ board, labels }));
"""
        out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
        res = json.loads(out.stdout)
        models = [r["model"] for r in res["board"]]
        self.assertEqual(
            models,
            ["uci-vijo-neo", "uci-vijo-op", "uci_carlsen_mind", "Queen (pawn-8 4-bit)", "uci_natural_theory", "ai_natural_neon", "NoWinEngine", "NoDepthEngine"],
        )
        by_m = {r["model"]: r for r in res["board"]}
        self.assertEqual(by_m["uci-vijo-neo"]["depthLabel"], "Beat D7 \u00b7 at D8")
        self.assertEqual(by_m["uci-vijo-neo"]["beatenDepth"], 7)
        self.assertEqual(by_m["uci-vijo-neo"]["activeDepth"], 8)
        self.assertEqual(by_m["uci-vijo-neo"]["depthTitle"], "Beat Stockfish 19 Depth 7; currently at Depth 8")
        self.assertEqual(by_m["uci-vijo-op"]["depthLabel"], "Beat D5")
        self.assertEqual(by_m["uci-vijo-op"]["beatenDepth"], 5)
        self.assertEqual(by_m["uci_carlsen_mind"]["depthLabel"], "Beat D4 \u00b7 at D6")
        self.assertEqual(by_m["uci_carlsen_mind"]["beatenDepth"], 4)
        self.assertEqual(by_m["uci_carlsen_mind"]["activeDepth"], 6)
        self.assertEqual(by_m["Queen (pawn-8 4-bit)"]["depthLabel"], "Beat D4 \u00b7 at D5")
        self.assertEqual(by_m["uci_natural_theory"]["depthLabel"], "Beat D2 \u00b7 at D3")
        self.assertEqual(by_m["ai_natural_neon"]["depthLabel"], "Trying D4")
        self.assertEqual(by_m["ai_natural_neon"]["beatenDepth"], 0)
        self.assertEqual(by_m["NoWinEngine"]["depthLabel"], "Trying D1")
        self.assertEqual(by_m["NoWinEngine"]["beatenDepth"], 0)
        self.assertEqual(by_m["NoDepthEngine"]["depthLabel"], "-")
        self.assertIsNone(by_m["NoDepthEngine"]["beatenDepth"])

        self.assertEqual(res["labels"], {
            "none": "-",
            "d7_d8": "Beat D7 \u00b7 at D8",
            "d5_same": "Beat D5",
            "d5_only": "Beat D5",
            "try_d1": "Trying D1",
            "d8_unl": "Beat D8 \u00b7 at Unl",
            "unl": "Beat Unlimited",
        })



