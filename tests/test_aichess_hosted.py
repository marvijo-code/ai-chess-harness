"""The hosted marvijo.com/ai-chess page (tools/aichess_export_page.py) and the local "Published" chip."""

import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import aichess_export_page as exporter  # noqa: E402
import llm_tournament_viewer as viewer  # noqa: E402

FLAGS = '<script>window.AICHESS_API_BASE="/api/aichess"; window.AICHESS_HOSTED=true;</script>'
NODE = shutil.which("node")


class ExporterTest(unittest.TestCase):
    def setUp(self):
        self.page = exporter.build_page()

    def test_flags_are_set_before_the_main_script(self):
        self.assertEqual(self.page.count(FLAGS), 1)
        self.assertLess(self.page.index(FLAGS), self.page.index("const API_BASE = window.AICHESS_API_BASE"))

    def test_head_has_title_description_og_and_favicon(self):
        self.assertIn("<title>AI Chess Tournament - marvijo.com</title>", self.page)
        self.assertNotIn("<title>AI Chess Swiss</title>", self.page)
        self.assertIn('<meta name="description" content="', self.page)
        self.assertIn('<meta property="og:title" content="AI Chess Tournament - marvijo.com">', self.page)
        self.assertIn('<meta property="og:description" content="', self.page)
        self.assertIn('<link rel="icon" href="/favicon.svg" type="image/svg+xml">', self.page)
        self.assertEqual(len(re.findall(r'property="og:', self.page)), 2, "title + description only")

    def test_every_request_uses_api_base(self):
        # No fetch or audio src may hit /api/... directly: on marvijo.com that is the site's own API root.
        for pattern in (r"""fetch\(\s*[`"']/api""", r"""\.src\s*=\s*[`"']/api""", r"""new Audio\(\s*[`"']/api"""):
            self.assertEqual(re.findall(pattern, self.page), [], pattern)
        for path in ("tournament", "commentary?after=", "commentary/audio/", "thinking?", "analyze?",
                     "commentary/focus", "commentary/tour"):
            self.assertIn("${API_BASE}/api/" + path, self.page, path)

    def test_hosted_mode_never_posts_and_never_tours(self):
        for line in self.page.splitlines():
            if 'method: "POST"' in line:
                self.assertIn("if (!HOSTED)", line, line)
        # Human move submission is the only POST allowed in hosted mode.
        self.assertIn('fetch(`${API_BASE}/api/human-move`', self.page)
        self.assertIn("if (HOSTED || STREAM) { tourPending = false; return; }", self.page)   # the live stream never tours either
        self.assertIn("setInterval(poll, HOSTED ? 2000 : 1000);", self.page)
        self.assertIn("setInterval(pollCommentary, HOSTED ? 1500 : 1000);", self.page)
        self.assertIn("since=${encodeURIComponent(data.updated_epoch_ms)}", self.page)

    def test_banner_texts(self):
        for needle in ("Live from the tournament", "Offline: showing the last update from", "Final result",
                       "age < 90", "function stateAgeS()"):
            self.assertIn(needle, self.page, needle)

    def test_commentary_is_on_by_default_and_asks_for_one_click(self):
        self.assertIn('let commentaryOn = HOSTED ? store("swissCommentary") !== "off"', self.page)
        self.assertIn("let needGesture = HOSTED && !(navigator.userActivation", self.page)
        self.assertIn("Commentary is on - click anywhere to hear it", self.page)

    def test_engine_analysis_also_covers_replays_and_finished_boards(self):
        # the pusher adds data.eval_track; evalFor must read it before it gives up on /api/analyze
        self.assertIn("function trackEval(game, ply)", self.page)
        self.assertLess(self.page.index("const tracked = trackEval(game, ply);"), self.page.index("if (analyzeOff) return undefined;"))
        self.assertIn('trackMate ? "" : Math.abs(a.mate)', self.page)

    def test_live_eval_holds_the_last_number_while_the_new_position_has_none(self):
        # after every move the engine has no result for the new position for a moment: the bar must stay
        # where it was, not jump to the middle (owner 2026-10-11, again 2026-10-26)
        self.assertIn("const liveEvalHold = {};", self.page)
        self.assertIn("if (hasScore(cur)) { liveEvalHold[game.id] = cur; return cur; }", self.page)
        self.assertIn('{ ...held, best: "", pv: "", depth: 0, hold: true }', self.page)
        self.assertIn("for (const k of Object.keys(liveEvalHold)) delete liveEvalHold[k];", self.page)

    def test_the_bar_never_invents_the_middle(self):
        # the middle (50%) reads as an even game, so it may only come from the engine or from a draw
        self.assertIn("function hasScore(a) {", self.page)
        self.assertIn("if (!a) return null;", self.page)
        self.assertIn("if (a.over) return null;", self.page)
        self.assertIn('p.evalbar.classList.toggle("unknown", share === null);', self.page)
        self.assertIn('<div class="evalbar unknown" data-part="evalbar"', self.page)   # first paint: hatched, not 50%
        self.assertIn(".evalbar.unknown .white, .evalbar.unknown .mid { display: none; }", self.page)

    def test_a_finished_game_shows_its_winner_on_the_board_and_in_the_bar(self):
        self.assertIn('<div class="board-box"><div class="board" data-part="board"></div><div class="bwin" data-part="boardwin" hidden></div></div>', self.page)
        self.assertIn("function resultCard(game) {", self.page)
        self.assertIn("function resultEval(game) {", self.page)
        self.assertIn("if (ply >= total && gameOver(game)) return resultEval(game);", self.page)
        self.assertIn('const won = ply >= total && gameOver(game) ? resultCard(game) : null;', self.page)
        self.assertIn(".bwin { position: absolute; inset: 0;", self.page)
        # the bar needs no engine to say who won (an earlier tournament on marvijo.com has none)
        self.assertIn(
            'const ev = analysisOn && (data.analysis_engine || won || hasAnyEval(game, c.think) || engMode !== "running") '
            '? evalFor(game, ply, total, { mode: engMode, liveThink: c.think }) : undefined;',
            self.page,
        )
        self.assertIn('data-part="engtoggle"', self.page)
        self.assertIn('store("swissEngView"', self.page)

    def test_phone_header_is_one_row_of_chips_and_one_row_of_links(self):
        phone = self.page[self.page.index("@media (max-width: 700px) {\n  header { gap: 6px;"):]
        phone = phone[:phone.index("</style>")]
        for needle in (".chips, .hdr-links { flex: none;", "flex-wrap: nowrap;", "overflow-x: auto;",
                       ".ticker { flex-wrap: nowrap;", ".wide { display: none; } .narrow { display: inline; }"):
            self.assertIn(needle, phone, needle)
        self.assertIn('<span><span class="wide">Watch the </span>livestream</span>', self.page)
        self.assertIn('<span class="narrow">Tap to hear the commentary</span>', self.page)

    def test_output_is_deterministic_and_has_no_long_dashes(self):
        self.assertEqual(self.page, exporter.build_page())
        for bad in (chr(0x2014), chr(0x2013)):   # em and en dash
            self.assertNotIn(bad, self.page)

    def test_cli_writes_the_same_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ai-chess" / "index.html"
            subprocess.run([sys.executable, str(ROOT / "tools" / "aichess_export_page.py"), "--out", str(out)],
                           check=True, capture_output=True)
            self.assertEqual(out.read_bytes(), self.page.encode("utf-8"))

    def test_a_changed_page_shape_fails_loudly(self):
        with self.assertRaises(ValueError):
            exporter.build_page(page="<html><title>Other</title><script>x</script></html>")


def evalbar_source() -> str:
    page = viewer.PAGE
    return page[page.index("// EVAL-BAR-START"):page.index("// EVAL-BAR-END")]


@unittest.skipUnless(NODE, "node is not installed")
class EvalBarTest(unittest.TestCase):
    """The eval bar and the result card: the page's own functions, run in node.

    Owner 2026-10-26: "the analysis bar goes to the centre randomly, like after every move" and "after a
    game the winner is shown in the middle of the board, and the analysis bar shows who won".
    """

    PRELUDE = """
function esc(s) { return String(s === null || s === undefined ? "" : s); }
function pn(n) { return String(n === null || n === undefined ? "" : n); }
var data = {}, analysisOn = true, liveEvalHold = {}, replayEval = {}, replayFetchAt = 0;
var API_BASE = "", archiveId = null;
function fetch() { return Promise.reject(new Error("no network in the test")); }
"""

    def run_js(self, body: str, state: dict | None = None) -> dict:
        script = (self.PRELUDE + f"data = {json.dumps(state or {})};\n" + evalbar_source() + "\n" + body)
        out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, encoding="utf-8",
                             timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        return json.loads(out.stdout)

    def test_no_number_is_never_the_middle(self):
        got = self.run_js("""
          const live = {id: "g", status: "live", white: "W", black: "B", result: "*"};
          console.log(JSON.stringify({
            missing: whiteShare(null),
            decided: whiteShare({over: true}),
            engineError: whiteShare({error: "boom"}),
            noNumber: whiteShare({fen: "x"}),
            even: whiteShare({cp: 0}),
            liveWithoutHold: evalFor(live, 10, 10),
          }));
        """, {"analysis": {}, "analysis_engine": "Stockfish 19"})
        self.assertEqual(got, {"missing": None, "decided": None, "engineError": None, "noNumber": None,
                               "even": 50, "liveWithoutHold": None})

    def test_the_last_real_number_is_held_after_a_move(self):
        got = self.run_js("""
          liveEvalHold["g"] = {cp: 320, mate: null, depth: 22, engine: "Stockfish 19"};
          const held = evalFor({id: "g", status: "live", white: "W", black: "B", result: "*"}, 12, 12);
          console.log(JSON.stringify({cp: held.cp, hold: held.hold, best: held.best, share: whiteShare(held)}));
        """, {"analysis": {}, "analysis_engine": "Stockfish 19"})
        self.assertEqual(got["cp"], 320)
        self.assertTrue(got["hold"])
        self.assertEqual(got["best"], "")
        self.assertGreater(got["share"], 70)   # the bar keeps the number it had, not 50

    def test_a_finished_game_says_who_won_in_the_bar(self):
        got = self.run_js("""
          const base = {status: "finished", result: "1-0", white: "White AI", black: "Black AI",
                        termination: "checkmate"};
          const draw = {status: "finished", result: "1/2-1/2", white: "A", black: "B",
                        termination: "draw by agreement"};
          const black = {status: "finished", result: "0-1", white: "A", black: "B", termination: "B won on time"};
          const out = {};
          for (const [k, g] of Object.entries({white: base, draw, black})) {
            const ev = evalFor(g, 40, 40);
            out[k] = {share: whiteShare(ev), text: evalText(ev), pv: evalPv(ev), eng: evalEngine(ev), result: !!ev.result};
          }
          const replay = evalFor(base, 10, 40);   // an earlier move of the same game: the engine's job
          out.replay = replay === null || replay === undefined ? null : replay;
          console.log(JSON.stringify(out));
        """)
        self.assertEqual(got["white"]["share"], 100)
        self.assertEqual(got["white"]["text"], "1-0")
        self.assertEqual(got["white"]["pv"], "White AI won - checkmate")
        self.assertEqual(got["white"]["eng"], "result")
        self.assertEqual(got["black"]["share"], 0)
        self.assertEqual(got["black"]["text"], "0-1")
        self.assertEqual(got["draw"]["share"], 50)
        self.assertEqual(got["draw"]["text"], "\u00bd-\u00bd")
        self.assertEqual(got["draw"]["pv"], "Draw - draw by agreement")
        self.assertIsNone(got["replay"], "only the final position is the result; earlier plies are analysed")

    def test_the_winner_card_names_the_score_the_player_and_the_reason(self):
        got = self.run_js("""
          const win = resultCard({status: "finished", result: "1-0", white: "White AI", black: "Black AI",
                                  termination: "checkmate"});
          const draw = resultCard({status: "finished", result: "1/2-1/2", white: "A", black: "B",
                                   termination: "stalemate"});
          const live = resultCard({status: "live", result: "*", white: "A", black: "B"});
          const pending = resultCard({status: "pending", result: "*", white: "A", black: "B"});
          console.log(JSON.stringify({win, draw, live, pending}));
        """)
        self.assertFalse(got["win"]["draw"])
        self.assertIn("1-0", got["win"]["html"])
        self.assertIn("White AI", got["win"]["html"])
        self.assertIn("checkmate", got["win"]["html"])
        self.assertIn("Winner", got["win"]["html"])
        self.assertTrue(got["draw"]["draw"])
        self.assertIn("Draw", got["draw"]["html"])
        self.assertIn("&frac12;-&frac12;", got["draw"]["html"])
        self.assertIsNone(got["live"])
        self.assertIsNone(got["pending"])

    def test_neural_3way_side_pov_and_neon_white_pov_evals(self):
        got = self.run_js("""
          const g3 = {
            id: "r2b1", status: "live", white: "Leela Chess Zero", black: "Stockfish 19", result: "*",
            moves: [
              { ply: 1, side: "white", san: "e4", eval_cp: 19,
                comment: "Engine: Leela Chess Zero (lc0)\\nEval: +19 cp | W 30.7% / D 46.4% / L 22.9%\\nPV: e4 e5" },
              { ply: 2, side: "black", san: "Qc1+", eval_cp: 700,
                comment: "Engine: Stockfish 19 (sf_19)\\nSearch: depth=1\\nEval: +7.00 pawns (+700 cp)\\nPV: Qc1+ Bd2" },
              { ply: 3, side: "white", san: "Bd2", eval_cp: -798,
                comment: "Engine: Maia-2 (maia2-rapid)\\nWin prob (side to move): 100.0% (White win prob: 0.0%, approx +798 cp)" },
              { ply: 4, side: "black", san: "Qxd2+", eval_cp: 798,
                comment: "Engine: Maia-2 (maia2-rapid)\\nWin prob (side to move): 100.0% (White win prob: 0.0%, approx +798 cp)" }
            ]
          };
          const neon = {
            id: "gneon", status: "live", white: "ai_natural_neon", black: "Stockfish 19", result: "*",
            moves: [
              { ply: 1, side: "white", san: "e4", comment: "played e4" },
              { ply: 2, side: "black", san: "c5", eval_cp: -120, comment: "NNUE evaluation using nn-1111.nnue" }
            ]
          };
          const liveThink = { live: true, side: "black", text: "Engine: Stockfish 19 (sf_19)\\nSearch: depth=12\\nEval: +7.00 pawns (+700 cp)\\nPV: Qc1+ Bd2" };
          const evW = evalFor(g3, 4, 4, { mode: "white" });
          const evB = evalFor(g3, 4, 4, { mode: "black" });
          const evRunReplay = evalFor(g3, 2, 4, { mode: "running" });
          const g3LiveBlack = { ...g3, thinking: { side: "black" } };
          const evLive = evalFor(g3LiveBlack, 4, 4, { mode: "running", liveThink });
          const evNeonB = evalFor(neon, 2, 2, { mode: "black" });
          const evNeonWFallback = evalFor(neon, 2, 2, { mode: "white" });
          const evNeonEmpty = evalFor({ id: "ge", status: "live", white: "A", black: "B", moves: [] }, 0, 0, { mode: "white" });
          console.log(JSON.stringify({
            wCp: evW.cp, bCp: evB.cp, runCp: evRunReplay.cp, liveCp: evLive.cp, livePv: evalPv(evLive),
            neonBCp: evNeonB.cp, neonWFallbackCp: evNeonWFallback.cp, neonWFallbackEng: evalEngine(evNeonWFallback),
            emptyNull: evNeonEmpty === null, emptyPv: evalPv(evNeonEmpty, "white"),
            sfOptPlaying: hasSf19Option(g3),
            sfOptExternal: (data.analysis_engine = "Stockfish 19", hasSf19Option({ white: "Claude", black: "GPT" }))
          }));
        """, {"analysis_engine": None})
        self.assertEqual(got["wCp"], -798)
        self.assertEqual(got["bCp"], -798)
        self.assertEqual(got["runCp"], -700)
        self.assertEqual(got["liveCp"], -700)
        self.assertIn("best Qc1+", got["livePv"])
        self.assertEqual(got["neonBCp"], -120)
        self.assertEqual(got["neonWFallbackCp"], -120)
        self.assertIn("(fallback)", got["neonWFallbackEng"])
        self.assertTrue(got["emptyNull"])
        self.assertEqual(got["emptyPv"], "no eval yet")
        self.assertFalse(got["sfOptPlaying"])
        self.assertTrue(got["sfOptExternal"])

    def test_sf19_mode_uses_external_analyzer_and_preserves_running_result(self):
        got = self.run_js("""
          const g = { id: "g1", status: "finished", result: "1-0", white: "Claude", black: "GPT", termination: "checkmate",
            moves: [{ ply: 1, side: "white", san: "e4" }, { ply: 2, side: "black", san: "e5" }] };
          const sf = evalFor(g, 1, 2, { mode: "sf19" });
          const wFallback = evalFor(g, 1, 2, { mode: "white" });
          const runDone = evalFor(g, 2, 2, { mode: "running" });
          console.log(JSON.stringify({
            sfCp: sf.cp, sfEng: evalEngine(sf),
            wFbCp: wFallback.cp, wFbEng: evalEngine(wFallback),
            runDoneResult: !!runDone.result, runDoneText: evalText(runDone)
          }));
        """, {"analysis_engine": "Stockfish 19", "eval_track": {"g1": {"depth": 16, "cp": [20, 45, 900], "best": ["e4", "e5", "Qh5"]}}})
        self.assertEqual(got["sfCp"], 45)
        self.assertEqual(got["sfEng"], "Stockfish 19 d16")
        self.assertEqual(got["wFbCp"], 45)
        self.assertEqual(got["wFbEng"], "Stockfish 19 d16 (fallback)")
        self.assertTrue(got["runDoneResult"])
        self.assertEqual(got["runDoneText"], "1-0")

    def test_non_stockfish_bottom_orientation_and_manual_flip(self):
        page = viewer.PAGE
        orient_src = page[page.index("function boardHtml("):page.index("function nagHtml(")]
        is_sf_src = page[page.index("function isSf19Name("):page.index("function moveUsesSidePov(")]
        script = (
            "const GLYPH = {k:'k',q:'q',r:'r',b:'b',n:'n',p:'p'};\n"
            "const _mem = {};\n"
            "function store(k, v) { if (v === undefined) return _mem[k] ?? null; _mem[k] = String(v); return null; }\n"
            "var data = { id: 't-orient' };\n"
            + is_sf_src + "\n" + orient_src + "\n"
            """
            const sfWhite = { id: 'g1', white: 'Stockfish 19', black: 'ai_natural_neon (Kotov)' };
            const sfBlack = { id: 'g2', white: 'Leela (Lc0)', black: 'Stockfish 19' };
            const twoAi = { id: 'g3', white: 'Leela (Lc0)', black: 'Maia-2 (Strong)' };
            const def = {
              sfWhite: isBoardFlipped(sfWhite),
              sfBlack: isBoardFlipped(sfBlack),
              twoAi: isBoardFlipped(twoAi),
            };
            const afterFlip = toggleBoardFlip(sfWhite);
            const persisted = isBoardFlipped(sfWhite);
            const afterSecondFlip = toggleBoardFlip(sfWhite);
            const sq = Array.from({length: 8}, () => Array(8).fill(null));
            sq[0][0] = 'r'; sq[7][7] = 'R';
            const whiteBot = boardHtml(sq, null, false);
            const blackBot = boardHtml(sq, null, true);
            console.log(JSON.stringify({
              def, afterFlip, persisted, afterSecondFlip,
              storedAfterFirstReset: _mem['swissBoardFlip'] || null,
              whiteFirstCoord: whiteBot.match(/coord r">(\\d+)/)[1],
              whiteLastCoord: [...whiteBot.matchAll(/coord f">([a-h])/g)].map(m => m[1]).join(''),
              blackFirstCoord: blackBot.match(/coord r">(\\d+)/)[1],
              blackLastCoord: [...blackBot.matchAll(/coord f">([a-h])/g)].map(m => m[1]).join(''),
            }));
            """
        )
        out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        got = json.loads(out.stdout)
        self.assertEqual(got["def"], {"sfWhite": True, "sfBlack": False, "twoAi": False})
        self.assertFalse(got["afterFlip"])
        self.assertFalse(got["persisted"])
        self.assertTrue(got["afterSecondFlip"])
        self.assertEqual(got["whiteFirstCoord"], "8")
        self.assertEqual(got["whiteLastCoord"], "abcdefgh")
        self.assertEqual(got["blackFirstCoord"], "1")
        self.assertEqual(got["blackLastCoord"], "hgfedcba")


class LocalPageTest(unittest.TestCase):
    def test_local_page_is_not_hosted_by_default(self):
        page = viewer.PAGE
        self.assertNotIn("window.AICHESS_HOSTED=true", page)
        self.assertNotIn("window.AICHESS_API_BASE=", page)
        self.assertIn('const API_BASE = window.AICHESS_API_BASE || "";', page)
        self.assertIn("const HOSTED = !!window.AICHESS_HOSTED;", page)
        self.assertIn("<title>AI Chess Swiss</title>", page)
        # the banner exists only when hosted; the publish chip only when not hosted
        self.assertIn("if (HOSTED) {\n  const banner", page)
        self.assertIn("const p = !HOSTED && data ? data.publish : null;", page)


class PhoneNameWrapTest(unittest.TestCase):
    """On a phone a player's name breaks between words only (owner 2026-10-11: "DeepSee / k V4.1 Flash")."""

    def setUp(self):
        self.page = viewer.PAGE
        self.css = self.page[self.page.index("<style>"):self.page.index("</style>")]
        marker = "/* ---- phones: a player's name breaks between words only"
        self.assertEqual(self.css.count(marker), 1)
        self.phone = self.css[self.css.index(marker):]

    def block(self, width):
        start = self.phone.index(f"@media (max-width: {width}px) {{")
        return self.phone[start:self.phone.index("\n}", start)]

    def test_the_phone_rules_are_last_and_only_for_phones(self):
        # nothing after them can win over them, and no rule in them is outside a phone media query
        self.assertEqual(re.findall(r"@media \(max-width: (\d+)px\)", self.phone), ["700", "520"])
        outside = re.sub(r"@media \(max-width: \d+px\) \{.*?\n\}", "", self.phone, flags=re.S)
        self.assertEqual(re.sub(r"/\*.*?\*/", "", outside, flags=re.S).strip(), "")
        self.assertNotIn("body.stream", self.phone)

    def test_names_break_between_words_only(self):
        phone = self.block(700)
        names = ".rc-m .pl, .rc-r .n, .bk-name, .pair .w, .pair .b, .lb-n"
        self.assertIn(names + " { overflow-wrap: break-word; word-break: normal; }", phone)
        self.assertNotIn("anywhere", self.phone)
        # every name column keeps the room of its longest word (except .pbar .name which uses single-line ellipsis)
        self.assertIn(".pbar .name { flex: 1 1 0; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }", phone)
        for row in (".rc-m", ".rc-r", ".bk-p", ".pair", ".lb-r"):
            self.assertRegex(phone, re.escape(row) + r" \{ grid-template-columns: [^}]*minmax\(min-content, 1fr\)")
        self.assertIn(".rc-r { grid-template-columns: 20px minmax(min-content, 1fr) 58px 52px;", self.block(520))
        self.assertIn(".pair { grid-template-columns: minmax(min-content, 1fr) 46px minmax(min-content, 1fr); }", self.block(520))

    def test_the_status_line_sits_under_the_name_and_nothing_overlaps(self):
        phone = self.block(700)
        self.assertIn(".pbar { flex-wrap: wrap;", phone)
        self.assertIn(".pbar .think { order: 1; flex: 0 0 100%; min-width: 0;", phone)
        # a live game keeps the line (the board does not jump on every move), a finished game drops it
        self.assertIn(".pbar.live .think { min-height: 15px; }", phone)
        self.assertIn(".pbar:not(.live) .think:empty { display: none; }", phone)
        self.assertIn('el.classList.toggle("live", live);', self.page)
        # the board label of a round card gets its own line, the bracket's semifinals stack
        self.assertIn(".rc-m .bd { grid-column: 1 / -1; white-space: nowrap; }", phone)
        self.assertIn(".bk-semis { grid-template-columns: minmax(0, 1fr); }", self.block(520))
        # the standings table scrolls inside its card instead of widening the page
        self.assertIn("#standings { overflow-x: auto; }", phone)

    def test_a_word_with_a_hyphen_stays_whole_on_phones_only(self):
        self.assertIn(".nb { white-space: nowrap; }", self.block(700))
        self.assertEqual(self.css.count(".nb {"), 1)
        self.assertIn('function nbw(text) { return esc(text).replace(/[^\\s-]*-\\S*/g, m => `<span class="nb">${m}</span>`); }', self.page)
        self.assertIn('<span class="name" title="${esc(route(name))}">${nbw(name)}${ladderTag(name, game)}</span>', self.page)
        self.assertIn("</span>${nbw(text.slice(2))}`;", self.page)

    def test_wide_screens_keep_their_rules(self):
        wide = self.css[:self.css.index("/* ---- phones: a player's name breaks between words only")]
        self.assertIn(".pbar { display: flex; align-items: center; gap: 10px;", wide)
        self.assertIn(".pbar .name { font-weight: 600; flex: 1; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; line-height: 1.2; }", wide)
        self.assertIn(".pbar .think { font-size: 12px; color: var(--accent); min-width: 88px; text-align: right;", wide)
        self.assertIn(".rc-m { display: grid; grid-template-columns: minmax(76px, 6.4em) minmax(0, 1fr) auto minmax(0, 1fr);", wide)

    def test_the_hosted_page_carries_the_same_rules(self):
        self.assertIn(self.phone, exporter.build_page())


class PublishStatusTest(unittest.TestCase):
    def serve(self, publish=None, raw=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        live = Path(tmp.name)
        state = live / "t1-tournament.json"
        state.write_text(json.dumps({"id": "t1", "games": {}, "updated_epoch_ms": int(time.time() * 1000)}), encoding="utf-8")
        status = live / "t1-publish-status.json"
        if raw is not None:
            status.write_text(raw, encoding="utf-8")
        elif publish is not None:
            status.write_text(json.dumps(publish), encoding="utf-8")

        class H(viewer.Handler):
            pass

        H.state_path, H.live_dir = state, live
        H.analyzer = H.annotator = H.commentator = None
        server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_address[1]}/api/tournament", timeout=5) as res:
            return json.loads(res.read())

    def test_no_status_file_no_publish_field(self):
        self.assertNotIn("publish", self.serve())

    def test_status_file_adds_publish(self):
        pushed = int(time.time() * 1000) - 5000
        state = self.serve({"ok": True, "relay_up": True, "last_state_push_epoch_ms": pushed, "clips_pushed": 12,
                            "error": None, "relay_url": "http://10.0.0.1:8780", "token": "x"})
        pub = state["publish"]
        self.assertTrue(pub["ok"])
        self.assertTrue(pub["relay_up"])
        self.assertEqual(pub["clips_pushed"], 12)
        self.assertEqual(pub["last_state_push_epoch_ms"], pushed)
        self.assertGreaterEqual(pub["push_age_s"], 4)
        self.assertLess(pub["push_age_s"], 60)
        self.assertEqual(pub["url"], "https://marvijo.com/ai-chess")
        # unknown fields (a relay address, a token) never reach the page
        self.assertNotIn("relay_url", pub)
        self.assertNotIn("token", pub)

    def test_unreadable_status_file_reports_offline(self):
        pub = self.serve(raw="{not json")["publish"]
        self.assertFalse(pub["ok"])
        self.assertIn("unreadable", pub["error"])


if __name__ == "__main__":
    unittest.main()
