"""Live web view of an LLM Swiss tournament written by tools/play_llm_swiss.py.

    python tools/llm_tournament_viewer.py --port 8770 [--state out/live/<slug>-tournament.json] [--commentary]
    python tools/llm_tournament_viewer.py --port 8770 --follow out/live/current.json   # forever tournament

Without --state it follows the newest out/live/*-tournament.json. With --follow it serves the state the pointer
file names ({"state_path", "id", "number"}, written by tools/ai_chess_forever.py) and switches to the next
tournament as soon as the pointer changes, without a restart. The page polls
/api/tournament once a second and shows every board of the current round, the Elo
standings and all rounds; click a finished game to replay it with the arrow keys,
click a board header (or Focus) to watch that one board large.

Viewer-only Stockfish work (the AI players never see any of it):
  * Analyzer   - the eval bar and PV line of the shown positions.
  * Annotator  - a second Stockfish process that marks every played move with the
                 standard ?? ? ?! ! symbols, cached in <slug>-annotations.json.
--commentary starts tools/llm_commentary.py (Commentator) and serves its clips.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import aichess_logos  # noqa: E402
import disk_guard  # noqa: E402
TOOLS_DIR = Path(__file__).resolve().parent
LIVE_DIR = ROOT / "out" / "live"
LEARNING_DIR = ROOT / "out" / "lichess-learning"
SAFE_LEARNING_FILE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
VIEWER_VERSION = str(int(Path(__file__).stat().st_mtime))

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Chess Swiss</title>
<style>
:root {
  --bg: #0e1013; --panel: #171a1f; --panel-2: #1e2229; --line: #2a2f38; --text: #eef1f5; --muted: #9aa3af;
  --accent: #5b9dff; --ok: #34c77b; --warn: #f5b942; --bad: #ff5d5d; --sq-light: #eef0f3; --sq-dark: #a9afb9;
  --hl: rgba(91, 157, 255, .42);
  --nag-bad: #f07a7a; --nag-dubious: #e3b155; --nag-good: #63cf92;
}
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--text); font: 15px/1.4 "Segoe UI", system-ui, -apple-system, sans-serif; }
body { min-height: 100vh; overflow-x: hidden; }
header { display: grid; grid-template-columns: minmax(0, 1fr) auto; grid-template-areas: "main links" "climbs climbs" "chips chips"; align-items: center; gap: 5px 14px; padding: 7px 20px; border-bottom: 1px solid var(--line); }
.hdr-main { grid-area: main; display: flex; flex-direction: column; gap: 3px; min-width: 0; }
h1 { font-size: 20px; line-height: 1.2; margin: 0; letter-spacing: .2px; }
.chips { grid-area: chips; display: flex; gap: 6px; flex-wrap: wrap; min-width: 0; }
.climbs { grid-area: climbs; display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 6px; min-width: 0; }
.climbs[hidden] { display: none; }
.climbs a { display: flex; flex-direction: column; min-width: 0; padding: 4px 9px; border: 1px solid var(--line); border-radius: 9px; background: var(--panel-2); color: var(--muted); text-decoration: none; font-size: 11.5px; line-height: 1.35; }
.climbs a[aria-current="page"] { border-color: var(--accent); }
.climbs a.live { border-color: rgba(52, 199, 123, .6); }
.climbs .et-name { display: flex; align-items: center; gap: 5px; min-width: 0; color: var(--text); font-size: 13px; font-weight: 600; }
.climbs .et-wins { margin-left: auto; flex: none; display: inline-flex; align-items: center; gap: 2px; color: #ffd479; font-size: 11.5px; }
.climbs .et-name .et-n { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.climbs .plogo { margin: 0; flex: none; }
.climbs .et-wins svg { width: 11px; height: 11px; }
.climbs .climb-head { grid-column: 1 / -1; color: var(--text); font-size: 12.5px; font-weight: 600; line-height: 1.2; }
.climbs .et-rung { color: var(--text); font-size: 12px; }
.climbs .et-bar { display: block; height: 4px; margin: 3px 0 2px; border-radius: 2px; background: var(--line); overflow: hidden; }
.climbs .et-bar i { display: block; height: 100%; background: var(--ok); }
.climbs a.live .et-when { color: var(--ok); font-weight: 700; }
.chip { background: var(--panel-2); border: 1px solid var(--line); border-radius: 999px; padding: 2px 10px; font-size: 12.5px; color: var(--muted); white-space: nowrap; }
.chip b { color: var(--text); font-weight: 600; }
.chip.live { color: var(--ok); border-color: rgba(52, 199, 123, .45); }
.chip.done { color: var(--warn); border-color: rgba(245, 185, 66, .45); }
.chip.stopped { color: #ff9c9c; border-color: rgba(255, 93, 93, .5); background: rgba(255, 93, 93, .1); }
main { display: grid; grid-template-columns: minmax(0, 1fr) clamp(410px, 25vw, 468px); gap: 14px; padding: 10px 16px 14px; align-items: start; }
.boards { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; min-width: 0; align-items: start; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 12px; min-width: 0; }
/* Fill available column width cleanly while keeping vertical scrolling minimal. */
.boards > .card[data-game] { width: 100%; max-width: none; justify-self: stretch; }
body:not(.stream) .boards > .card[data-game].grid-wide:not(.focused):not(:only-child) {
  --gboard: clamp(295px, min(63%, calc(100vh - var(--chrome-h, 120px) - 240px)), 560px);
  display: grid;
  grid-template-columns: var(--gboard) minmax(200px, 1fr);
  grid-template-areas: "head head" "boardcol infocol" "thinking thinking";
  gap: 4px 12px;
  align-items: start;
}
body:not(.stream) .boards > .card[data-game].grid-wide:not(.focused):not(:only-child) .game-head { grid-area: head; margin-bottom: 4px; }
body:not(.stream) .boards > .card[data-game].grid-wide:not(.focused):not(:only-child) .boardcol { grid-area: boardcol; min-width: 0; }
body:not(.stream) .boards > .card[data-game].grid-wide:not(.focused):not(:only-child) .infocol {
  grid-area: infocol; min-width: 0; display: flex; flex-direction: column;
  align-self: stretch; height: 0; min-height: 100%; overflow-y: auto; overscroll-behavior: contain;
}
body:not(.stream) .boards > .card[data-game].grid-wide:not(.focused):not(:only-child) .infocol > * { flex-shrink: 0; }
body:not(.stream) .boards > .card[data-game].grid-wide:not(.focused):not(:only-child) .infocol .eng-toggle { margin-top: 0; gap: 4px; }
body:not(.stream) .boards > .card[data-game].grid-wide:not(.focused):not(:only-child) .infocol .eng-toggle .et-btn { padding: 2px 8px; font-size: 11.5px; }
body:not(.stream) .boards > .card[data-game].grid-wide:not(.focused):not(:only-child) .infocol .evalline { margin-top: 6px; padding: 5px 8px; font-size: 12px; flex-wrap: wrap; gap: 2px 8px; }
body:not(.stream) .boards > .card[data-game].grid-wide:not(.focused):not(:only-child) .infocol .evalline .score { font-size: 14.5px; min-width: 48px; }
body:not(.stream) .boards > .card[data-game].grid-wide:not(.focused):not(:only-child) .infocol .evalline .eng { white-space: normal; overflow-wrap: break-word; margin-left: auto; text-align: right; }
body:not(.stream) .boards > .card[data-game].grid-wide:not(.focused):not(:only-child) .infocol .comment {
  margin-top: 6px; padding: 7px 9px; font-size: 13px; line-height: 1.35;
  min-height: 44px; max-height: 36%; overflow-y: auto; overscroll-behavior: contain; flex: 0 1 auto;
}
body:not(.stream) .boards > .card[data-game].grid-wide:not(.focused):not(:only-child) .infocol [data-part="result"] { min-height: 0; max-height: none; flex: 0 0 auto; }
body:not(.stream) .boards > .card[data-game].grid-wide:not(.focused):not(:only-child) .infocol .moves {
  margin-top: 6px; padding: 6px 8px; font-size: 12.5px; line-height: 1.5;
  max-height: none; min-height: 54px; flex: 1 1 64px;
}
body:not(.stream) .boards > .card[data-game].grid-wide:not(.focused):not(:only-child) .infocol .nav { margin-top: 6px; gap: 4px; }
body:not(.stream) .boards > .card[data-game].grid-wide:not(.focused):not(:only-child) .infocol .nav button { padding: 3px 8px; font-size: 12px; }
body:not(.stream) .boards > .card[data-game].grid-wide:not(.focused):not(:only-child) > .thinking {
  grid-area: thinking; margin-top: 6px;
}
body:not(.stream) .boards > .card[data-game].grid-wide:not(.focused):not(:only-child) > .thinking .think-body {
  height: var(--grid-think-h, 240px); max-height: 70vh; min-height: 110px;
  font-size: 12px; resize: vertical;
}
@media (min-width: 701px) {
  body:not(.stream) .boards > .card[data-game]:not(.focused):not(:only-child):not(.grid-wide) .boardcol {
    width: 100%; max-width: min(100%, max(340px, calc(100vh - var(--chrome-h, 120px) - 340px))); margin: 0 auto;
  }
  body:not(.stream) .boards > .card[data-game]:not(.focused):not(:only-child):not(.grid-wide) .infocol .eng-toggle { margin-top: 6px; }
  body:not(.stream) .boards > .card[data-game]:not(.focused):not(:only-child):not(.grid-wide) .infocol .evalline { margin-top: 6px; padding: 5px 8px; }
  body:not(.stream) .boards > .card[data-game]:not(.focused):not(:only-child):not(.grid-wide) .infocol .comment {
    margin-top: 6px; padding: 7px 9px; font-size: 13px; min-height: 44px; max-height: 92px; overflow-y: auto; overscroll-behavior: contain;
  }
  body:not(.stream) .boards > .card[data-game]:not(.focused):not(:only-child):not(.grid-wide) .infocol .moves { margin-top: 6px; max-height: 82px; }
  body:not(.stream) .boards > .card[data-game]:not(.focused):not(:only-child):not(.grid-wide) .infocol .nav { margin-top: 6px; }
  body:not(.stream) .boards > .card[data-game]:not(.focused):not(:only-child):not(.grid-wide) .infocol .thinking { margin-top: 6px; }
}
.card h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); margin: 0 0 10px; font-weight: 600; }
.ladder-tag { color: var(--muted); font-weight: 400; white-space: nowrap; }
.ladder-line { display: block; color: var(--muted); font-size: 11px; font-weight: 400; line-height: 1.25; white-space: normal; }
#agents .ag { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 2px 10px; padding: 6px 0; border-top: 1px solid var(--line); }
#agents .ag:first-child { border-top: 0; }
#agents .ag-n { font-weight: 600; min-width: 0; overflow-wrap: anywhere; }
#agents .ag-c { color: var(--muted); font-variant-numeric: tabular-nums; text-align: right; white-space: nowrap; }
#agents .ag-note { grid-column: 1 / -1; color: var(--muted); font-size: 13px; overflow-wrap: anywhere; }
#agents .ag-disk { padding: 0 0 8px; }
#agents .chip.disk { display: inline-block; white-space: normal; color: var(--warn); border-color: rgba(245, 185, 66, .55); background: rgba(245, 185, 66, .08); }
#agents .chip.disk.critical { color: #ff8a80; border-color: rgba(255, 110, 100, .6); background: rgba(255, 110, 100, .09); }
#agents .chip.disk b { color: inherit; }
/* Stream mode (?stream=1 or --stream-layout): exactly one 1920x1080 screen, nothing below the fold.
   The boards of the round side by side (two at most), the side column keeps the standings (with the
   Stockfish depth), the notes and cache card and the bracket; rounds and rules are left out. */
body.stream { height: 100vh; overflow: hidden; }
body.stream header { grid-template-columns: minmax(0, 1fr); grid-template-areas: "main" "chips"; }
body.stream main { height: calc(100vh - var(--chrome-h, 62px)); grid-template-columns: minmax(0, 1fr) 440px; padding: 10px 20px; overflow: hidden; }
body.stream .boards { grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); height: 100%; align-content: start; overflow: hidden; }
body.stream .boards > .card[data-game] { max-width: max(360px, calc(100vh - 600px)); justify-self: center; }
body.stream .boards > .card[data-game]:nth-child(n+3) { display: none; }
body.stream .side { position: static; max-height: none; height: 100%; overflow: hidden; display: flex; flex-direction: column; gap: 14px; }
body.stream .side > .card { flex: 0 0 auto; }
body.stream .side > .card:not(#standingsCard):not(#agentsCard):not(#bracketCard) { display: none; }
body.stream #agentsCard { flex: 0 0 auto; }   /* never clipped: fitStream() shrinks the whole column instead */
body.stream #agents .ag-note { display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
body.stream .ticker { display: none !important; }
body.stream .champ-btn { display: none; }
body.stream .head-right [data-flip-board] { display: none; }
body.stream td .route { display: none; }
body.stream .side > .card, body.stream .boards { transform-origin: top left; }
.game-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; gap: 6px 8px; cursor: pointer; min-width: 0; flex-wrap: wrap; }
.card.focused .game-head { cursor: default; }
.game-head .tag { font-size: 12px; color: var(--muted); min-width: 0; flex: 1 1 140px; white-space: normal; overflow-wrap: anywhere; line-height: 1.25; }
.game-head .tag.ko { color: #ffd479; font-weight: 600; font-size: 12.5px; }
.game-head .head-right { display: flex; gap: 6px; align-items: center; flex: none; }
.result-pill { font-weight: 700; font-size: 13px; padding: 2px 10px; border-radius: 999px; background: var(--panel-2); border: 1px solid var(--line); white-space: nowrap; }
.result-pill.live { color: var(--ok); border-color: rgba(52, 199, 123, .45); }
.result-pill.stopped { color: #ff9c9c; border-color: rgba(255, 93, 93, .5); background: rgba(255, 93, 93, .12); }
.pbar { display: flex; align-items: center; gap: 8px; padding: 6px 10px; border-radius: 10px; background: var(--panel-2); margin: 5px 0; min-width: 0; border: 1px solid transparent; }
.pbar.clickable { cursor: pointer; transition: border-color .15s ease, box-shadow .15s ease, background .15s ease; }
.pbar.clickable:hover { border-color: rgba(91, 157, 255, .45); }
.pbar.clickable.eng-selected { border-color: rgba(91, 157, 255, .75); background: rgba(91, 157, 255, .12); box-shadow: inset 0 0 0 1px rgba(91, 157, 255, .25); }
.pbar.clickable:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
.pbar .dot { width: 14px; height: 14px; border-radius: 50%; flex: none; border: 1px solid #666; }
.pbar .dot.w { background: #fff; } .pbar .dot.b { background: #111; }
.pbar > .plogo { margin: 0 -2px 0 -2px; font-size: 16px; flex: none; }   /* its own flex item: the name wraps beside it, never under it */
.pbar .ladder-tag { white-space: nowrap; flex: none; }
.pbar .name { font-weight: 600; flex: 1 1 auto; min-width: 0; white-space: normal; overflow-wrap: break-word; word-break: normal; line-height: 1.2; }
.pbar .pbar-meta { display: flex; flex-direction: column; align-items: flex-end; justify-content: center; gap: 1px; margin-left: auto; flex: none; text-align: right; }
.pbar .elo { color: var(--muted); font-size: 12.5px; line-height: 1.15; font-variant-numeric: tabular-nums; white-space: nowrap; }
.pbar .elo:empty { display: none; }
.pbar .clock { font: 600 18px/1 ui-monospace, "Cascadia Mono", Consolas, monospace; padding: 4px 8px; border-radius: 6px; background: #0b0d10; min-width: 64px; text-align: center; flex: none; }
.pbar.to-move .clock { background: #fff; color: #000; }
.pbar .think { font-size: 11px; line-height: 1.15; color: var(--accent); min-width: 0; text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
.pbar .think:empty { display: none; }
/* The board and the result card that sits over it once the game is decided (owner 2026-10-26: "after a
   game the winner is shown in the middle of the board"). The box is the size reference for the card. */
.board-box { position: relative; min-width: 0; container-type: inline-size; }
.board { display: grid; grid-template-columns: repeat(8, minmax(0, 1fr)); grid-template-rows: repeat(8, minmax(0, 1fr)); aspect-ratio: 1; width: 100%; border-radius: 6px; overflow: hidden; user-select: none; }
.bwin { position: absolute; inset: 0; z-index: 3; display: flex; flex-direction: column; align-items: center; justify-content: center;
  gap: .18em; padding: 7%; text-align: center; border-radius: 6px; pointer-events: none; overflow: hidden;
  background: radial-gradient(ellipse at center, rgba(10, 12, 15, .9) 0%, rgba(10, 12, 15, .8) 52%, rgba(10, 12, 15, .45) 100%);
  box-shadow: inset 0 0 0 1px rgba(245, 185, 66, .45); }
.bwin[hidden] { display: none; }
.bwin .r { font: 800 clamp(17px, 9.5cqw, 62px)/1 ui-monospace, "Cascadia Mono", Consolas, monospace; color: #ffd479; letter-spacing: .01em; }
.bwin .n { display: flex; align-items: center; justify-content: center; gap: .25em; flex-wrap: wrap; font-weight: 700; font-size: clamp(11px, 4.6cqw, 30px); line-height: 1.15; color: var(--text); overflow-wrap: anywhere; }
.bwin .n .plogo { width: 1.1em; height: 1.1em; }
.bwin .why { font-size: clamp(9px, 3cqw, 19px); line-height: 1.2; color: var(--muted); overflow-wrap: anywhere; }
.bwin .k { font-size: clamp(9px, 2.9cqw, 18px); text-transform: uppercase; letter-spacing: .14em; color: #ffd479; font-weight: 700; }
.bwin.draw .r { color: var(--text); }
.sq { position: relative; display: flex; align-items: center; justify-content: center; container-type: size; min-width: 0; min-height: 0; overflow: hidden; }
.sq.l { background: var(--sq-light); } .sq.d { background: var(--sq-dark); }
.sq.hl::after { content: ""; position: absolute; inset: 0; background: var(--hl); }
.sq.sq-selected::after { content: ""; position: absolute; inset: 0; background: rgba(52, 199, 123, .42); z-index: 1; pointer-events: none; }
.sq.sq-legal::before { content: ""; position: absolute; width: 28%; height: 28%; border-radius: 50%; background: rgba(18, 22, 28, .44); z-index: 2; pointer-events: none; }
.sq.sq-legal-cap::before { content: ""; position: absolute; width: 82%; height: 82%; border-radius: 50%; border: 4px solid rgba(18, 22, 28, .46); background: transparent; box-sizing: border-box; z-index: 2; pointer-events: none; }
.board.human-interactive .sq.sq-from, .board.human-interactive .sq.sq-legal, .board.human-interactive .sq.sq-legal-cap { cursor: pointer; }
.board.human-interactive, .board.human-interactive .sq, .board.human-interactive .pc { user-select: none; -webkit-user-select: none; -webkit-user-drag: none; touch-action: none; }
.sq.sq-dragging .pc { opacity: .3; }
.drag-ghost { position: fixed; z-index: 9999; pointer-events: none; transform: translate(-50%, -50%); font-size: 44px; line-height: 1; font-family: "Segoe UI Symbol", "DejaVu Sans", sans-serif; filter: drop-shadow(0 4px 10px rgba(0, 0, 0, .55)); }
.drag-ghost.w { color: #fff; text-shadow: 0 0 2px #000, 1px 1px 0 #000, -1px -1px 0 #000; }
.drag-ghost.b { color: #111; }
.pc { font-size: 80cqh; line-height: 1; position: relative; z-index: 1; font-family: "Segoe UI Symbol", "DejaVu Sans", sans-serif; }
.pc.w { color: #fff; text-shadow: 0 0 1px #000, 0 0 1px #000, 0 0 2px #000, 1px 1px 0 #000, -1px -1px 0 #000, 1px -1px 0 #000, -1px 1px 0 #000; }
.pc.b { color: #111; }
.coord { position: absolute; font-size: 10px; color: #555; z-index: 2; }
.coord.f { right: 3px; bottom: 1px; } .coord.r { left: 3px; top: 1px; }
.board-wrap { display: grid; grid-template-columns: 16px minmax(0, 1fr); gap: 8px; align-items: stretch; }
.board-wrap.no-eval { grid-template-columns: minmax(0, 1fr); }
.evalbar { position: relative; border-radius: 5px; overflow: hidden; background: #111; border: 1px solid var(--line); }
.evalbar .white { position: absolute; left: 0; right: 0; bottom: 0; height: 50%; background: #f2f2f2; transition: height .6s ease; }
.evalbar.flipped .white { bottom: auto; top: 0; }
.evalbar .mid { position: absolute; left: 0; right: 0; top: 50%; height: 1px; background: rgba(255, 85, 85, .7); }
/* No number for this position yet: the bar shows a hatched "no reading" band, never a made up 50% middle
   (owner 2026-10-26: "the analysis bar goes to the centre randomly"). */
.evalbar.unknown { background: repeating-linear-gradient(45deg, #15181d 0 5px, #1e232b 5px 10px); }
.evalbar.unknown .white, .evalbar.unknown .mid { display: none; }
/* Game over: the bar is the result (full for the winner, half for a draw), not an engine score. */
.evalbar.done { border-color: rgba(245, 185, 66, .65); }
.evalbar.done .mid { background: rgba(245, 185, 66, .5); }
.evalline { margin-top: 8px; padding: 7px 10px; border-radius: 10px; background: #12161c; border: 1px solid var(--line); font-size: 13px; color: var(--muted); display: flex; gap: 10px; align-items: baseline; min-width: 0; }
.evalline .score { font: 700 16px/1 ui-monospace, "Cascadia Mono", Consolas, monospace; color: var(--text); min-width: 58px; }
.evalline .pv { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; flex: 1; }
.evalline .eng { white-space: nowrap; }
.evalline.result { border-color: rgba(245, 185, 66, .5); background: rgba(245, 185, 66, .07); }
.evalline.result .score { color: #ffd479; }
.evalline.result .pv { color: var(--text); }
.evalline.hold .score { opacity: .6; }   /* the score of the position before: the new one is on its way */
.eng-toggle { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; margin-top: 8px; min-width: 0; }
.eng-toggle[hidden] { display: none; }
.eng-toggle .et-btn { background: var(--panel-2); color: var(--muted); border: 1px solid var(--line); border-radius: 999px;
  padding: 3px 10px; font: 600 12px/1.35 "Segoe UI", system-ui, sans-serif; cursor: pointer; max-width: 100%; min-width: 0;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; transition: border-color .15s ease, color .15s ease, background .15s ease; }
.eng-toggle .et-btn:hover { color: var(--text); border-color: rgba(91, 157, 255, .5); }
.eng-toggle .et-btn.on { color: var(--accent); background: rgba(91, 157, 255, .14); border-color: rgba(91, 157, 255, .6); }
.eng-toggle .et-btn:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
.card.focused .infocol .eng-toggle { margin-top: 6px; }
body.stream .eng-toggle { margin-top: 4px; gap: 4px; }
body.stream .eng-toggle .et-btn { padding: 2px 8px; font-size: 11px; }
.chip.btn { cursor: pointer; user-select: none; } .chip.btn.on { color: var(--accent); border-color: rgba(91, 157, 255, .5); }
.chip.btn.gesture { color: var(--warn); border-color: rgba(245, 185, 66, .45); }
.comment { margin-top: 10px; padding: 9px 11px; background: var(--panel-2); border-radius: 10px; font-size: 14px; min-height: 58px; overflow-wrap: anywhere; }
.comment .who { color: var(--muted); font-size: 12px; margin-bottom: 2px; }
.caption { margin: 6px 0 0; padding: 6px 10px; border-radius: 10px 10px 10px 2px; background: rgba(91, 157, 255, .13); border: 1px solid rgba(91, 157, 255, .35); font-size: 12.5px; line-height: 1.4; color: var(--text); overflow-wrap: anywhere; }
.card.on-air { border-color: rgba(91, 157, 255, .65); box-shadow: 0 0 0 1px rgba(91, 157, 255, .35); transition: border-color .3s ease, box-shadow .3s ease; }
.air-tag { font-size: 11.5px; font-weight: 600; color: var(--accent); background: rgba(91, 157, 255, .13); border: 1px solid rgba(91, 157, 255, .4); border-radius: 999px; padding: 2px 8px; white-space: nowrap; }
.caption::before { content: "Commentary: "; color: var(--accent); font-weight: 600; }
.caption .cap-on { display: inline-block; margin-right: 6px; padding: 0 7px; border-radius: 999px; background: rgba(91, 157, 255, .22); color: #cfe0ff;
  font: 600 11.5px/1.6 ui-monospace, "Cascadia Mono", Consolas, monospace; white-space: nowrap; }
.moves { position: relative; margin-top: 8px; padding: 6px 9px; border-radius: 10px; background: #12161c; border: 1px solid var(--line); font: 13px/1.65 ui-monospace, "Cascadia Mono", Consolas, monospace; color: var(--muted); max-height: 110px; overflow-y: auto; overscroll-behavior: contain; word-break: break-word; }
.moves .mv { cursor: pointer; border-radius: 4px; padding: 0 2px; }
.moves .mv:hover { color: var(--text); }
.moves .cur { color: var(--text); background: rgba(91, 157, 255, .25); }
.moves .bad { color: var(--bad); }
.moves .num { color: #6b7380; }
.nag { font-weight: 700; margin-left: 1px; }
.nag.blunder, .nag.mistake { color: var(--nag-bad); }
.nag.dubious { color: var(--nag-dubious); }
.nag.good { color: var(--nag-good); }
.nav { display: flex; gap: 6px; margin-top: 8px; align-items: center; flex-wrap: wrap; }
.nav button, .linkbtn { background: var(--panel-2); color: var(--text); border: 1px solid var(--line); border-radius: 8px; padding: 4px 10px; cursor: pointer; font: inherit; font-size: 13px; white-space: nowrap; }
.nav button:hover, .linkbtn:hover { border-color: var(--accent); }
.linkbtn.small { padding: 2px 9px; font-size: 12px; }
.nav .ply { color: var(--muted); font-size: 12px; margin-left: auto; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th { text-align: left; color: var(--muted); font-size: 12px; font-weight: 600; padding: 5px 5px; border-bottom: 1px solid var(--line); white-space: nowrap; }
td { padding: 6px 5px; border-bottom: 1px solid var(--line); white-space: nowrap; font-size: 14px; }
#standings { overflow-x: auto; }
td.player { font-weight: 600; white-space: normal; }
td .route { display: block; color: var(--muted); font-size: 11px; font-weight: 400; }
.num { text-align: right; }
.up { color: var(--ok); } .down { color: var(--bad); }
.rank1 td { background: rgba(245, 185, 66, .08); }
.side { display: grid; gap: 18px; min-width: 0; }
.round { margin-bottom: 10px; }
.round-title { display: flex; justify-content: space-between; font-size: 13px; color: var(--muted); margin-bottom: 4px; }
.pair { display: grid; grid-template-columns: minmax(0, 1fr) 62px minmax(0, 1fr); gap: 6px; align-items: center; padding: 5px 8px; border-radius: 8px; cursor: pointer; font-size: 14px; }
.pair:hover { background: var(--panel-2); }
.pair.sel { background: rgba(91, 157, 255, .16); }
.pair .w { text-align: right; min-width: 0; white-space: normal; overflow-wrap: anywhere; line-height: 1.2; }
.pair .b { min-width: 0; white-space: normal; overflow-wrap: anywhere; line-height: 1.2; }
.pair .r { text-align: center; font-weight: 700; }
.pair .r.live { color: var(--ok); font-size: 12px; }
.pair .r.stopped { color: #ff9c9c; font-size: 12px; }
.pair .why { grid-column: 1 / -1; color: var(--muted); font-size: 11.5px; text-align: center; margin-top: -2px; }
.bye { font-size: 12.5px; color: var(--muted); padding: 2px 8px; }
.empty { color: var(--muted); padding: 30px; text-align: center; }
.rules { color: var(--muted); font-size: 13px; line-height: 1.55; margin: 0; padding-left: 18px; }
/* Thinking: what the model streams while it decides (collapsible, per card). */
.thinking { margin-top: 8px; border-radius: 10px; background: #12161c; border: 1px solid var(--line); min-width: 0; display: flex; flex-direction: column; }
.think-head { display: flex; align-items: center; gap: 8px; width: 100%; min-width: 0; padding: 6px 10px; background: none; border: 0; border-radius: 10px; color: var(--muted); font: inherit; font-size: 12.5px; text-align: left; cursor: pointer; }
.think-head:hover { color: var(--text); }
.think-head:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
.think-head .chev { flex: none; width: 0; height: 0; border-left: 5px solid currentColor; border-top: 4px solid transparent; border-bottom: 4px solid transparent; transition: transform .15s ease; }
.thinking.open .think-head .chev { transform: rotate(90deg); }
.think-head .label { flex: 1 1 auto; min-width: 0; white-space: normal; overflow-wrap: anywhere; line-height: 1.25; font-weight: 600; }
.think-head .meta { flex: none; display: flex; align-items: center; gap: 6px; font-size: 11.5px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.think-head .meta .live { color: var(--ok); }
.think-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--ok); animation: think-pulse 1.4s ease-in-out infinite; }
@keyframes think-pulse { 0%, 100% { opacity: .25; transform: scale(.8); } 50% { opacity: 1; transform: scale(1); } }
@media (prefers-reduced-motion: reduce) { .think-dot, .hosted-banner.retrying .dot { animation: none; } }
/* Owner 2026-10-27: the panel must be resizable so a long chain of thought can be read in full. */
.think-body { border-top: 1px solid var(--line); padding: 6px 10px 8px; height: 240px; max-height: 70vh; min-height: 60px; overflow-y: auto; resize: vertical;
  font: 11.5px/1.5 ui-monospace, "Cascadia Mono", Consolas, monospace; color: #8a93a0; white-space: pre-wrap; overflow-wrap: anywhere; word-break: break-word; }
.think-body[hidden] { display: none; }
.think-body .think-note { font-family: "Segoe UI", system-ui, sans-serif; font-style: italic; color: var(--muted); white-space: normal; }
.think-body .think-clip { display: block; font-family: "Segoe UI", system-ui, sans-serif; font-size: 11px; color: #6b7380; margin-bottom: 4px; white-space: normal; }
/* Focus mode: one board, as large as the viewport allows, with its info column beside it. */
body.focus-mode main { grid-template-columns: minmax(0, 1fr); }
body.focus-mode .side { display: none; }
body.focus-mode .boards { display: block; }
.boards > .card.focused { max-width: none; display: grid; gap: 4px 20px; align-items: start;
  --fboard: max(360px, min(calc(100vh - 255px - var(--hdr-extra, 0px)), calc(100vw - 440px)));
  grid-template-columns: minmax(260px, 1fr) 12px var(--fboard); grid-template-areas: "head head head" "infocol split boardcol"; }
.card.focused .game-head { grid-area: head; }
.card.focused .boardcol { grid-area: boardcol; min-width: 0; }
.card.focused .infocol { grid-area: infocol; min-width: 0; display: flex; flex-direction: column; height: max(calc(var(--fboard) + 84px), 480px); }
.card.focused .infocol .evalline { margin-top: 6px; }
.card.focused .infocol > * { flex-shrink: 0; }   /* only the move list and the thinking panel give up height */
.card.focused .moves { max-height: none; flex: 1 1 0; min-height: 140px; font-size: 14px; }
/* The thinking panel keeps the larger share of the column, so a long chain of thought can be read
   without hunting for the scrollbar (owner 2026-10-27: "i want more space for thinking"). */
.card.focused .infocol > .thinking { flex: 1.6 1 0; min-height: 60px; overflow: hidden; }
.card.focused .think-body { max-height: none; font-size: 12px; flex: 1 1 auto; min-height: 0; height: auto; resize: none; }
/* The handle between the left analysis panel and the board (wide screens, never the stream: it has
   one fixed 1920x1080 geometry). Drag left for a bigger board, right for a wider panel. */
.vsplit { display: none; position: relative; grid-area: split; align-self: stretch; cursor: col-resize; touch-action: none; border-radius: 8px; }
.vsplit::before { content: ""; position: absolute; left: 50%; top: 4px; bottom: 4px; width: 3px; margin-left: -1.5px; border-radius: 2px; background: rgba(255, 255, 255, .12); }
.vsplit:hover::before, .vsplit:focus-visible::before, .card.resizing .vsplit::before { background: rgba(91, 157, 255, .7); }
.vsplit:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
.card.resizing { user-select: none; cursor: col-resize; }
.card.focused .vsplit { display: block; }
@media (min-width: 901px) and (max-width: 1100px), (min-width: 1200px) {
  body:not(.stream) .boards > .card[data-game]:only-child:not(.focused) {
    max-width: none; justify-self: stretch; display: grid; gap: 4px 16px; align-items: start;
    --fboard: max(360px, min(calc(100vh - 255px - var(--hdr-extra, 0px)), calc(100vw - 420px)));
    grid-template-columns: minmax(220px, 1fr) 12px var(--fboard);
    grid-template-areas: "head head head" "infocol split boardcol";
  }
  body:not(.stream) .boards > .card[data-game]:only-child:not(.focused) .game-head { grid-area: head; }
  body:not(.stream) .boards > .card[data-game]:only-child:not(.focused) .boardcol { grid-area: boardcol; min-width: 0; }
  body:not(.stream) .boards > .card[data-game]:only-child:not(.focused) .vsplit { display: block; }
  body:not(.stream) .boards > .card[data-game]:only-child:not(.focused) .infocol {
    grid-area: infocol; min-width: 0; display: flex; flex-direction: column;
    height: max(calc(var(--fboard) + 84px), 440px);
  }
  body:not(.stream) .boards > .card[data-game]:only-child:not(.focused) .infocol > * { flex-shrink: 0; }
  body:not(.stream) .boards > .card[data-game]:only-child:not(.focused) .moves { max-height: none; flex: 1 1 0; min-height: 110px; font-size: 13.5px; }
  body:not(.stream) .boards > .card[data-game]:only-child:not(.focused) .infocol > .thinking { flex: 1.5 1 0; min-height: 60px; overflow: hidden; }
  body:not(.stream) .boards > .card[data-game]:only-child:not(.focused) .think-body { max-height: none; font-size: 12px; flex: 1 1 auto; min-height: 0; height: auto; resize: none; }
}
@media (min-width: 1200px) {
  body:not(.stream) .boards > .card[data-game]:only-child:not(.focused) {
    --fboard: max(360px, min(calc(100vh - 255px - var(--hdr-extra, 0px)), calc(100vw - 880px)));
  }
}
@media (max-height: 820px) {
  .card.focused .moves, body:not(.stream) .boards > .card[data-game]:only-child .moves { min-height: 56px; }
  .card.focused .infocol, body:not(.stream) .boards > .card[data-game]:only-child .infocol { height: calc(var(--fboard) + 84px); overflow-y: auto; overscroll-behavior: contain; }
  .card.focused .infocol .comment, body:not(.stream) .boards > .card[data-game]:only-child .infocol .comment { min-height: 0; margin-top: 6px; padding: 6px 10px; font-size: 13px; }
  .card.focused .infocol [data-part="result"] .who { display: inline; margin-right: 8px; }
  .card.focused .lb-r { padding-top: 2px; padding-bottom: 2px; }
}
.card.switch-in { animation: switch-in .45s ease both; }
@keyframes switch-in { from { opacity: .2; transform: translateY(8px); } to { opacity: 1; transform: none; } }
/* Auto-focus strip: the other live boards beside the focused one (the camera moves between them). */
.lstrip { display: none; }
.card.focused .lstrip.on { display: block; flex: none; margin-bottom: 6px; padding: 7px 9px; border-radius: 10px; background: #12161c; border: 1px solid var(--line); min-width: 0; }
.ls-title { display: flex; justify-content: space-between; align-items: baseline; gap: 2px 10px; flex-wrap: wrap; font-size: 11px; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); font-weight: 600; }
.ls-title .n { text-transform: none; letter-spacing: 0; font-weight: 400; }
.ls-bar { height: 3px; border-radius: 2px; background: rgba(255, 255, 255, .1); overflow: hidden; margin-top: 5px; }
.ls-bar i { display: block; height: 100%; background: linear-gradient(90deg, var(--accent), #f5b942); transition: width .5s linear; }
.ls-grid:not(:empty) { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 6px; margin-top: 7px; }
.ls-g { display: grid; grid-template-columns: 80px minmax(0, 1fr); gap: 8px; align-items: center; padding: 4px; border-radius: 8px; background: var(--panel-2); border: 1px solid var(--line); cursor: pointer; min-width: 0; }
.ls-g:hover { border-color: var(--accent); }
.ls-g.air { border-color: rgba(91, 157, 255, .65); }
.board.ls-b { width: 80px; border-radius: 4px; }
.ls-b .coord { display: none; }
.ls-t { min-width: 0; display: flex; flex-direction: column; font-size: 12px; line-height: 1.2; }
.ls-n { font-weight: 600; overflow-wrap: anywhere; }
.ls-v { color: var(--muted); font-size: 10.5px; }
.ls-m { color: var(--ok); font-size: 11px; margin-top: 2px; }
.ls-g.air .ls-m { color: var(--accent); }
/* Stream + auto-focus: the big board, its info column with the strip, and the side column (standings with
   the Stockfish depth, notes and cache, bracket) together on one 1920x1080 screen. */
body.stream.focus-mode main { grid-template-columns: minmax(0, 1fr) 440px; }
body.stream.focus-mode .side { display: flex; }
body.stream .boards > .card.focused { max-width: none; --fboard: max(340px, min(calc(100vh - var(--chrome-h, 62px) - 262px), calc(100vw - 934px)));
  grid-template-columns: var(--fboard) minmax(0, 1fr); grid-template-areas: "head head" "boardcol infocol"; }
body.stream .card.focused .infocol { height: max(calc(var(--fboard) + 64px), 460px); }
body.stream .card.focused .vsplit { display: none; }
body.stream .card.focused .lb-side, body.stream .card.focused .lb-under { display: none; }
/* ---- round robin + knockouts ---------------------------------------------------------------- */
.chip.stage { color: var(--ok); border-color: rgba(52, 199, 123, .45); }
.chip.stage.ko { color: #ffd479; border-color: rgba(245, 185, 66, .6); background: rgba(245, 185, 66, .09); font-weight: 600; }
.chip.stage.champ b { color: #ffd479; }
.chip .ico { display: inline-block; width: 14px; height: 14px; vertical-align: -2px; margin-right: 5px; }
.arma-band { flex: 1 0 100%; order: 3; display: flex; align-items: center; gap: 4px 10px; flex-wrap: wrap; padding: 5px 10px; border-radius: 8px;
  background: linear-gradient(90deg, rgba(255, 93, 93, .2), rgba(245, 185, 66, .1)); border: 1px solid rgba(255, 93, 93, .5); font-size: 12px; color: var(--text); }
.arma-band b { color: #ff8a7a; letter-spacing: .14em; font-size: 12.5px; }
.arma-band .odds { font-weight: 600; }
.arma-band .clk { color: var(--muted); }
.pair .lbl { grid-column: 1 / -1; text-align: center; font-size: 11.5px; color: #ffd479; font-weight: 600; }
.pair .lbl .a { color: #ff8a7a; letter-spacing: .08em; margin-left: 4px; }
.side > .card { order: 2; }
.side > #bracketCard { order: 1; }
.side.ko-first > #bracketCard { order: 0; }
.side > #standingsCard { order: 0; }
.side.ko-first > #standingsCard { order: 1; }
.side > #engineLeaderboardCard { order: 0; }
.side.ko-first > #engineLeaderboardCard { order: 1; }
#engineLeaderboardCard .elb-wrap { overflow-x: auto; max-width: 100%; }
#engineLeaderboardCard table { width: 100%; border-collapse: collapse; font-size: 13px; }
#engineLeaderboardCard th, #engineLeaderboardCard td { padding: 5px 5px; border-bottom: 1px solid var(--line); text-align: left; }
#engineLeaderboardCard th { color: var(--muted); font-weight: 600; font-size: 11.5px; white-space: nowrap; }
#engineLeaderboardCard td.num, #engineLeaderboardCard th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
#engineLeaderboardCard td.elb-depth { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; font-size: 12px; }
#engineLeaderboardCard td.elb-pts { font-weight: 600; font-size: 12px; }
#engineLeaderboardCard td.elb-model { font-weight: 600; min-width: 0; }
#engineLeaderboardCard td.elb-model .elb-name { display: inline-flex; align-items: center; gap: 5px; min-width: 0; }
#engineLeaderboardCard td.elb-model .plogo { margin: 0; flex: none; }
#engineLeaderboardCard td.elb-model a { color: inherit; text-decoration: none; }
#engineLeaderboardCard tr.elb-row[data-climb] { cursor: pointer; }
#engineLeaderboardCard tr.elb-row[data-climb]:hover { background: rgba(91, 157, 255, .1); }
#engineLeaderboardCard tr.elb-row[aria-current="page"] { background: rgba(91, 157, 255, .14); }
#engineLeaderboardCard .elb-st { font-size: 11.5px; font-weight: 600; color: var(--muted); white-space: nowrap; }
#engineLeaderboardCard .elb-st.live { color: var(--ok); }
#engineLeaderboardCard .elb-st.won { color: #ffd479; }
#engineLeaderboardCard .elb-st.stopped { color: #ff9c9c; }
.bk-note { font-size: 12px; color: var(--muted); margin: -4px 0 10px; }
.bk-semis { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
.bk-match { background: var(--panel-2); border: 1px solid var(--line); border-radius: 10px; padding: 8px 8px 7px; min-width: 0; }
.bk-match.click { cursor: pointer; } .bk-match.click:hover { border-color: var(--accent); }
.bk-match.live { border-color: rgba(52, 199, 123, .55); }
.bk-match.arma { border-color: rgba(255, 93, 93, .6); box-shadow: inset 0 0 0 1px rgba(255, 93, 93, .18); }
.bk-match.done { border-color: rgba(245, 185, 66, .35); }
.bk-head { display: flex; justify-content: space-between; align-items: baseline; gap: 2px 8px; flex-wrap: wrap; font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; margin-bottom: 4px; }
.bk-head .t { color: var(--text); font-weight: 700; }
.bk-state.live { color: var(--ok); font-weight: 700; }
.bk-state.arma { color: #ff8a7a; font-weight: 700; }
.bk-state.won { color: #ffd479; }
.bk-p { display: grid; grid-template-columns: 20px minmax(0, 1fr) auto; gap: 6px; align-items: center; padding: 4px 4px; border-radius: 7px; font-size: 13.5px; }
.bk-seed { font-size: 11px; color: var(--muted); text-align: center; border: 1px solid var(--line); border-radius: 5px; line-height: 16px; font-variant-numeric: tabular-nums; }
.bk-name { min-width: 0; overflow-wrap: anywhere; line-height: 1.2; font-weight: 600; }
.bk-name.tbd { color: var(--muted); font-weight: 400; font-style: italic; font-size: 12.5px; }
.bk-res { display: flex; gap: 3px; font: 700 12.5px/1 "Segoe UI", system-ui, sans-serif; font-variant-numeric: tabular-nums; }
.bk-res span { min-width: 17px; text-align: center; padding: 3px 3px; border-radius: 4px; background: #12161c; color: var(--muted); }
.bk-res span.a { color: #ff8a7a; box-shadow: inset 0 0 0 1px rgba(255, 93, 93, .45); }
.bk-res span.lv { color: var(--ok); }
.bk-p.win { background: rgba(245, 185, 66, .15); }
.bk-p.win .bk-name { color: #ffd479; }
.bk-p.out { opacity: .5; }
.bk-why { font-size: 11px; color: var(--muted); margin-top: 4px; overflow-wrap: anywhere; }
.bk-join { position: relative; height: 16px; margin: 0 25%; border: 2px solid var(--line); border-top: 0; border-radius: 0 0 9px 9px; }
.bk-join::after { content: ""; position: absolute; left: calc(50% - 1px); top: 100%; height: 10px; border-left: 2px solid var(--line); }
.bk-final { width: min(100%, 300px); margin: 10px auto 0; }
.bk-final.bk-match { border-width: 1px; background: linear-gradient(180deg, rgba(245, 185, 66, .08), var(--panel-2)); }
.bk-champ { display: flex; align-items: center; justify-content: center; gap: 10px; width: min(100%, 300px); margin: 8px auto 0; padding: 8px 10px; border-radius: 10px; border: 1px dashed var(--line); color: var(--muted); font-size: 13px; text-align: center; }
.bk-champ svg { width: 26px; height: 26px; flex: none; }
.bk-champ.won { border: 1px solid rgba(245, 185, 66, .7); background: rgba(245, 185, 66, .14); color: var(--text); }
.bk-champ.won b { color: #ffd479; font-size: 16px; overflow-wrap: anywhere; }
.bk-third { margin-top: 10px; }
.bk-third .bk-match { opacity: .92; }
/* Champion moment: full-screen celebration over the boards. */
.champ-overlay { position: fixed; inset: 0; z-index: 50; display: flex; align-items: center; justify-content: center; padding: 24px 16px; overflow-y: auto;
  background: radial-gradient(ellipse at 50% 32%, rgba(245, 185, 66, .2), rgba(14, 16, 19, .93) 62%); backdrop-filter: blur(3px); }
.champ-overlay[hidden] { display: none; }
.champ-overlay canvas { position: fixed; inset: 0; width: 100%; height: 100%; pointer-events: none; z-index: 1; transition: opacity 1.2s ease; }
.champ-card { position: relative; z-index: 2; text-align: center; width: min(940px, 100%); margin: auto; padding: clamp(20px, 4vh, 40px) clamp(16px, 3vw, 36px) clamp(18px, 3vh, 30px); border-radius: 22px;
  background: rgba(23, 26, 31, .88); border: 1px solid rgba(245, 185, 66, .5); box-shadow: 0 30px 90px rgba(0, 0, 0, .6), inset 0 0 0 1px rgba(245, 185, 66, .14); }
.champ-crown { width: clamp(84px, 13vh, 150px); height: auto; display: block; margin: 0 auto 6px; filter: drop-shadow(0 8px 26px rgba(245, 185, 66, .55)); }
.champ-kicker { text-transform: uppercase; letter-spacing: .32em; color: #ffd479; font-weight: 700; font-size: clamp(12px, 1.7vh, 18px); }
.champ-name { font-size: clamp(30px, min(7.5vh, 10.5vw), 88px); font-weight: 800; line-height: 1.05; margin: 10px 0 4px; overflow-wrap: anywhere;
  background: linear-gradient(180deg, #fff6d2 0%, #f5b942 62%, #c98a1a 100%); -webkit-background-clip: text; background-clip: text; color: transparent; }
.champ-sub { font-size: clamp(18px, 2.7vh, 30px); font-weight: 600; }
.champ-seed { color: var(--muted); font-size: clamp(13px, 1.7vh, 16px); margin-top: 4px; }
.podium { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: clamp(14px, 2.6vh, 26px) 0 12px; }
.podium > div { background: var(--panel-2); border: 1px solid var(--line); border-radius: 12px; padding: 10px 14px; min-width: 0; }
.podium .lbl { font-size: 12px; text-transform: uppercase; letter-spacing: .12em; color: var(--muted); }
.podium .nm { font-size: clamp(17px, 2.3vh, 22px); font-weight: 700; overflow-wrap: anywhere; }
.podium .silver .lbl { color: #cfd6df; } .podium .bronze .lbl { color: #d9a26b; }
.champ-line { color: var(--muted); font-size: clamp(13px, 1.8vh, 16px); margin: 0 0 16px; overflow-wrap: anywhere; }
.champ-btn { font: inherit; font-size: 15px; padding: 9px 22px; border-radius: 999px; background: #f5b942; color: #15120a; border: 0; font-weight: 700; cursor: pointer; }
.champ-btn:hover { background: #ffd479; }
.champ-count { margin: 4px auto 14px; width: min(360px, 90%); font-size: 14px; color: #f5d78a; font-variant-numeric: tabular-nums; }
.champ-count-bar { display: block; height: 4px; margin-top: 6px; border-radius: 99px; background: rgba(245, 185, 66, .22); overflow: hidden; }
.champ-count-bar b { display: block; height: 100%; width: 100%; background: #f5b942; transition: width .25s linear; }
.champ-overlay.play .champ-crown { animation: crown-drop 1s cubic-bezier(.2, 1.45, .4, 1) .15s both; }
.champ-overlay.play .champ-kicker { animation: rise .6s ease .6s both; }
.champ-overlay.play .champ-name { animation: name-in .9s cubic-bezier(.2, 1.3, .4, 1) .85s both; }
.champ-overlay.play .champ-sub, .champ-overlay.play .champ-seed { animation: rise .6s ease 1.4s both; }
.champ-overlay.play .podium > div { animation: rise .6s ease both; }
.champ-overlay.play .podium > div:nth-child(1) { animation-delay: 1.8s; } .champ-overlay.play .podium > div:nth-child(2) { animation-delay: 2s; }
.champ-overlay.play .champ-line, .champ-overlay.play .champ-btn { animation: rise .6s ease 2.3s both; }
.champ-overlay.play .champ-card { animation: card-in .6s ease both; }
@keyframes crown-drop { from { opacity: 0; transform: translateY(-80px) rotate(-14deg) scale(.6); } to { opacity: 1; transform: none; } }
@keyframes name-in { from { opacity: 0; transform: scale(.6); letter-spacing: .2em; } to { opacity: 1; transform: none; } }
@keyframes rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes card-in { from { opacity: 0; transform: scale(.94); } to { opacity: 1; transform: none; } }
/* Waiting screen: no game is live. One card across the boards area with what is next, a countdown and the
   winners so far; the stream shows it alone (the finished boards are hidden there). */
.wait { grid-column: 1 / -1; display: flex; flex-direction: column; align-items: center; gap: clamp(12px, 2.2vh, 24px); text-align: center;
  padding: clamp(16px, 3vh, 34px) clamp(14px, 3vw, 40px); background: radial-gradient(ellipse at 50% 0%, rgba(91, 157, 255, .14), var(--panel) 64%); }
.wt-up { width: 100%; min-width: 0; }
.wt-kicker { text-transform: uppercase; letter-spacing: .3em; color: var(--accent); font-weight: 700; font-size: 13px; }
.wt-next { font-size: clamp(22px, 3.4vw, 40px); font-weight: 800; line-height: 1.12; margin-top: 4px; overflow-wrap: break-word; }
.wt-detail { color: var(--muted); font-size: 14px; }
.wt-lbl { color: var(--muted); font-size: 15px; margin-top: 8px; }
.wt-time { font-size: clamp(54px, 11vw, 120px); font-weight: 800; line-height: 1.05; font-variant-numeric: tabular-nums; letter-spacing: .02em; }
.wt-time.txt { font-size: clamp(28px, 6vw, 60px); color: var(--ok); letter-spacing: 0; }
.wt-bar { width: min(520px, 100%); height: 6px; margin: 10px auto 0; border-radius: 99px; background: rgba(91, 157, 255, .18); overflow: hidden; }
.wt-bar i { display: block; height: 100%; background: var(--accent); transition: width .5s linear; }
.wt-note { color: var(--muted); font-size: 14px; max-width: 660px; margin: 10px auto 0; }
.wt-win { width: min(860px, 100%); min-width: 0; padding: 12px 16px; border-radius: 14px; background: rgba(245, 185, 66, .08); border: 1px solid rgba(245, 185, 66, .5); }
.wt-wt { display: flex; align-items: center; justify-content: center; gap: 8px; text-transform: uppercase; letter-spacing: .14em; color: #ffd479; font-weight: 700; font-size: 13px; }
.wt-wt svg { width: 28px; height: auto; flex: none; }
.wt-rows { display: grid; gap: 6px; margin-top: 8px; }
.wt-row { font-size: clamp(15px, 2vw, 20px); overflow-wrap: break-word; }
.wt-row b { color: #ffd479; font-weight: 700; }
.wt-row .v { color: var(--muted); font-size: .8em; margin: 0 .4em; }
.wt-row .tag { display: block; color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .1em; }
.wt-champ { font-size: clamp(26px, 5vw, 54px); font-weight: 800; line-height: 1.1; margin-top: 6px; overflow-wrap: break-word;
  background: linear-gradient(180deg, #fff6d2 0%, #f5b942 62%, #c98a1a 100%); -webkit-background-clip: text; background-clip: text; color: transparent; }
.wt-lead { color: var(--muted); font-size: 14px; margin-top: 8px; overflow-wrap: break-word; }
.wt-lead b { color: var(--text); }
.wt-follow { color: var(--muted); font-size: 15px; }
body.stream.waiting .boards { display: flex; }
body.stream.waiting .boards > .card[data-game] { display: none; }
body.stream .wait { flex: 1 1 auto; min-width: 0; height: 100%; justify-content: center; gap: 40px; }
body.stream .wt-kicker { font-size: 20px; } body.stream .wt-next { font-size: 64px; } body.stream .wt-detail { font-size: 22px; }
body.stream .wt-lbl { font-size: 26px; margin-top: 18px; } body.stream .wt-time { font-size: 230px; } body.stream .wt-time.txt { font-size: 96px; }
body.stream .wt-bar { width: 760px; height: 10px; margin-top: 18px; } body.stream .wt-note { font-size: 21px; max-width: 980px; margin-top: 18px; }
body.stream .wt-win { width: min(1080px, 100%); padding: 22px 28px; } body.stream .wt-wt { font-size: 19px; } body.stream .wt-wt svg { width: 40px; }
body.stream .wt-rows { gap: 10px; margin-top: 14px; } body.stream .wt-row { font-size: 32px; } body.stream .wt-row .tag { font-size: 15px; }
body.stream .wt-champ { font-size: 76px; } body.stream .wt-lead { font-size: 22px; margin-top: 14px; } body.stream .wt-follow { font-size: 22px; }
/* Opening hook: a 6 second title card over the page. */
.intro { position: fixed; inset: 0; z-index: 60; display: flex; flex-direction: column; align-items: center; justify-content: safe center; gap: clamp(12px, 3vh, 30px);
  padding: 24px 16px 44px; overflow: hidden; cursor: pointer; background: radial-gradient(ellipse at 50% 28%, #1c2945 0%, #11151c 48%, #0b0d10 100%);
  animation: intro-out .7s ease 5.3s forwards; }
.intro.leaving { animation: intro-out .35s ease forwards; }
@keyframes intro-out { to { opacity: 0; visibility: hidden; } }
.intro-kicker { letter-spacing: .34em; text-transform: uppercase; color: var(--accent); font-weight: 700; font-size: clamp(12px, 1.7vh, 17px); text-align: center; animation: rise .5s ease .05s both; }
.intro-head { font-size: clamp(38px, min(11.5vh, 12vw), 140px); font-weight: 900; line-height: .98; text-align: center; margin: 0; letter-spacing: -.02em; }
.intro-head span { display: inline-block; white-space: nowrap; }
.intro-head .a { animation: slam .55s cubic-bezier(.2, 1.5, .4, 1) .2s both; }
.intro-head .b { animation: slam .55s cubic-bezier(.2, 1.5, .4, 1) .7s both; background: linear-gradient(180deg, #fff6d2, #f5b942 65%, #c98a1a);
  -webkit-background-clip: text; background-clip: text; color: transparent; filter: drop-shadow(0 4px 22px rgba(245, 185, 66, .35)); }
@keyframes slam { from { opacity: 0; transform: scale(2.2); } to { opacity: 1; transform: none; } }
.intro-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: clamp(8px, 1.2vh, 12px); width: min(1240px, 100%); }
.intro-p { background: rgba(23, 26, 31, .92); border: 1px solid var(--line); border-radius: 12px; padding: clamp(8px, 1.3vh, 13px) 10px; text-align: center; font-weight: 700;
  font-size: clamp(14px, 2.1vh, 22px); line-height: 1.2; overflow-wrap: anywhere; min-width: 0; display: flex; align-items: center; justify-content: center;
  animation: fly .65s cubic-bezier(.2, 1.15, .4, 1) both; animation-delay: calc(1.1s + var(--i) * .11s); }
@keyframes fly { from { opacity: 0; transform: translate(var(--dx), var(--dy)) rotate(var(--r)) scale(.5); } to { opacity: 1; transform: none; } }
.intro-fmt { display: flex; flex-wrap: wrap; gap: 8px 10px; justify-content: center; align-items: center; font-size: clamp(14px, 2.3vh, 24px); font-weight: 600; max-width: 100%; }
.intro-fmt span { padding: 6px 14px; border-radius: 999px; border: 1px solid var(--line); background: var(--panel-2); animation: rise .45s ease both; animation-delay: calc(2.6s + var(--i) * .32s); }
.intro-fmt .arr { border: 0; background: none; padding: 0; color: var(--muted); }
.intro-fmt .ko { border-color: rgba(245, 185, 66, .6); color: #ffd479; }
.intro-fmt .arma { border-color: rgba(255, 93, 93, .6); color: #ff8a7a; }
.intro-skip { position: absolute; bottom: 14px; right: 18px; font-size: 13px; color: var(--muted); }
.intro-bar { position: absolute; left: 0; bottom: 0; height: 4px; background: linear-gradient(90deg, var(--accent), #f5b942); animation: intro-bar 6s linear both; }
@keyframes intro-bar { from { width: 0; } to { width: 100%; } }
@media (prefers-reduced-motion: reduce) {
  .intro *, .champ-overlay * { animation-duration: .01s !important; animation-delay: 0s !important; }
}
@media (max-width: 700px) { .intro-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
/* The road to the final reads across the top of the page, above the boards, and only once
   (owner 2026-10-27: "road to the final must be on top, and remove the top duplicate panel"). */
.topbracket { display: none; padding: 8px 20px 0; }
body:not(.stream) .topbracket:not([hidden]) { display: block; }
@media (max-width: 1279px) { .topbracket { display: none !important; } }
.topbracket .card { padding: 9px 12px 10px; }
.topbracket .mb-grid { grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 8px; }
.mb-title { display: flex; justify-content: space-between; align-items: baseline; gap: 2px 10px; flex-wrap: wrap; font-size: 11px; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); font-weight: 600; margin-bottom: 4px; }
.mb-title .mb-note { text-transform: none; letter-spacing: 0; font-weight: 400; }
.mb-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(100px, 1fr)); gap: 6px; }
@media (max-width: 1599px) { .mb-m.third { display: none; } }
.mb-m { background: var(--panel-2); border: 1px solid var(--line); border-radius: 9px; padding: 5px 6px; min-width: 0; }
.mb-m.click { cursor: pointer; } .mb-m.click:hover { border-color: var(--accent); }
.mb-m.live { border-color: rgba(52, 199, 123, .55); }
.mb-m.arma { border-color: rgba(255, 93, 93, .65); }
.mb-m.done { border-color: rgba(245, 185, 66, .35); }
.mb-m.here { box-shadow: 0 0 0 2px rgba(91, 157, 255, .55); }
.mb-h { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0 6px; font-size: 10.5px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); margin-bottom: 2px; line-height: 1.3; }
.mb-h .t { color: var(--text); font-weight: 700; }
.mb-h .live { color: var(--ok); font-weight: 700; } .mb-h .arma { color: #ff8a7a; font-weight: 700; } .mb-h .won { color: #ffd479; }
.mb-p { display: grid; grid-template-columns: 18px minmax(0, 1fr); gap: 5px; align-items: center; padding: 2px 2px; border-radius: 6px; font-size: 12.5px; }
.mb-p .bk-seed { font-size: 10.5px; line-height: 15px; }
.mb-n { min-width: 0; overflow-wrap: anywhere; line-height: 1.2; font-weight: 600; }
.mb-n.tbd, .mb-champ .tbd { color: var(--muted); font-weight: 400; font-style: italic; font-size: 12px; }
.mb-p.win { background: rgba(245, 185, 66, .15); } .mb-p.win .mb-n { color: #ffd479; }
.mb-p.out { opacity: .5; }
.mb-champ { display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; gap: 1px; border-style: dashed; }
.mb-champ svg { width: 24px; height: 22px; }
.mb-champ.won { border: 1px solid rgba(245, 185, 66, .7); background: rgba(245, 185, 66, .14); }
.mb-champ.won b { color: #ffd479; font-size: 13.5px; overflow-wrap: anywhere; line-height: 1.2; }
/* Compact leaderboard in focus mode (always visible): a third column on wide screens, under the board elsewhere. */
.lb { display: none; background: #12161c; border: 1px solid var(--line); border-radius: 10px; padding: 7px 8px; min-width: 0; }
.card.focused .lb-under:not(:empty) { display: block; margin-top: 8px; }
@media (min-width: 1280px) {
  .boards > .card.focused { --fboard: max(380px, min(calc(100vh - 250px - var(--hdr-extra, 0px)), calc(100vw - 720px)));
    grid-template-columns: minmax(280px, 1fr) 12px var(--fboard) clamp(240px, 18vw, 300px); grid-template-areas: "head head head head" "infocol split boardcol lbcol"; }
  .card.focused .vsplit { display: block; }
  body.stream .boards > .card.focused { grid-template-columns: var(--fboard) minmax(0, 1fr); grid-template-areas: "head head" "boardcol infocol"; }
  body.stream .card.focused .vsplit { display: none; }
  .card.focused .lb-under:not(:empty) { display: none; }
  .card.focused .lb-side:not(:empty) { display: flex; flex-direction: column; grid-area: lbcol; height: max(calc(var(--fboard) + 84px), 480px); }
  .card.focused .lb-side .lb-list { flex: 1 1 auto; min-height: 0; overflow-y: auto; overscroll-behavior: contain; }
}
.lb-title { display: flex; justify-content: space-between; align-items: baseline; gap: 2px 8px; flex-wrap: wrap; font-size: 11px; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); font-weight: 600; margin-bottom: 3px; }
.lb-title .n { text-transform: none; letter-spacing: 0; font-weight: 400; }
.lb-r { display: grid; grid-template-columns: 20px minmax(0, 1fr) 30px 46px; gap: 4px; align-items: center; padding: 3px 4px; border-radius: 6px; font-size: 12.5px; font-variant-numeric: tabular-nums; }
.lb-r.lb-head { color: var(--muted); font-size: 10.5px; text-transform: uppercase; letter-spacing: .05em; padding-top: 0; padding-bottom: 1px; }
.lb-k { color: var(--muted); text-align: center; font-size: 11.5px; }
.lb-n { display: flex; flex-direction: column; gap: 1px; min-width: 0; overflow-wrap: anywhere; line-height: 1.2; font-weight: 600; }
.lb-name-row { display: block; min-width: 0; }
.lb-n .ladder-line { font-size: 10.5px; line-height: 1.2; }
.lb-n .sd { display: inline-block; font-size: 10px; color: #ffd479; border: 1px solid rgba(245, 185, 66, .5); border-radius: 4px; padding: 0 3px; margin-left: 4px; font-weight: 700; line-height: 1.3; white-space: nowrap; }
.lb-n .cr { display: inline-block; width: 13px; height: 12px; margin-left: 4px; vertical-align: -1px; }
.lb-p { text-align: right; font-weight: 700; }
.lb-e { text-align: right; line-height: 1.1; font-size: 12px; }
.lb-e i { display: block; font-style: normal; font-size: 10.5px; }
.lb-r.zone { background: rgba(245, 185, 66, .06); }
.lb-r.me { background: rgba(91, 157, 255, .22); box-shadow: inset 3px 0 0 var(--accent); }
.lb-r .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; border: 1px solid #777; margin-right: 5px; vertical-align: 0; }
.lb-r .dot.w { background: #fff; } .lb-r .dot.b { background: #111; }
.lb-cut { display: flex; align-items: center; gap: 6px; margin: 3px 0; font-size: 10px; color: #ffd479; text-transform: uppercase; letter-spacing: .06em; white-space: nowrap; }
@media (min-width: 1700px) and (min-height: 900px) {
  .lb-r { font-size: 14px; padding: 4px 5px; grid-template-columns: 22px minmax(0, 1fr) 34px 50px; } .lb-e { font-size: 13px; } .lb-e i { font-size: 11.5px; }
  .lb-title { font-size: 12px; }
}
.lb-cut::before, .lb-cut::after { content: ""; flex: 1; border-top: 1px dashed rgba(245, 185, 66, .55); }
@media (max-width: 1100px) { main { grid-template-columns: 1fr; } }
/* Standings on every view (owner 2026-10-06): the side column stays on screen while the boards scroll;
   where the full table is not on screen (one column, or focus without the leaderboard column) a
   standings strip rides in the sticky header. */
@media (min-width: 1101px) {
  .side { position: sticky; top: 12px; max-height: calc(100vh - var(--chrome-h, 120px) - 24px); overflow-y: auto; overscroll-behavior: contain; scrollbar-width: thin; }
}
.ticker { display: none; position: sticky; top: 0; z-index: 30; background: var(--bg); border-bottom: 1px solid var(--line); padding: 6px 22px;
  flex-wrap: wrap; align-items: baseline; gap: 3px 12px; font-size: 12.5px; font-variant-numeric: tabular-nums; }
.ticker .tk-h { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .08em; font-weight: 600; }
.ticker .tk { white-space: nowrap; }
.ticker .tk i { font-style: normal; color: var(--muted); margin-right: 3px; }
.ticker .tk b { color: var(--text); margin-left: 4px; }
.ticker .tk.zone b { color: #ffd479; }
.ticker .tk.me { color: #cfe0ff; }
@media (max-width: 1100px) { .ticker:not(:empty) { display: flex; } }
@media (max-width: 1279px) { body.focus-mode .ticker:not(:empty) { display: flex; } }
@media (max-width: 520px) { .ticker { padding: 6px 16px; } }
/* ---- time-lapse tour ribbon: shown while the page visits every board (the recorder speeds this span up) ---- */
.lapse { position: fixed; left: 50%; bottom: 18px; transform: translateX(-50%); z-index: 45; display: flex; align-items: center; gap: 12px;
  padding: 8px 18px; border-radius: 999px; background: rgba(14, 16, 19, .94); border: 1px solid rgba(245, 185, 66, .75);
  box-shadow: 0 0 26px rgba(245, 185, 66, .25); font-size: 16px; font-weight: 700; letter-spacing: .06em; color: #ffd479; white-space: nowrap; max-width: calc(100vw - 24px); }
.lapse[hidden] { display: none; }
.lapse .ff { font-size: 22px; line-height: 1; letter-spacing: -.12em; animation: lapse-run 1s linear infinite; }
@keyframes lapse-run { 0% { opacity: .35; } 50% { opacity: 1; } 100% { opacity: .35; } }
.lapse .of { font-weight: 600; color: var(--text); letter-spacing: 0; }
.lapse .names { font-weight: 600; color: var(--muted); letter-spacing: 0; overflow: hidden; text-overflow: ellipsis; max-width: 38vw; }
.lapse .bar { width: 90px; height: 5px; border-radius: 3px; background: rgba(255, 255, 255, .14); overflow: hidden; flex: none; }
.lapse .bar i { display: block; height: 100%; background: linear-gradient(90deg, var(--accent), #f5b942); }
@media (max-width: 700px) { .lapse { font-size: 13px; gap: 8px; padding: 6px 12px; } .lapse .names { display: none; } .lapse .bar { width: 50px; } }
@media (prefers-reduced-motion: reduce) { .lapse .ff { animation: none; } }
/* ---- round preview and round results: a full-screen card at the start and end of every round ---- */
.rcard { position: fixed; inset: 0; z-index: 58; display: flex; flex-direction: column; align-items: center; justify-content: safe center; gap: clamp(10px, 2.2vh, 24px);
  padding: clamp(16px, 4vh, 48px) clamp(16px, 4vw, 64px); overflow-y: auto; cursor: pointer;
  background: radial-gradient(ellipse at 50% 0%, rgba(91, 157, 255, .2), transparent 60%), radial-gradient(ellipse at 50% 100%, rgba(245, 185, 66, .14), transparent 55%), rgba(10, 12, 15, .97); }
.rcard.leaving { animation: intro-out .35s ease forwards; }
.rc-kicker { letter-spacing: .32em; text-transform: uppercase; color: var(--accent); font-weight: 700; font-size: clamp(12px, 1.7vh, 17px); text-align: center; animation: rise .5s ease both; }
.rc-head { margin: 0; text-align: center; font-weight: 900; line-height: .95; letter-spacing: -.02em; font-size: clamp(44px, min(11vh, 11vw), 132px); }
.rc-head span { display: inline-block; animation: slam .55s cubic-bezier(.2, 1.5, .4, 1) .15s both; }
.rc-head .of { font-size: .38em; font-weight: 700; color: var(--muted); letter-spacing: 0; margin-left: .3em; animation-delay: .45s; }
.rc-head .gold { background: linear-gradient(180deg, #fff6d2, #f5b942 65%, #c98a1a); -webkit-background-clip: text; background-clip: text; color: transparent; }
.rc-sub { font-size: clamp(14px, 2.2vh, 22px); color: var(--muted); text-align: center; animation: rise .5s ease .6s both; }
.rc-sub b { color: #ffd479; }
.rc-body { display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); gap: clamp(14px, 2.4vw, 36px); width: min(1500px, 100%); align-items: start; }
.rc-col h3 { margin: 0 0 8px; font-size: clamp(12px, 1.6vh, 15px); text-transform: uppercase; letter-spacing: .14em; color: var(--muted); }
.rc-m { display: grid; grid-template-columns: minmax(76px, 6.4em) minmax(0, 1fr) auto minmax(0, 1fr); align-items: center; gap: 10px; padding: clamp(8px, 1.4vh, 14px) 14px; margin-bottom: 8px;
  border-radius: 12px; background: rgba(23, 26, 31, .94); border: 1px solid var(--line); font-size: clamp(14px, 2.1vh, 22px); font-weight: 650;
  animation: rc-in .5s cubic-bezier(.2, 1.2, .4, 1) both; animation-delay: calc(.8s + var(--i) * .22s); }
@keyframes rc-in { from { opacity: 0; transform: translateX(-40px); } to { opacity: 1; transform: none; } }
.rc-m .bd { white-space: nowrap; color: var(--muted); font-size: .7em; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }
.rc-m .pl { min-width: 0; overflow-wrap: anywhere; line-height: 1.15; }
.rc-m .pl.b { text-align: right; }
.rc-m .pl small { display: block; font-size: .64em; font-weight: 500; color: var(--muted); margin-top: 2px; }
.rc-m .vs { color: var(--muted); font-size: .75em; font-weight: 700; text-align: center; min-width: 46px; }
.rc-m .vs.res { color: var(--text); font-size: .85em; font-variant-numeric: tabular-nums; }
.rc-m .pl.won { color: #ffd479; }
.rc-m .pl.lost { color: var(--muted); font-weight: 500; }
.rc-m .how { grid-column: 2 / -1; font-size: .62em; font-weight: 500; color: var(--muted); text-align: center; margin-top: -4px; }
.rc-m.star { border-color: rgba(245, 185, 66, .75); background: linear-gradient(90deg, rgba(245, 185, 66, .16), rgba(23, 26, 31, .94) 70%); box-shadow: 0 0 28px rgba(245, 185, 66, .18); }
.rc-m .tag { grid-column: 1 / -1; justify-self: start; font-size: .58em; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; color: #1a1205; background: #f5b942; border-radius: 6px; padding: 1px 8px; margin-bottom: -2px; }
.rc-t { border-radius: 12px; background: rgba(23, 26, 31, .94); border: 1px solid var(--line); padding: 6px 10px; animation: rise .5s ease 1s both; }
.rc-r { display: grid; grid-template-columns: 30px minmax(0, 1fr) 76px 74px; gap: 8px; align-items: center; padding: clamp(3px, .6vh, 6px) 6px; border-radius: 8px;
  font-size: clamp(13px, 1.85vh, 19px); font-variant-numeric: tabular-nums; }
.rc-r.head { color: var(--muted); font-size: clamp(10.5px, 1.3vh, 13px); text-transform: uppercase; letter-spacing: .06em; }
.rc-r .k { color: var(--muted); text-align: center; }
.rc-r .n { min-width: 0; overflow-wrap: anywhere; font-weight: 650; line-height: 1.15; }
.rc-r .p { text-align: right; font-weight: 800; }
.rc-r .wdl { text-align: right; color: var(--muted); }
.rc-r.zone { background: rgba(245, 185, 66, .08); }
.rc-r .p .gain { font-size: .7em; color: var(--ok); font-weight: 700; margin-left: 4px; }
.rc-cut { display: flex; align-items: center; gap: 8px; margin: 3px 0; font-size: clamp(10px, 1.3vh, 12.5px); color: #ffd479; text-transform: uppercase; letter-spacing: .06em; white-space: nowrap; }
.rc-cut::before, .rc-cut::after { content: ""; flex: 1; border-top: 1px dashed rgba(245, 185, 66, .55); }
.rc-next { font-size: clamp(14px, 2.1vh, 21px); text-align: center; animation: rise .5s ease 1.8s both; }
.rc-next b { color: #ffd479; }
.rc-skip { position: absolute; bottom: 14px; right: 18px; font-size: 13px; color: var(--muted); }
.rc-bar { position: absolute; left: 0; bottom: 0; height: 4px; background: linear-gradient(90deg, var(--accent), #f5b942); animation: intro-bar var(--dur, 12s) linear both; }
@media (max-width: 900px) { .rc-body { grid-template-columns: minmax(0, 1fr); } .rc-m { grid-template-columns: 44px minmax(0, 1fr) auto minmax(0, 1fr); } .rc-m .bd { white-space: normal; overflow-wrap: anywhere; line-height: 1.15; } }
@media (prefers-reduced-motion: reduce) { .rcard * { animation-duration: .01s !important; animation-delay: 0s !important; } }
@media (max-width: 900px) {
  .boards > .card.focused { grid-template-columns: minmax(0, 1fr); grid-template-areas: "head" "boardcol" "infocol"; }
  .card.focused .vsplit { display: none; }
  .card.focused .infocol { height: auto; }
  .card.focused .moves { flex: none; max-height: 240px; min-height: 0; }
}
/* ---- hosted page (marvijo.com/ai-chess): one slim line that says how fresh the data is ---- */
.hosted-banner { display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: 4px 8px; padding: 3px 16px; border-bottom: 1px solid var(--line);
  background: var(--panel); color: var(--muted); font-size: 12px; line-height: 1.3; text-align: center; overflow-wrap: anywhere; }
.hosted-banner .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); flex: none; }
.hosted-banner .msg { min-width: 0; }
.hosted-banner.live { color: var(--text); }
.hosted-banner.live .dot { background: var(--ok); box-shadow: 0 0 0 3px rgba(52, 199, 123, .18); }
.hosted-banner.off { color: #ffd479; }
.hosted-banner.off .dot { background: var(--warn); }
.hosted-banner.retrying { background: rgba(245, 185, 66, .12); border-bottom-color: rgba(245, 185, 66, .45); color: #ffd479; }
.hosted-banner.retrying .dot { background: var(--warn); box-shadow: 0 0 0 3px rgba(245, 185, 66, .24); animation: think-pulse 1.4s ease-in-out infinite; }
.hosted-banner.retrying b { color: #ffe5a8; }
.hosted-banner.stopped { background: rgba(255, 93, 93, .12); border-bottom-color: rgba(255, 93, 93, .45); color: #ff9c9c; }
.hosted-banner.stopped .dot { background: var(--bad); box-shadow: 0 0 0 3px rgba(255, 93, 93, .22); }
.hosted-banner.stopped b { color: #ffd2d2; }
.hosted-banner.final { color: var(--text); }
.hosted-banner.final .dot { background: #f5b942; }
.hosted-banner.final b { color: #ffd479; }
.hosted-banner .hear { margin-left: 8px; padding: 2px 10px; border-radius: 999px; border: 1px solid rgba(245, 185, 66, .6); color: #ffd479; font-weight: 600; cursor: pointer; }
/* ---- interactive human player banner & promotion picker ---- */
.human-bar { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; margin: 6px 0; padding: 7px 10px; border-radius: 10px; background: #141b26; border: 1px solid rgba(91, 157, 255, .35); font-size: 13px; color: var(--text); }
.human-bar[hidden] { display: none; }
.human-bar.your-turn { border-color: rgba(52, 199, 123, .75); background: rgba(52, 199, 123, .12); }
.human-bar.sending { border-color: rgba(245, 185, 66, .65); background: rgba(245, 185, 66, .1); }
.human-bar.err { border-color: rgba(255, 93, 93, .75); background: rgba(255, 93, 93, .12); }
.human-bar .hb-msg { font-weight: 600; flex: 1 1 180px; min-width: 0; }
.human-bar .hb-err { color: #ff8e8e; font-size: 12px; font-weight: 600; flex-basis: 100%; }
.human-bar .hb-acts { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.human-bar .seat-input { background: #0e1116; color: var(--text); border: 1px solid var(--line); border-radius: 7px; padding: 3px 8px; font: inherit; font-size: 12px; width: 150px; }
.linkbtn.danger { border-color: rgba(255, 93, 93, .6); color: #ff8e8e; }
.linkbtn.danger:hover { border-color: var(--bad); background: rgba(255, 93, 93, .16); }
.promo-pick { position: absolute; inset: 0; z-index: 4; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px; background: rgba(10, 12, 15, .84); border-radius: 6px; padding: 12px; }
.promo-pick[hidden] { display: none; }
.promo-pick .pp-title { font-size: 13px; font-weight: 700; color: var(--text); }
.promo-pick .pp-btns { display: flex; gap: 8px; flex-wrap: wrap; justify-content: center; }
.promo-pick .pp-btn { display: flex; flex-direction: column; align-items: center; gap: 3px; min-width: 62px; padding: 8px 10px; border-radius: 10px; background: var(--panel-2); color: var(--text); border: 1px solid rgba(91, 157, 255, .55); cursor: pointer; font: inherit; font-size: 12px; font-weight: 600; }
.promo-pick .pp-btn:hover { background: rgba(91, 157, 255, .2); border-color: var(--accent); }
.promo-pick .pp-glyph { font-size: 28px; line-height: 1; font-family: "Segoe UI Symbol", "DejaVu Sans", sans-serif; }
/* ---- local page: is this tournament published to the hosted page? ---- */
a.chip.pub { text-decoration: none; }
.chip.pub.live { color: var(--ok); border-color: rgba(52, 199, 123, .45); }
.chip.pub.off { color: var(--warn); border-color: rgba(245, 185, 66, .45); }
/* ---- maker logos, livestream link, earlier tournaments, what each AI has learnt ---- */
.pn-wrap { display: inline; }
.pl1 { white-space: nowrap; }
.plogo { display: inline-block; width: 1.05em; height: 1.05em; vertical-align: -.17em; margin-right: .36em; flex: none; color: var(--text); border-radius: 3px; overflow: hidden; }
.hdr-links { grid-area: links; display: flex; gap: 6px; flex-wrap: wrap; align-items: center; justify-content: flex-end; justify-self: end; min-width: 0; }
.hdr-links [hidden], .extras[hidden], .archive-bar[hidden] { display: none !important; }
a.chip, button.chip { text-decoration: none; font: inherit; font-size: 12.5px; cursor: pointer; }
.hdr-links .chip { display: inline-flex; align-items: center; gap: 6px; color: var(--text); }
.hdr-links .chip:hover, .hdr-links .chip:focus-within { border-color: var(--accent); }
.chip.yt svg { width: 18px; height: 13px; flex: none; }
.chip.tsel { padding-right: 5px; }
.chip.tsel span { color: var(--muted); }
.chip.tsel select { background: transparent; color: var(--text); border: 0; outline: 0; font: inherit; font-size: 12.5px; max-width: 240px; cursor: pointer; }
@media (max-width: 1460px) and (min-width: 701px) {
  .hdr-links { max-width: 460px; }
  .chip.tsel select { max-width: 190px; }
}
@media (max-width: 1050px) and (min-width: 701px) {
  .hdr-links { max-width: 340px; }
  .chip.tsel select { max-width: 160px; }
}
.chip.tsel select option { background: var(--panel); color: var(--text); }
.archive-bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: 6px 12px; padding: 7px 16px; border-bottom: 1px solid rgba(245, 185, 66, .4);
  background: rgba(245, 185, 66, .09); color: #ffd479; font-size: 13.5px; line-height: 1.35; text-align: center; overflow-wrap: anywhere; }
.archive-bar b { color: var(--text); }
.extras { padding: 0 22px 22px; }
.learnt > summary { cursor: pointer; font-size: 13px; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); font-weight: 600; }
.learnt[open] > summary { margin-bottom: 10px; }
.learnt-intro { color: var(--muted); font-size: 13px; margin: 0 0 10px; }
.learnt-intro a, .lm-foot a { color: var(--accent); }
.lm { border-top: 1px solid var(--line); }
.lm > summary { display: flex; align-items: center; gap: 4px 10px; flex-wrap: wrap; padding: 10px 2px; cursor: pointer; font-weight: 600; list-style: none; }
.lm > summary::-webkit-details-marker { display: none; }
.lm > summary::before { content: ""; width: 6px; height: 6px; border-right: 2px solid var(--muted); border-bottom: 2px solid var(--muted); transform: rotate(-45deg); transition: transform .15s; flex: none; margin: 0 6px 0 2px; }
.lm[open] > summary::before { transform: rotate(45deg); }
.lm > summary .nm { min-width: 0; overflow-wrap: anywhere; }
.lm > summary .meta { color: var(--muted); font-weight: 400; font-size: 12.5px; margin-left: auto; }
.lm-body { padding: 0 4px 14px 22px; font-size: 13.5px; line-height: 1.5; overflow-wrap: anywhere; max-width: 1100px; }
.lm-body h3 { font-size: 12.5px; text-transform: uppercase; letter-spacing: .06em; color: #ffd479; margin: 14px 0 6px; }
.lm-body h3:first-child { margin-top: 2px; }
.lm-body ul { margin: 0 0 6px; padding-left: 18px; }
.lm-body li { margin: 3px 0; }
.lm-body p { margin: 6px 0; }
.lm-body code { background: var(--panel-2); border-radius: 4px; padding: 0 4px; font-size: .92em; }
.lm-foot { color: var(--muted); font-size: 12.5px; margin-top: 8px; }
.narrow { display: none; }   /* short wording for phones; .wide is the full wording everywhere else */
body.no-think .thinking { display: none; }
body.archive .pbar .think:empty { display: none; }   /* a finished game has no thinking timer: the name gets that room */
body.stream .hdr-links, body.stream .extras, body.stream .archive-bar { display: none !important; }
body.stream #lichessLearningLink { display: none !important; }
@media (max-width: 520px) {
  .extras { padding: 0 16px 16px; } .hdr-links { margin-left: 0; } .chip.tsel select { max-width: 200px; } .lm-body { padding-left: 8px; }
}
@media (max-width: 520px) {
  main { padding: 12px 16px; } header { padding: 12px 16px; }
  .boards { grid-template-columns: minmax(0, 1fr); }
  .boards > .card[data-game] { max-width: none; }
  .pbar .think { min-width: 0; }
  td, th { padding: 6px 4px; font-size: 13px; }
}
/* ---- phones: a short top (owner 2026-10-11: "the top takes too much space"). The title, then ONE row of
   chips and ONE row of links; a row wider than the screen scrolls sideways instead of stacking, and it
   runs to the screen edge so a cut chip shows there is more. The standings strip is one row too. ---- */
@media (max-width: 700px) {
  header { display: flex; flex-wrap: wrap; gap: 6px; padding: 8px 12px; }
  .hdr-main { flex: 1 1 100%; min-width: 0; gap: 4px; }
  h1 { flex: 1 1 100%; min-width: 0; font-size: 16px; line-height: 1.25; text-wrap: balance; }
  .climbs { order: 1; flex: 1 1 100%; grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .chips { order: 2; }
  .hdr-links { order: 3; justify-content: flex-start; justify-self: auto; max-width: none; }
  .chips, .hdr-links { flex: none; width: calc(100% + 24px); margin: 0 -12px; padding: 0 12px; gap: 6px; flex-wrap: nowrap;
    overflow-x: auto; overscroll-behavior-x: contain; scrollbar-width: none; }
  .chips::-webkit-scrollbar, .hdr-links::-webkit-scrollbar, .ticker::-webkit-scrollbar { display: none; }
  .chips > *, .hdr-links > *, .ticker > * { flex: none; }
  .chip, a.chip, button.chip, .chip.tsel select { font-size: 12px; }
  .chip { padding: 2px 9px; }
  .hdr-links .chip { padding: 3px 9px; }
  .chip.tsel { padding-right: 4px; } .chip.tsel > span { display: none; } .chip.tsel select { max-width: 150px; }
  .wide { display: none; } .narrow { display: inline; } .chip.yt { text-transform: capitalize; }
  .ticker { flex-wrap: nowrap; overflow-x: auto; overscroll-behavior-x: contain; scrollbar-width: none; padding: 5px 12px; }
  .hosted-banner { padding: 4px 12px; font-size: 12px; flex-wrap: nowrap; } .hosted-banner .hear { margin-left: 2px; white-space: nowrap; }
  main { padding: 10px 12px; }
}
/* ---- phones: a player's name breaks between words only, never inside one (owner 2026-10-11: "DeepSee / k V4.1
   Flash", "Stockfis / h 19"). The name's column is never narrower than its longest word (min-content), so the
   row gives way before a word does. In a board's player bar the status ("thinking 0:07") gets its own line under
   the name; in the round cards the board label gets its own line above the two players; the bracket's two
   semifinals stack; the standings table scrolls sideways inside its card instead of widening the page. ---- */
@media (max-width: 700px) {
  .nb { white-space: nowrap; }
  .rc-m .pl, .rc-r .n, .bk-name, .pair .w, .pair .b, .lb-n { overflow-wrap: break-word; word-break: normal; }
  .bk-p { grid-template-columns: 20px minmax(min-content, 1fr) auto; }
  .pair { grid-template-columns: minmax(min-content, 1fr) 62px minmax(min-content, 1fr); }
  .lb-r { grid-template-columns: 20px minmax(min-content, 1fr) 30px 46px; }
  #standings { overflow-x: auto; }
  .pbar { flex-wrap: wrap; gap: 2px 8px; }
  .pbar .name { flex: 1 1 0; min-width: 0; white-space: normal; overflow-wrap: break-word; word-break: normal; }
  .pbar .pbar-meta { display: contents; }
  .pbar .elo { margin-left: auto; }
  .pbar .ladder-tag { white-space: nowrap; }
  .pbar .think { order: 1; flex: 0 0 100%; min-width: 0; text-align: left; padding-left: 22px; line-height: 15px; display: block; }
  .pbar.live .think { min-height: 15px; }   /* a live game keeps the line, so the board does not jump on every move */
  .pbar:not(.live) .think:empty { display: none; }
  .rc-m { grid-template-columns: minmax(min-content, 1fr) auto minmax(min-content, 1fr); }
  .rc-m .bd { grid-column: 1 / -1; white-space: nowrap; }
  .rc-m .how { grid-column: 1 / -1; margin-top: 0; }
  .rc-r { grid-template-columns: 30px minmax(min-content, 1fr) 76px 74px; }
  .game-head .head-right { flex: 1 1 100%; flex-wrap: wrap; }
  .board-wrap { grid-template-columns: 12px minmax(0, 1fr); gap: 6px; }
  .eng-toggle { gap: 5px; margin-top: 6px; }
  .eng-toggle .et-btn { min-height: 34px; padding: 5px 10px; font-size: 12px; flex: 1 1 auto; }
  .evalline { flex-wrap: wrap; gap: 4px 8px; padding: 6px 8px; font-size: 12px; }
  .evalline .pv { flex: 1 1 100%; order: 2; }
}
@media (max-width: 520px) {
  .pbar .name { font-size: 15px; }
  .pbar .clock { font-size: 16px; min-width: 56px; padding: 4px 6px; }
  .rc-m { gap: 4px 8px; padding: 8px 12px; font-size: 15px; }
  .rc-m .vs { min-width: 28px; }
  .rc-r { grid-template-columns: 20px minmax(min-content, 1fr) 58px 52px; gap: 6px; font-size: 14px; }
  .bk-semis { grid-template-columns: minmax(0, 1fr); }
  .pair { grid-template-columns: minmax(min-content, 1fr) 46px minmax(min-content, 1fr); }
  .eng-toggle .et-btn { min-height: 34px; padding: 4px 8px; font-size: 11.5px; }
  .evalline .score { font-size: 14px; min-width: 48px; }
}
</style>
</head>
<body>
<!--LOGO-SPRITE-->
<header>
  <div class="hdr-main">
    <h1 id="title">AI Chess Swiss</h1>
  </div>
  <div class="hdr-links" id="hdrLinks">
    <a class="chip yt" id="liveLink" href="#" target="_blank" rel="noopener" hidden title="Open the YouTube livestream of this tournament" aria-label="Watch the livestream"><svg viewBox="0 0 24 17" aria-hidden="true"><path fill="#f00" d="M23.5 2.65A3.02 3.02 0 0 0 21.38.5C19.5 0 12 0 12 0S4.5 0 2.62.5A3.02 3.02 0 0 0 .5 2.65C0 4.53 0 8.46 0 8.46s0 3.93.5 5.81a3.02 3.02 0 0 0 2.12 2.14c1.88.5 9.38.5 9.38.5s7.5 0 9.38-.5a3.02 3.02 0 0 0 2.12-2.14c.5-1.88.5-5.81.5-5.81s0-3.93-.5-5.81z"/><path fill="#fff" d="M9.55 12.03V4.89l6.27 3.57z"/></svg><span><span class="wide">Watch the </span>livestream</span></a>
    <label class="chip tsel" id="tourPick" hidden title="Watch an earlier tournament: every game can be replayed move by move"><span>Tournament</span><select id="tourSelect" aria-label="Choose a tournament to watch"></select></label>
    <button type="button" class="chip learn" id="learntBtn" hidden title="Each AI keeps a memory file between games: open it here">What each AI has learnt</button>
    <a class="chip learn-hub" id="lichessLearningLink" href="/ai-chess/learning/" title="Full-career Lichess game analyzer, blunder trainer, and Road to GM">Lichess Learning</a>
  </div>
  <nav class="climbs" id="climbs" hidden aria-label="Engine climbs vs Stockfish 19: tap an engine to watch its newest match"></nav>
  <div class="chips" id="chips"></div>
</header>
<div class="archive-bar" id="archiveBar" hidden role="status"></div>
<div class="ticker" id="ticker" aria-label="Standings"></div>
<section class="topbracket" id="topBracket" hidden aria-label="Road to the final"><div class="card" id="topBracketCard"><div id="bracketTop"></div></div></section>
<main>
  <section class="boards" id="boards"><div class="empty card">Waiting for the tournament to start...</div></section>
  <aside class="side" id="side">
    <div class="card" id="standingsCard"><h2 id="standingsTitle">Standings (Elo)</h2><div id="standings"></div></div>
    <div class="card" id="engineLeaderboardCard" hidden><h2>Engine Leaderboard (vs Stockfish 19)</h2><div id="engineLeaderboard"></div></div>
    <div class="card" id="agentsCard" style="display:none"><h2>Notes and input cache</h2><div id="agents"></div></div>
    <div class="card" id="bracketCard" hidden><h2 id="bracketTitle">Bracket</h2><div id="bracket"></div></div>
    <div class="card"><h2>Rounds</h2><div id="rounds"></div></div>
    <div class="card"><h2>Rules</h2><ul class="rules" id="rules"></ul></div>
  </aside>
</main>
<section class="extras" id="extras" hidden>
  <details class="card learnt" id="learnt"><summary>What each AI has learnt</summary><p class="learnt-intro" id="learntIntro"></p><div id="learntList"></div></details>
</section>
<div class="lapse" id="lapse" hidden role="status" aria-live="off"></div>
<div class="champ-overlay" id="champOverlay" hidden role="dialog" aria-modal="true" aria-labelledby="champName"><canvas id="confetti"></canvas><div class="champ-card" id="champCard"></div></div>
<script>
// Stream mode: ?stream=1, or the server's --stream-layout (it sets window.AICHESS_STREAM before this script).
const STREAM = new URLSearchParams(location.search).get("stream") === "1" || !!window.AICHESS_STREAM;
if (STREAM) document.body.classList.add("stream");
// Hosted mode (marvijo.com/ai-chess): the exporter sets these before this script. The local viewer leaves
// them unset, so every request stays on this server's own /api/... paths. As a safety net, any page served
// under /ai-chess automatically defaults to hosted mode so an un-exported copy never 404s /api/tournament.
const AUTO_HOSTED = /^\/ai-chess(?:\/|$)/.test(location.pathname || "");
const API_BASE = window.AICHESS_API_BASE || (AUTO_HOSTED ? "/api/aichess" : "");
const HOSTED = !!(window.AICHESS_HOSTED || AUTO_HOSTED);
const _lichessLearningLink = document.getElementById("lichessLearningLink");
if (_lichessLearningLink) _lichessLearningLink.href = HOSTED ? "/ai-chess/learning/" : "/learning";
{
  const banner = document.createElement("div");
  banner.id = "hostedBanner";
  banner.className = "hosted-banner wait";
  banner.setAttribute("role", "status");
  banner.style.display = HOSTED ? "" : "none";
  banner.innerHTML = `<span class="dot" aria-hidden="true"></span><span class="msg">Connecting to the tournament...</span>`;
  document.body.insertBefore(banner, document.body.firstChild);
}
const GLYPH = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };
const NAG_CLASS = { "??": "blunder", "?": "mistake", "?!": "dubious", "!": "good" };
const NAG_TITLE = { "??": "Blunder", "?": "Mistake", "?!": "Inaccuracy", "!": "Good move (the only good one)" };
let data = null;
let selected = null;          // game id pinned by a click (replay); null = follow live boards
let replayPly = null;         // ply shown for the selected game (null = last)
let activeGameId = null;      // most recently interacted visible board (fallback target for keyboard nav)
let focusId = null;           // game shown alone and large (#focus=<id>)
const params = new URLSearchParams(location.search);
const PLAY_KEY = "aichess_play_token";
const PLAY_TID_KEY = "aichess_play_tid";
const SEAT_KEY = "aichess_seat_token";
const SEAT_TID_KEY = "aichess_seat_tid";
let playTokenMem = "";
let playTidMem = "";
function setSeatToken(tok, tid) {
  const next = String(tok || "").trim();
  const curTid = String(tid || "").trim();
  if (next.length < 8) return "";
  playTokenMem = next;
  playTidMem = curTid;
  try {
    localStorage.setItem(SEAT_KEY, next);
    localStorage.setItem(SEAT_TID_KEY, curTid);
  } catch (e) { /* ignore */ }
  try {
    sessionStorage.setItem(SEAT_KEY, next);
    sessionStorage.setItem(SEAT_TID_KEY, curTid);
  } catch (e) { /* ignore */ }
  return next;
}
function getOrCreateSeatToken(tid) {
  const curTid = String(tid || "").trim();
  let tok = "";
  let storedTid = "";
  try {
    tok = localStorage.getItem(SEAT_KEY) || "";
    storedTid = localStorage.getItem(SEAT_TID_KEY) || "";
  } catch (e) { /* ignore */ }
  if (!tok) {
    try {
      tok = sessionStorage.getItem(SEAT_KEY) || "";
      storedTid = sessionStorage.getItem(SEAT_TID_KEY) || "";
    } catch (e) { /* ignore */ }
  }
  if (!tok) {
    tok = playTokenMem || "";
    storedTid = playTidMem || "";
  }
  if (tok.length >= 8 && (storedTid === curTid || (!storedTid && curTid))) {
    if (!storedTid && curTid) setSeatToken(tok, curTid);
    return tok;
  }
  let next = "";
  try {
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    next = Array.from(bytes, b => b.toString(16).padStart(2, "0")).join("");
  } catch (e) {
    for (let i = 0; i < 32; i++) next += Math.floor(Math.random() * 16).toString(16);
  }
  return setSeatToken(next, curTid);
}
function getPlayToken() {
  let tok = "";
  let tid = "";
  try {
    tok = sessionStorage.getItem(PLAY_KEY) || "";
    tid = sessionStorage.getItem(PLAY_TID_KEY) || "";
  } catch (e) { /* ignore */ }
  if (!tok) tok = playTokenMem || "";
  if (!tid) tid = playTidMem || "";
  const curTid = data && data.id ? String(data.id) : "";
  if (tok && curTid) {
    if (tid && tid !== curTid) {
      setPlayToken("");
      return "";
    }
    if (!tid) setPlayToken(tok, curTid);
  }
  return tok;
}
function setPlayToken(v, tidOverride) {
  const t = String(v || "").trim();
  const tid = t ? String(tidOverride !== undefined ? tidOverride : (data && data.id ? data.id : "")) : "";
  playTokenMem = t;
  playTidMem = tid;
  try {
    if (t) {
      sessionStorage.setItem(PLAY_KEY, t);
      if (tid) sessionStorage.setItem(PLAY_TID_KEY, tid);
      else sessionStorage.removeItem(PLAY_TID_KEY);
    } else {
      sessionStorage.removeItem(PLAY_KEY);
      sessionStorage.removeItem(PLAY_TID_KEY);
    }
  } catch (e) { /* ignore */ }
}
(function capturePlayToken() {
  const tok = params.get("play");
  if (!tok) return;
  setPlayToken(tok, "");
  params.delete("play");
  const qs = params.toString();
  const clean = location.pathname + (qs ? "?" + qs : "") + location.hash;
  try { history.replaceState(null, "", clean); } catch (e) { /* ignore */ }
})();
function isGameAborted(game) {
  return !!game && (game.status === "aborted" || game.status === "stopped" || !!(data && data.abandoned && game.status !== "finished" && game.status !== "done"));
}
function isGameLive(game) {
  if (!game || (data && data.abandoned)) return false;
  if (game.status === "aborted" || game.status === "stopped") return false;
  return game.status === "live" || game.status === "running";
}
// An earlier tournament picked from the header list (or opened by ?id=): null = the live one. Such a state
// carries "archived": it is loaded once, shown as it ended, with no commentary, no auto-focus and no shows.
let archiveId = params.get("id") || null;
let archiveMissing = false;   // the picked tournament is not in the archive (404)
let tourList = null;          // /api/tournaments: {current, tournaments: [{id, number, title, champion, ...}]}
let liveNumber = null;        // the live tournament's number (for the list's first row)
function isArchive() { return !!(archiveId && data && data.id === archiveId && data.archived); }
function store(key, value) { try { if (value === undefined) return localStorage.getItem(key); localStorage.setItem(key, value); } catch (e) { /* storage blocked */ } return null; }
let analysisOn = store("swissAnalysis") !== "off";
let soundOn = store("swissMoveSound") !== "off";
let commentaryOn = HOSTED ? store("swissCommentary") !== "off" : store("swissCommentary") === "on";   // hosted: on unless the viewer muted it
const replayEval = {};        // "game|ply" -> Stockfish result for replay positions
const liveEvalHold = {};      // game id -> last Stockfish result of that game's live position
let replayFetchAt = 0;
const cards = new Map();      // game id -> persistent card DOM + render keys

// Auto-focus: one live game = that board, large, until it ends; two or more = the camera rotates between
// them (at most FOCUS_MAX_MS per board, at least FOCUS_MIN_MS so it never flickers), switching early to
// the board the commentary talks about or to a fresh check, capture or mistake; no game live = all boards.
// The stream always starts with it on (its Chrome profile may hold an old "off"). A board the viewer picks
// by hand pins the commentator and turns it off. ?dwell=<s>&minDwell=<s> change the limits.
let autoFocus = STREAM || store("swissAutoFocus") !== "off";
let focusPinned = false;      // true = the viewer chose this board (pins the commentator); false = auto-focus put it there
let autoReason = "";          // why auto-focus shows the current board (chip text)
const FOCUS_MAX_MS = Math.max(5, Number(params.get("dwell")) || 45) * 1000;
const FOCUS_MIN_MS = Math.min(FOCUS_MAX_MS, Math.max(1, Number(params.get("minDwell")) || 15) * 1000);
const FOCUS_LINGER_MS = 8000;  // a focused game that just ended stays up this long so its result can be read
const FOCUS_FRESH_MS = 20000;  // a move this recent counts as fresh
let focusSince = 0;           // when auto-focus put the current board up
let focusLiveAt = 0;          // last time the focused game was seen live
let shownAt = {};             // game id -> last time it was the focused board (the rotation visits the longest unseen first)
let moveSeen = {};            // game id -> {n, at}: when this page saw its move count change
const focusLog = window.AICHESS_FOCUS_LOG = [];   // [{t, id, why, live}] every auto switch, for tests and stream checks
const introForced = /(^#|[#&])intro\b/.test(location.hash);
const champForced = /(^#|[#&])champion\b/.test(location.hash);

let humanUnfocusedByUser = false;
let lastHumanGameId = "";
let lastHumanTid = "";
function readHashSeatKey() {
  const m = location.hash.match(/(?:^#|[#&])key=([^&]+)/);
  if (!m) return "";
  try { return decodeURIComponent(m[1]).trim(); } catch (e) { return ""; }
}
function buildFocusHash(id, seatKey) {
  if (!id) return location.pathname + location.search;
  if (seatKey && !STREAM) return `#focus=${encodeURIComponent(id)}&key=${encodeURIComponent(seatKey)}`;
  return `#focus=${encodeURIComponent(id)}`;
}
function activeLiveHumanGame() {
  if (isArchive() || STREAM || !data || !data.games) return null;
  const list = Object.values(data.games);
  for (let i = 0; i < list.length; i++) {
    const g = list[i];
    if (g && isGameLive(g) && !gameOver(g) && (g.human_side === "white" || g.human_side === "black")) {
      return g;
    }
  }
  return null;
}
function syncHumanGameHash() {
  const curTid = data && data.id ? String(data.id) : "";
  if (curTid !== lastHumanTid) {
    lastHumanTid = curTid;
    lastHumanGameId = "";
    humanUnfocusedByUser = false;
  }
  const hg = activeLiveHumanGame();
  if (!hg) return;
  if (hg.id !== lastHumanGameId) {
    lastHumanGameId = hg.id;
    humanUnfocusedByUser = false;
  }
  const seatMode = hg.human_seat_mode === "token" ? "token" : "auto";
  const tok = seatMode === "auto" ? getOrCreateSeatToken(curTid) : getPlayToken();
  if (!tok) return;
  if (!focusId && !humanUnfocusedByUser) {
    focusId = hg.id;
    focusPinned = true;
    autoFocus = false;
  } else if (focusId && data.games && (!data.games[focusId] || gameOver(data.games[focusId])) && hg.id !== focusId) {
    focusId = hg.id;
    focusPinned = true;
    autoFocus = false;
  }
  if (focusId === hg.id) {
    const targetHash = buildFocusHash(hg.id, tok);
    if (location.hash !== targetHash) {
      try { history.replaceState(null, "", targetHash); } catch (e) { location.hash = targetHash.slice(1); }
    }
  }
}
function readHash() {
  const m = location.hash.match(/focus=([^&]+)/);
  focusId = m ? decodeURIComponent(m[1]) : null;
  const hashKey = readHashSeatKey();
  if (hashKey.length >= 8) {
    const curTid = data && data.id ? String(data.id) : "";
    setSeatToken(hashKey, curTid);
  }
}
readHash();
// The stream has no viewer: a #focus address its browser restored after a restart must never pin one board.
if (STREAM && focusId) { focusId = null; try { history.replaceState(null, "", location.pathname + location.search); } catch (e) { /* ignore */ } }
if (focusId) { focusPinned = true; autoFocus = false; }   // a #focus link is the viewer's own choice
function setAutoFocus(on) {
  autoFocus = on;
  store("swissAutoFocus", on ? "on" : "off");
  if (on) { focusPinned = false; focusSince = Date.now() - FOCUS_MIN_MS; autoTick(); }
  else if (focusId) focusPinned = true;   // stay on this board, now as the viewer's own choice
  render();
}
// opts.auto: auto-focus moved the view (no history entry, commentator not pinned).
function setFocus(id, opts) {
  const auto = !!(opts && opts.auto);
  if (!auto) {
    if (autoFocus && !isArchive()) { autoFocus = false; store("swissAutoFocus", "off"); }   // browsing history keeps the live setting
    focusPinned = !!id;
  }
  if (!id && !auto && activeLiveHumanGame()) humanUnfocusedByUser = true;
  if (id === focusId) { render(); return; }
  focusId = id;
  let seatKey = "";
  if (id && !STREAM && data && data.games && data.games[id]) {
    const g = data.games[id];
    if (isGameLive(g) && !gameOver(g) && (g.human_side === "white" || g.human_side === "black")) {
      const seatMode = g.human_seat_mode === "token" ? "token" : "auto";
      seatKey = seatMode === "auto" ? getOrCreateSeatToken(data.id ? String(data.id) : "") : getPlayToken();
    }
  }
  const url = buildFocusHash(id, seatKey);
  try { if (auto) history.replaceState(null, "", url); else history.pushState(null, "", url); } catch (e) { location.hash = id ? url.slice(1) : ""; }
  if (id) window.scrollTo(0, 0);
  render();
  if (auto && id && cards.has(id)) {
    const el = cards.get(id).el;
    el.classList.remove("switch-in"); void el.offsetWidth; el.classList.add("switch-in");
  }
}
function onHistory() {
  const wanted = new URLSearchParams(location.search).get("id") || null;
  if (wanted !== archiveId) { setArchive(wanted, false); return; }   // back / forward between the live and an earlier tournament
  const before = focusId;
  const prevKey = playTokenMem;
  readHash();
  const keyChanged = playTokenMem !== prevKey;
  if (focusId === before && !keyChanged) return;
  if (autoFocus && !STREAM && focusId !== before) { autoFocus = false; store("swissAutoFocus", "off"); }   // back/forward is a manual choice
  focusPinned = !!focusId;
  render();
}
window.addEventListener("popstate", onHistory);
window.addEventListener("hashchange", onHistory);

// EVAL-BAR-START
function evalText(a) {
  if (!a) return "...";
  if (a.result) return a.text.replace("1/2-1/2", "\u00bd-\u00bd");   // the game's own score: 1-0, 0-1, ½-½
  if (a.over) return "...";                          // decided but no score of its own: never "game over" in the bar
  if (a.mate !== null && a.mate !== undefined) return (a.mate > 0 ? "+M" : "-M") + (a.trackMate ? "" : Math.abs(a.mate));
  if (a.cp === null || a.cp === undefined) return "...";
  return (a.cp > 0 ? "+" : "") + (a.cp / 100).toFixed(2);
}
// The share of the bar that is White's: a number, or null for "no reading". Never 50 out of ignorance: a
// made up middle reads as an even game, and the owner sees it as the bar jumping to the centre (2026-10-26).
function whiteShare(a) {
  if (!a) return null;
  if (a.result) return a.draw ? 50 : (a.side === "w" ? 100 : 0);   // a finished game: the winner's colour
  if (a.over) return null;
  if (a.mate !== null && a.mate !== undefined) return a.mate > 0 ? 100 : 0;
  if (a.cp === null || a.cp === undefined) return null;
  return 100 / (1 + Math.exp(-a.cp / 250));
}
// A real engine number for this position (not "this position is decided", not an engine error, not a result).
function hasScore(a) {
  return !!a && !a.over && !a.error && !a.result && (typeof a.cp === "number" || typeof a.mate === "number");
}
// A finished game's score, from the state: {s: 1|0.5|0, text, side: "w"|"b"|null}. null while it is not decided.
function gameScore(game) {
  const r = String((game && game.result) || "");
  if (r === "1-0") return { s: 1, text: "1-0", side: "w" };
  if (r === "0-1") return { s: 0, text: "0-1", side: "b" };
  if (r === "1/2-1/2") return { s: 0.5, text: "1/2-1/2", side: null };
  return null;
}
function gameOver(game) {
  if (!game) return false;
  if (isGameAborted(game)) return true;
  return (game.status === "finished" || game.status === "done") && !!gameScore(game);
}
function winnerOf(game) {
  const sc = gameScore(game);
  return sc && sc.side ? String(game[sc.side === "w" ? "white" : "black"] || "") : "";
}
// The bar of a finished game says who won: full for the winner, half for a draw, with the game's own score.
// An engine score of the final position would sit in the middle (a mate position has no number at all).
function resultEval(game) {
  const sc = gameScore(game);
  if (!sc) return null;
  return { result: true, draw: sc.s === 0.5, side: sc.side, text: sc.text, winner: winnerOf(game),
    why: String(game.termination || "") };
}
let analyzeOff = false;       // /api/analyze said {"enabled": false}: no replay analysis (hosted page)
// data.eval_track[game] = {depth, cp: [White-side score per ply], best: [best move per ply]}: the pusher
// adds it from the viewer's annotations, so the hosted page can show the engine on every position.
function trackEval(game, ply) {
  const t = (data.eval_track || {})[game.id];
  if (!t || !Array.isArray(t.cp)) return undefined;
  const cp = t.cp[ply];
  if (cp === null || cp === undefined) return null;
  const b = Array.isArray(t.best) ? t.best[ply] : null;
  const out = { track: true, engine: data.analysis_engine || data.annotation_engine || "Stockfish", depth: t.depth || 0, best: b || "" };
  if (Math.abs(cp) >= 10000) { out.mate = cp > 0 ? 1 : -1; out.trackMate = true; } else out.cp = cp;
  return out;
}
function isSf19Name(name) { return /\bstockfish\b/i.test(String(name || "")); }
function sf19SideOf(game) {
  if (!game) return null;
  if (isSf19Name(game.white)) return "white";
  if (isSf19Name(game.black)) return "black";
  return null;
}
function hasExternalAnalyzer() { return !!(data && data.analysis_engine); }
function hasSf19Option(game) { return !!game && hasExternalAnalyzer() && !isSf19Name(game.white) && !isSf19Name(game.black); }
function moveUsesSidePov(comment) {
  const s = String(comment || "");
  return /^\s*Engine:\s/m.test(s)
    || /Win prob \(side to move\):/i.test(s)
    || /^\s*(?:Intuition|Search|Kotov Tree of Analysis|Top MCTS candidate moves|Top Maia-2[^:\r\n]*):/im.test(s);
}
function parseThinkingEval(text, side, engineName) {
  const s = String(text || "");
  if (!s) return null;
  const sign = side === "black" ? -1 : 1;
  const pvM = s.match(/^\s*PV:\s*([^\r\n]+)/im);
  const pv = pvM ? pvM[1].trim() : "";
  const best = pv ? pv.split(/\s+/)[0] : "";
  const dM = s.match(/\bdepth[=\s]+(\d+)/i);
  const depth = dM ? Number(dM[1]) : 0;
  let mate = null;
  const mEval = s.match(/^\s*Eval:\s*([+-]?M\d+|#[+-]?\d+)/im)
    || s.match(/^\s*Eval:\s*mate\s+in\s+([+-]?\d+)\b/im)
    || s.match(/\bscore\s+mate\s+([+-]?\d+)/i);
  if (mEval) {
    const raw = mEval[1].replace(/[M#]/gi, "");
    const n = parseInt(raw, 10);
    if (Number.isFinite(n) && n !== 0) mate = n * sign;
  }
  if (mate !== null) return { mate, depth, best, pv, engine: engineName || "" };
  let rawCp = null;
  let m = s.match(/^\s*Eval:[^\r\n]*?\(\s*([+-]?\d+)\s*cp\s*\)/im);
  if (m) rawCp = parseInt(m[1], 10);
  else if ((m = s.match(/^\s*Eval:\s*([+-]?\d+)\s*cp\b/im))) rawCp = parseInt(m[1], 10);
  else if ((m = s.match(/approx\s*([+-]?\d+)\s*cp\b/i))) rawCp = parseInt(m[1], 10);
  else if ((m = s.match(/^\s*Eval:\s*([+-]?\d+(?:\.\d+)?)\s*pawns?\b/im))) rawCp = Math.round(parseFloat(m[1]) * 100);
  else if ((m = s.match(/\bscore\s+cp\s+([+-]?\d+)/i))) rawCp = parseInt(m[1], 10);
  if (rawCp !== null && Number.isFinite(rawCp)) return { cp: rawCp * sign, depth, best, pv, engine: engineName || "" };
  return null;
}
function moveEval(game, m) {
  if (!m) return null;
  const comment = String(m.comment || "");
  const eng = (game && game[m.side]) || "";
  const parsed = parseThinkingEval(comment, m.side, eng);
  const pov = String(m.eval_pov || "").toLowerCase();
  const sidePov = pov === "white" ? false : (pov === "side" ? true : moveUsesSidePov(comment));
  const hasNumMate = typeof m.mate === "number" && Number.isFinite(m.mate) && m.mate !== 0;
  const hasNumCp = typeof m.eval_cp === "number" && Number.isFinite(m.eval_cp);
  if (hasNumMate || hasNumCp) {
    const signed = hasNumCp ? ((sidePov && m.side === "black") ? -m.eval_cp : m.eval_cp) : null;
    const sfPv = (!parsed || !parsed.pv) && typeof m.sf_pv === "string" ? m.sf_pv.trim() : "";
    const best = (parsed && parsed.best) || (sfPv ? sfPv.split(/\s+/)[0] : "");
    const pv = (parsed && parsed.pv) || sfPv;
    const usesExternalSf = pov === "white" && !!sfPv && !(parsed && hasScore(parsed));
    const out = { depth: (parsed && parsed.depth) || 0, best, pv,
      engine: usesExternalSf ? ((data && data.analysis_engine) || "Stockfish 19") : (eng || (parsed && parsed.engine) || ""),
      side: m.side, source: "move" };
    if (hasNumMate) out.mate = (sidePov && m.side === "black") ? -m.mate : m.mate;
    else if (Math.abs(signed) >= 10000) {
      if (parsed && typeof parsed.mate === "number" && parsed.mate !== 0 && Math.sign(parsed.mate) === Math.sign(signed)) {
        out.mate = parsed.mate;
      } else {
        out.mate = signed > 0 ? 1 : -1;
        out.trackMate = true;
      }
    } else out.cp = signed;
    return out;
  }
  if (parsed && hasScore(parsed)) return { ...parsed, engine: eng || parsed.engine || "", side: m.side, source: "move" };
  return null;
}
function liveThinkingSide(game) {
  if (!game || game.status !== "live") return null;
  if (game.thinking && (game.thinking.side === "white" || game.thinking.side === "black")) return game.thinking.side;
  const turn = String(game.fen || "").split(" ")[1];
  if (turn === "b") return "black";
  if (turn === "w") return "white";
  return ((game.moves || []).length % 2) ? "black" : "white";
}
function sideMoveEval(game, side, maxPly, liveThink) {
  if (!game || (side !== "white" && side !== "black")) return null;
  if (liveThink && liveThink.live && liveThink.side === side && liveThink.text) {
    const cur = parseThinkingEval(liveThink.text, side, game[side]);
    if (hasScore(cur)) return { ...cur, engine: game[side] || cur.engine || "", side, source: "live-thinking" };
  }
  const moves = game.moves || [];
  const limit = Math.min(moves.length, Math.max(0, maxPly | 0));
  for (let i = limit - 1; i >= 0; i--) {
    if (moves[i] && moves[i].side === side) {
      const ev = moveEval(game, moves[i]);
      if (hasScore(ev)) return ev;
    }
  }
  return null;
}
function externalEvalFor(game, ply, total) {
  if (ply >= total && isGameLive(game)) {
    const cur = (data.analysis || {})[game.id];
    if (hasScore(cur)) { liveEvalHold[game.id] = cur; return cur; }
    // A move was just played and the engine has no number for the new position yet (or the position is
    // decided). Keep the bar and the score of the position before it until a real number comes; never the middle.
    const held = liveEvalHold[game.id];
    return hasScore(held) ? { ...held, best: "", pv: "", depth: 0, hold: true } : null;
  }
  if (ply >= total && hasScore(game.eval)) return game.eval;
  const tracked = trackEval(game, ply);
  if (tracked !== undefined) return hasScore(tracked) ? tracked : null;
  if (analyzeOff) return undefined;
  const key = `${game.id}|${ply}`;
  const have = replayEval[key];
  if ((!hasScore(have) || ((have.depth || 0) < 20 && !have.over)) && Date.now() - replayFetchAt > 700) {
    replayFetchAt = Date.now();
    fetch(`${API_BASE}/api/analyze?game=${encodeURIComponent(game.id)}&ply=${ply}${archiveId ? `&id=${encodeURIComponent(archiveId)}` : ""}`, { cache: "no-store" })
      .then(r => r.ok ? r.json() : null).then(j => {
        if (j && j.enabled === false) { analyzeOff = true; return; }
        if (j && !j.pending) replayEval[key] = j;
      }).catch(() => {});
  }
  return hasScore(have) ? have : null;
}
function sf19FallbackEval(game, ply, total, liveThink) {
  const ext = externalEvalFor(game, ply, total);
  if (hasScore(ext)) return ext;
  const sfSide = sf19SideOf(game);
  if (sfSide) {
    const ev = sideMoveEval(game, sfSide, ply, liveThink);
    if (hasScore(ev)) return ev;
  }
  return null;
}
function hasAnyEval(game, think) {
  if (!game) return false;
  if (data && (data.analysis_engine || (data.eval_track && data.eval_track[game.id]) || (data.analysis && data.analysis[game.id]))) return true;
  if (hasScore(game.eval) || sf19SideOf(game)) return true;
  if (think && think.text && hasScore(parseThinkingEval(think.text, think.side, game[think.side]))) return true;
  const moves = game.moves || [];
  for (let i = 0; i < moves.length; i++) {
    if (hasScore(moveEval(game, moves[i]))) return true;
  }
  return false;
}
function evalFor(game, ply, total, opts) {
  if (!analysisOn) return null;
  const o = opts || {};
  const mode = o.mode || "running";
  const liveThink = o.liveThink || null;
  const moves = game.moves || [];
  if (mode === "sf19") {
    const ext = externalEvalFor(game, ply, total);
    if (hasScore(ext)) return ext;
    if (ply >= total && gameOver(game) && gameScore(game)) return resultEval(game);
    return null;
  }
  if (mode === "white" || mode === "black") {
    const own = sideMoveEval(game, mode, ply, liveThink);
    if (hasScore(own)) return own;
    const sf = sf19FallbackEval(game, ply, total, liveThink);
    if (hasScore(sf)) return { ...sf, fallback: true, engine: sf.engine || data.analysis_engine || "Stockfish 19" };
    return null;
  }
  if (ply >= total && gameOver(game) && gameScore(game)) return resultEval(game);   // the final position: the result, not a score
  if (ply >= total && isGameLive(game)) {
    const curSide = liveThinkingSide(game);
    if (liveThink && liveThink.live && liveThink.side === curSide && liveThink.text) {
      const curLive = parseThinkingEval(liveThink.text, curSide, game[curSide]);
      if (hasScore(curLive)) return { ...curLive, engine: game[curSide] || curLive.engine || "", side: curSide, source: "live-thinking" };
    }
    const lastMv = moves.length ? moveEval(game, moves[moves.length - 1]) : null;
    if (hasScore(lastMv)) return lastMv;
    const curOwn = sideMoveEval(game, curSide, total, null);
    if (hasScore(curOwn)) return curOwn;
    if (hasExternalAnalyzer()) return externalEvalFor(game, ply, total);
    const sf = sf19FallbackEval(game, ply, total, liveThink);
    if (hasScore(sf)) return { ...sf, fallback: true, engine: sf.engine || data.analysis_engine || "Stockfish 19" };
    const ext = externalEvalFor(game, ply, total);
    return ext === undefined ? null : ext;
  }
  if (ply > 0 && moves[ply - 1]) {
    const mv = moveEval(game, moves[ply - 1]);
    if (hasScore(mv)) return mv;
  }
  const sf = sf19FallbackEval(game, ply, total, liveThink);
  if (hasScore(sf)) return sf;
  const ext = externalEvalFor(game, ply, total);
  return ext;
}
// The card over the board of a finished game: the score, the winner and why it ended (owner 2026-10-26).
function resultCard(game) {
  const sc = gameScore(game);
  if (!sc) return null;
  const why = String(game.termination || "");
  const score = sc.side ? sc.text : "&frac12;-&frac12;";
  const tail = why ? `<div class="why">${esc(why)}</div>` : "";
  if (!sc.side) return { draw: true, html: `<div class="r">${score}</div><div class="n">Draw</div>${tail}` };
  return { draw: false, html: `<div class="k">Winner</div><div class="r">${score}</div><div class="n">${pn(winnerOf(game))}</div>${tail}` };
}
// The line beside the score: the best move while the game goes on, who won once it is decided.
function evalPv(ev, mode) {
  if (!ev) {
    if (mode === "white" || mode === "black" || !hasExternalAnalyzer()) return "no eval yet";
    return "analysing...";
  }
  if (ev.result) return esc(ev.draw ? "Draw" : `${ev.winner || "the winner"} won`) + (ev.why ? " - " + esc(ev.why) : "");
  if (ev.over) return "position decided";
  if (ev.best) return "best " + esc(ev.best) + (ev.pv ? " - " + esc(ev.pv) : "");
  if (ev.track || ev.source) return "";
  return hasExternalAnalyzer() ? "analysing..." : "no eval yet";
}
function evalEngine(ev) {
  if (ev && ev.result) return "result";
  if (!ev) return esc(data.analysis_engine || "Stockfish");
  return esc(ev.engine || data.analysis_engine || "Stockfish")
    + (ev.depth && ev.depth < 99 ? " d" + ev.depth : "")
    + (ev.fallback ? " (fallback)" : "");
}
// EVAL-BAR-END

// ---- maker logos: who made each model. The sprite sits at the top of <body>; a name that matches no
// rule gets no logo (nothing is made up). The model id counts too, the route does not: DeepSeek served
// by another company's plan is still DeepSeek's model.
const MAKER_LABEL = __MAKER_LABELS__;
// MAKER-OF-START
const MAKER_RULES = [
  [/stockfish/i, "stockfish"],
  [/queen/i, "queen"],
  [/vijo[-_ ]?neo/i, "vijo-neo"],
  [/carlsen[_ -]?mind|uci[_ -]?carlsen[_ -]?mind/i, "carlsen"],
  [/natural[_ -]?theory|uci[_ -]?natural[_ -]?theory/i, "theory"],
  [/claude|sonnet|opus|haiku|fable|anthropic/i, "anthropic"],
  [/deepseek/i, "deepseek"],
  [/gemini|gemma|google/i, "google"],
  [/\bglm|zhipu|z\.ai/i, "zai"],
  [/grok|\bxai\b/i, "xai"],
  [/qwen|tongyi/i, "qwen"],
  [/kimi|moonshot/i, "moonshot"],
  [/minimax/i, "minimax"],
  [/mimo|xiaomi/i, "xiaomi"],
  [/mistral|codestral|devstral|magistral/i, "mistral"],
  [/llama|\bmeta\b/i, "meta"],
  [/gpt|openai|codex|\bo[134]\b/i, "openai"],
];
function makerKey(text) {
  const hit = MAKER_RULES.find(r => r[0].test(text));
  return hit ? hit[1] : "";
}
// MAKER-OF-END
const makerCache = {};
function makerOf(name) {
  if (!name) return "";
  const p = data && (data.players || []).find(x => x.name === name);
  const hay = `${name} ${p && p.model ? p.model : ""}`;
  if (makerCache[hay] === undefined) {
    const key = makerKey(hay);
    makerCache[hay] = key && document.getElementById("lg-" + key) ? key : "";
  }
  return makerCache[hay];
}
function logo(name) {
  const k = makerOf(name);
  if (!k) return "";
  const label = esc(MAKER_LABEL[k] || k);
  return `<svg class="plogo" role="img" aria-label="${label}"><title>${label}</title><use href="#lg-${k}"/></svg>`;
}
// A player's name with its maker's logo in front. The logo and the first two letters are one unbreakable
// piece, so the logo never sits alone on a line and a long first word can still break inside a narrow cell.
function pn(name) {
  const mark = logo(name);
  if (!mark) return `<span class="pn-wrap">${nbw(name)}</span>`;
  const text = String(name ?? "");
  return `<span class="pn-wrap"><span class="pl1">${mark}${esc(text.slice(0, 2))}</span>${nbw(text.slice(2))}</span>`;
}
// A word with a hyphen ("GPT-6.1") is one piece on phones: .nb is nowrap at 700 px and narrower, nothing elsewhere.
function nbw(text) { return esc(text).replace(/[^\s-]*-\S*/g, m => `<span class="nb">${m}</span>`); }
function esc(s) { return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function clock(ms) { ms = Math.max(0, Math.floor((ms || 0) / 1000)); const m = Math.floor(ms / 60), s = ms % 60; return `${m}:${String(s).padStart(2, "0")}`; }
// Write only when the markup changed, so unchanged parts keep their DOM, scroll and hover state.
function setHTML(el, html) { if (el._h !== html) { el.innerHTML = html; el._h = html; } }
function fenBoard(fen) {
  const rows = (fen || "8/8/8/8/8/8/8/8").split(" ")[0].split("/");
  return rows.map(r => { const out = []; for (const ch of r) { if (/\d/.test(ch)) for (let i = 0; i < +ch; i++) out.push(null); else out.push(ch); } return out; });
}
function fenAt(game, ply) {
  // Positions are rebuilt client side from SAN-free UCI moves.
  const moves = game.moves || [];
  let squares = fenBoard("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
  let last = null;
  for (let i = 0; i < ply; i++) { squares = applyUci(squares, moves[i].uci); last = moves[i].uci; }
  return { squares, last };
}
function applyUci(sq, uci) {
  const b = sq.map(r => r.slice());
  const f = c => c.charCodeAt(0) - 97, r = c => 8 - (+c);
  const fx = f(uci[0]), fy = r(uci[1]), tx = f(uci[2]), ty = r(uci[3]);
  let pc = b[fy][fx];
  if (!pc) return b;
  if (pc.toLowerCase() === "p" && fx !== tx && !b[ty][tx]) b[fy][tx] = null;          // en passant
  if (pc.toLowerCase() === "k" && Math.abs(tx - fx) === 2) {                         // castling
    if (tx > fx) { b[fy][5] = b[fy][7]; b[fy][7] = null; } else { b[fy][3] = b[fy][0]; b[fy][0] = null; }
  }
  if (uci.length > 4) pc = pc === pc.toUpperCase() ? uci[4].toUpperCase() : uci[4].toLowerCase();
  b[ty][tx] = pc; b[fy][fx] = null;
  return b;
}
function boardHtml(squares, last, flipped, humanUi) {
  const from = last ? last.slice(0, 2) : "", to = last ? last.slice(2, 4) : "";
  const selSq = humanUi ? humanUi.selectedSq : "";
  const legalTargets = humanUi ? humanUi.legalTargets : null;
  const fromSquares = humanUi ? humanUi.fromSquares : null;
  let html = "";
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const y = flipped ? 7 - r : r;
    const x = flipped ? 7 - c : c;
    const name = String.fromCharCode(97 + x) + (8 - y);
    const pc = squares[y][x];
    const target = legalTargets && legalTargets.get(name);
    const cls = ((x + y) % 2 ? "d" : "l")
      + (name === from || name === to ? " hl" : "")
      + (selSq === name ? " sq-selected" : "")
      + (fromSquares && fromSquares.has(name) ? " sq-from" : "")
      + (target ? (target.capture ? " sq-legal sq-legal-cap" : " sq-legal") : "");
    const piece = pc ? `<span class="pc ${pc === pc.toUpperCase() ? "w" : "b"}">${GLYPH[pc.toLowerCase()]}</span>` : "";
    const coordF = r === 7 ? `<span class="coord f">${name[0]}</span>` : "";
    const coordR = c === 0 ? `<span class="coord r">${8 - y}</span>` : "";
    html += `<div class="sq ${cls}" data-sq="${name}">${piece}${coordF}${coordR}</div>`;
  }
  return html;
}
const FLIP_KEY = "swissBoardFlip";
const boardFlipMem = {};
function boardFlipMap() {
  try {
    const raw = store(FLIP_KEY);
    if (raw) {
      const obj = JSON.parse(raw);
      if (obj && typeof obj === "object") return obj;
    }
  } catch (e) { /* ignore */ }
  return { ...boardFlipMem };
}
function boardFlipKey(game) {
  return `${(data && data.id) || "live"}:${game && game.id ? game.id : ""}`;
}
function defaultBoardFlipped(game) {
  if (!game) return false;
  if (game.human_side === "black") return true;
  if (game.human_side === "white") return false;
  return isSf19Name(game.white) && !isSf19Name(game.black);
}
function isBoardFlipped(game) {
  if (!game || !game.id) return false;
  const val = boardFlipMap()[boardFlipKey(game)];
  if (typeof val === "boolean") return val;
  return defaultBoardFlipped(game);
}
function toggleBoardFlip(game) {
  if (!game || !game.id) return false;
  const next = !isBoardFlipped(game);
  const m = boardFlipMap();
  const k = boardFlipKey(game);
  if (next === defaultBoardFlipped(game)) delete m[k];
  else m[k] = next;
  const keys = Object.keys(m);
  while (keys.length > 60) delete m[keys.shift()];
  for (const key of Object.keys(boardFlipMem)) delete boardFlipMem[key];
  Object.assign(boardFlipMem, m);
  try { store(FLIP_KEY, JSON.stringify(m)); } catch (e) { /* ignore */ }
  return next;
}
function nagHtml(mark) { return mark ? `<span class="nag ${NAG_CLASS[mark] || ""}" title="${NAG_TITLE[mark] || ""} (Stockfish, viewers only)">${esc(mark)}</span>` : ""; }
function standingRow(name) { return (data.standings || []).find(r => r.name === name) || {}; }
// Stockfish ladder: the player keeps one name ("Stockfish 19"). Every AI has its own depth against it, so a game
// shows the depth of that game; the standings show one small line per AI (its depth and its win streak).
function ladderDepth(name, game) {
  const lad = data.ladder;
  if (!lad || name !== lad.player) return null;
  if (game && game.stockfish_depth) return game.stockfish_depth;
  return lad.players ? null : lad.depth;   // an old shared-ladder state still has one depth
}
function ladderTag(name, game) { const d = ladderDepth(name, game); return d ? `<span class="ladder-tag"> \u00b7 depth ${esc(d)}</span>` : ""; }
function ladderLine(name) {
  const lad = data.ladder, p = lad && lad.players ? lad.players[name] : null;
  if (!p) return "";
  if (engineMatch()) {
    const score = p.score !== undefined && p.score !== null && Number(p.games) > 0 ? ` \u00b7 ${esc(p.score)} of ${esc(p.games)} points` : "";
    return `<span class="ladder-line" title="Score against Stockfish at depth ${esc(p.depth)} in this match">v SF depth ${esc(p.depth)}${score}</span>`;
  }
  const sg = Number(p.series_games || lad.series_games || 0);
  if (sg > 0 && p.score !== undefined && p.score !== null) {
    const num = Number(p.score);
    const scoreStr = Number.isFinite(num) ? (Number.isInteger(num) ? String(num) : String(num).replace(/\.0+$/, "")) : String(p.score);
    return `<span class="ladder-line" title="Stockfish plays this AI at depth ${esc(p.depth)}; unbeaten score ${esc(scoreStr)}/${esc(sg)} carries across tournaments (over ${esc(sg / 2)}/${esc(sg)} raises depth by 1; a loss to Stockfish resets to 0)">v SF depth ${esc(p.depth)} \u00b7 ${esc(scoreStr)}/${esc(sg)} vs SF</span>`;
  }
  const need = lad.wins_to_step || 2;
  return `<span class="ladder-line" title="Stockfish plays this AI at depth ${esc(p.depth)}; ${need} wins without a loss raise it by 1">v SF depth ${esc(p.depth)}, ${esc(p.streak || 0)} of ${esc(need)} wins</span>`;
}
// Engine match: two UCI engines, state format "match". No AI model plays, so the tournament wording does not fit.
function engineMatch() {
  const cfg = (data && data.config) || {}, ps = data && data.players;
  return !!data && (data.format === "match" || cfg.format === "match")
    && Array.isArray(ps) && ps.length > 0 && ps.every(p => p && p.provider === "uci");
}
// DISK-CHIP-START
// The "disk low" chip of the notes card: null while there is room (or for an earlier tournament).
function diskChip(d) {
  const disk = d && !d.archived ? d.disk : null;
  if (!disk || (disk.level !== "low" && disk.level !== "critical")) return null;
  const mb = Number(disk.free_mb);
  const size = v => v >= 1024 ? Math.round(v / 102.4) / 10 + " GB" : Math.round(v) + " MB";
  const free = disk.free_mb === null || disk.free_mb === undefined || !isFinite(mb) ? "" : size(mb);
  if (disk.level === "critical") return { level: "critical", free, tail: "the next tournament waits for space",
    title: `Under ${size(Number(disk.refuse_mb) || 500)} free: no new tournament starts until space is freed. Games in play go on.` };
  return { level: "low", free, tail: "",
    title: `Under ${size(Number(disk.warn_mb) || 3072)} free on the server disk. A full disk stops the saving of games.` };
}
// DISK-CHIP-END
function renderAgents() {
  const card = document.getElementById("agentsCard");
  if (!card) return;
  const notes = data.latest_notes || {}, cache = data.cache_stats || {};
  const names = (data.players || []).map(p => p.name).filter(n => notes[n] || cache[n]);
  const benched = data.benched || [];
  const chip = diskChip(data);
  card.style.display = names.length || benched.length || chip ? "" : "none";
  if (!names.length && !benched.length && !chip) return;
  const diskRow = chip ? `<div class="ag-disk"><span class="chip disk ${chip.level}" title="${esc(chip.title)}">Disk low${chip.free ? `: <b>${esc(chip.free)}</b> free` : ""}${chip.tail ? " - " + esc(chip.tail) : ""}</span></div>` : "";
  const pctTxt = v => (v === null || v === undefined) ? "" : `${(v * 100).toFixed(1)}%`;
  const when = iso => { const d = new Date(iso); return isNaN(d) ? iso : d.toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZoneName: "short" }); };
  const benchRows = benched.map(b => `<div class="ag"><span class="ag-n">${pn(b.name)}</span><span class="ag-c">sits out</span>`
    + `<span class="ag-note" title="${esc(b.reason || "")}">benched: ${esc(b.kind || "preflight failed")}${b.resets_at ? ", resets " + esc(when(b.resets_at)) : ""}</span></div>`).join("");
  setHTML(document.getElementById("agents"), diskRow + benchRows + names.map(n => {
    const c = cache[n] || {}, note = notes[n];
    const hit = c.warm_hit_rate !== null && c.warm_hit_rate !== undefined ? c.warm_hit_rate : c.hit_rate;
    return `<div class="ag"><span class="ag-n">${pn(n)}</span><span class="ag-c" title="Cached input tokens / all input tokens (without each game's first 3 moves)">${hit !== undefined && hit !== null ? "cache " + pctTxt(hit) : ""}</span>`
      + (note ? `<span class="ag-note" title="${esc(note.game)} ply ${esc(note.ply)}">${esc(note.note)}</span>` : "") + `</div>`;
  }).join(""));
}
function route(name) { const p = (data.players || []).find(x => x.name === name); return p ? (p.route || p.provider) : ""; }

// ---- persistent game cards --------------------------------------------------------------
function cardFor(id) {
  let c = cards.get(id);
  if (c) return c;
  const el = document.createElement("div");
  el.className = "card";
  el.dataset.game = id;
  el.innerHTML = `<div class="game-head" data-focus-head></div>
    <div class="boardcol"><div class="pbar" data-part="top"></div>
      <div class="board-wrap" data-part="wrap"><div class="evalbar unknown" data-part="evalbar" title="Stockfish evaluation, White at the bottom"><div class="white" data-part="evalwhite"></div><div class="mid"></div></div><div class="board-box"><div class="board" data-part="board"></div><div class="bwin" data-part="boardwin" hidden></div></div></div>
      <div class="human-bar" data-part="humanbar" hidden></div><div class="pbar" data-part="bottom"></div><div class="caption" data-part="caption" style="display:none"></div><div class="lb lb-under" data-part="lbunder"></div></div>
    <div class="vsplit" data-part="vsplit" role="separator" aria-orientation="vertical" aria-label="Resize the analysis panel and the board beside it" title="Drag left for a bigger board or right for a wider panel. Double-click to reset." tabindex="0"></div>
    <div class="infocol"><div class="lstrip" data-part="strip"><div data-part="striphead"></div><div class="ls-grid" data-part="stripgrid"></div></div><div class="eng-toggle" data-part="engtoggle" role="group" aria-label="Engine evaluation and thinking view"></div><div class="evalline" data-part="evalline"></div><div class="comment" data-part="comment"></div>
      <div class="comment" data-part="result" style="display:none"></div><div class="moves" data-part="moves"></div><div class="nav" data-part="nav"></div>
      <div class="thinking" data-part="thinking"><button type="button" class="think-head" data-part="thinkhead" data-think-toggle aria-expanded="false"></button><div class="think-body" data-part="thinkbody" hidden></div></div></div>
    <div class="lb lb-side" data-part="lbside"></div>`;
  const pp = document.createElement("div");
  pp.className = "promo-pick";
  pp.dataset.part = "promopick";
  pp.hidden = true;
  el.querySelector(".board-box").appendChild(pp);
  const parts = { head: el.querySelector("[data-focus-head]") };
  el.querySelectorAll("[data-part]").forEach(n => { parts[n.dataset.part] = n; });
  if (parts.vsplit) wireSplitter(parts.vsplit);
  c = { id, el, parts, follow: true, top: 0, movesKey: null, boardKey: null, moveTotal: undefined, movePly: undefined, think: newThink(null) };
  parts.moves.addEventListener("scroll", () => {
    const box = parts.moves;
    c.top = box.scrollTop;
    c.follow = box.scrollHeight - box.scrollTop - box.clientHeight < 8;
  }, { passive: true });
  parts.thinkbody.addEventListener("scroll", () => {
    const box = parts.thinkbody;
    if (box.hidden || !box.clientHeight) return;   // hidden or detached: keep the last real position
    c.think.top = box.scrollTop;
    c.think.follow = box.scrollHeight - box.scrollTop - box.clientHeight < 8;
  }, { passive: true });
  cards.set(id, c);
  return c;
}
function initialClockMs(game, side) {
  const cfg = (data && data.config) || {};
  if (isArmageddon(game)) {
    return side === "white" ? (cfg.armageddonWhiteMs || 600000) : (cfg.armageddonBlackMs || 450000);
  }
  if (typeof game.time_control_ms === "number" && game.time_control_ms >= 0) {
    return game.time_control_ms;
  }
  return cfg.timeControlMs || 0;
}
function replayClockMs(game, side, ply) {
  const moves = game.moves || [];
  const limit = Math.min(moves.length, Math.max(0, ply | 0));
  for (let i = limit - 1; i >= 0; i--) {
    const m = moves[i];
    if (!m || m.side !== side) continue;
    if (typeof m.clock_ms === "number") return m.clock_ms;
    const cfg = (data && data.config) || {};
    const inc = isArmageddon(game) ? (cfg.armageddonIncrementMs ?? cfg.incrementMs ?? 0) : (cfg.incrementMs || 0);
    let rem = initialClockMs(game, side);
    for (let j = 0; j <= i; j++) {
      const mj = moves[j];
      if (mj && mj.side === side) rem = Math.max(0, rem - (mj.elapsed_ms || 0) + inc);
    }
    return rem;
  }
  return initialClockMs(game, side);
}
function updateBar(el, game, side, now, engMode, ply, total) {
  const live = isGameLive(game);
  const replaying = typeof ply === "number" && typeof total === "number" && ply < total;
  const moves = game.moves || [];
  const name = game[side];
  const s = standingRow(name);
  const toMove = replaying
    ? (ply > 0 && moves[ply - 1] ? (moves[ply - 1].side === "white" ? "black" : "white") : (moves[0] ? moves[0].side : "white"))
    : ((game.fen || "").split(" ")[1] === "b" ? "black" : "white");
  const moving = !replaying && live && toMove === side;
  const ticking = moving && game.thinking && game.thinking.side === side;
  const think = ticking && game.thinking.since_epoch_ms ? Math.max(0, now - game.thinking.since_epoch_ms) : 0;
  // During replay, show each player's clock at the viewed ply instead of the live/final clock.
  let clk = replaying ? replayClockMs(game, side, ply) : (game.clocks ? game.clocks[side] : initialClockMs(game, side));
  if (ticking) clk = Math.max(0, clk - think);
  const waiting = !replaying && live && game.waiting && game.waiting.side === side;
  const bs = data && data.backend_status && typeof data.backend_status === "object" ? data.backend_status : null;
  const retryingSide = !replaying && live && bs && bs.state === "retrying" && (!bs.player || bs.player === name) && toMove === side;
  const thinking = waiting ? "waiting for usage limit" : retryingSide ? `retrying ${bs.attempt || 1}/${bs.max_attempts || 1}` : ticking ? `thinking ${clock(think)}` : (moving ? "starting..." : "");
  const selectedEng = engMode === side;
  el.classList.toggle("to-move", replaying ? toMove === side : moving);
  el.classList.toggle("live", !replaying && live);
  el.classList.add("clickable");
  el.classList.toggle("eng-selected", selectedEng);
  el.dataset.side = side;
  el.dataset.engSide = side;
  el.setAttribute("role", "button");
  el.tabIndex = 0;
  el.setAttribute("aria-pressed", selectedEng ? "true" : "false");
  el.title = selectedEng ? `Showing only ${name || side}'s analysis (click to return to Running)` : `Click to show only ${name || side}'s analysis`;
  setHTML(el, `<span class="dot ${side[0]}"></span>${logo(name)}<span class="name" title="${esc(route(name))}">${nbw(name)}${ladderTag(name, game)}</span>`
    + `<span class="pbar-meta"><span class="elo">${s.elo ? Math.round(s.elo) : ""}</span><span class="think">${thinking}</span></span>${noClockMatch() ? "" : `<span class="clock">${clock(clk)}</span>`}`);
}
function keepVisible(box, el) {
  if (!el) return;
  const top = el.offsetTop, bottom = top + el.offsetHeight;
  if (top < box.scrollTop) box.scrollTop = Math.max(0, top - 6);
  else if (bottom > box.scrollTop + box.clientHeight) box.scrollTop = bottom - box.clientHeight + 6;
}
function updateMoves(c, game, ply, pinned, ann) {
  const moves = game.moves || [];
  const total = moves.length;
  const key = `${game.id}|${total}|${ply}|${pinned ? 1 : 0}|${JSON.stringify(ann)}`;
  if (c.movesKey === key) return;            // nothing changed: leave the list (and its scroll) alone
  c.movesKey = key;
  const box = c.parts.moves;
  const html = moves.map((m, i) => {
    const p = i + 1;
    const num = m.side === "white" ? `<span class="num">${Math.ceil(m.ply / 2)}.</span>` : (i === 0 ? `<span class="num">${Math.ceil(m.ply / 2)}...</span>` : "");
    const cls = "mv" + (p === ply ? " cur" : "") + (m.tries > 1 ? " bad" : "");
    return `${num}<span class="${cls}" data-ply="${p}" title="${m.tries > 1 ? "needed " + m.tries + " tries" : ""}">${esc(m.san)}${nagHtml(ann[p])}</span>`;
  }).join(" ") || "&nbsp;";
  const grew = c.moveTotal === undefined || total > c.moveTotal;
  const plyMoved = c.movePly !== undefined && c.movePly !== ply;
  box.innerHTML = html;
  box._h = html;
  if (pinned && plyMoved) keepVisible(box, box.querySelector(".cur"));
  else if (c.follow && (grew || plyMoved)) box.scrollTop = box.scrollHeight;   // following the newest move
  else box.scrollTop = c.top;                                                   // user scrolled away: hold still
  c.top = box.scrollTop;
  c.moveTotal = total;
  c.movePly = ply;
}
// ---- thinking panel: the text a model streams while it decides a move -------------------------
const THINK_KEEP = 150000;    // characters kept per panel; older text is dropped from the top
const _savedGridThink = store("swissThinking.grid");
const thinkOpen = {
  grid: _savedGridThink ? _savedGridThink === "open" : (!STREAM && window.innerWidth > 700),
  focus: store("swissThinking.focus") !== "closed",
};
const engViewMem = {};
function engViewMap() {
  try {
    const raw = store("swissEngView");
    if (raw) {
      const obj = JSON.parse(raw);
      if (obj && typeof obj === "object") return obj;
    }
  } catch (e) { /* ignore */ }
  return { ...engViewMem };
}
function engViewKey(game) {
  return `${(data && data.id) || "live"}:${game && game.id ? game.id : ""}`;
}
function engViewFor(game) {
  if (!game || !game.id) return "running";
  const m = engViewMap()[engViewKey(game)];
  if (m === "white" || m === "black" || m === "running") return m;
  if (m === "sf19" && hasSf19Option(game)) return "sf19";
  return "running";
}
function setEngView(gameId, mode) {
  const game = data && data.games ? data.games[gameId] : null;
  const k = engViewKey(game || { id: gameId });
  const m = engViewMap();
  if (!mode || mode === "running") delete m[k];
  else m[k] = mode;
  const keys = Object.keys(m);
  while (keys.length > 40) delete m[keys.shift()];
  for (const key of Object.keys(engViewMem)) delete engViewMem[key];
  Object.assign(engViewMem, m);
  try { store("swissEngView", JSON.stringify(m)); } catch (e) { /* ignore */ }
}
function updateEngToggle(c, game) {
  const el = c.parts.engtoggle;
  if (!el) return;
  const active = engViewFor(game);
  const wName = String(game.white || "White");
  const bName = String(game.black || "Black");
  const opts = [
    { id: "running", label: "Running", title: "Show the currently running engine's eval and thinking (default)" },
    { id: "white", label: `White: ${wName}`, title: `Show White (${wName}) evaluation and thinking` },
    { id: "black", label: `Black: ${bName}`, title: `Show Black (${bName}) evaluation and thinking` },
  ];
  if (hasSf19Option(game)) {
    const sfLabel = isSf19Name(data.analysis_engine) ? "SF19" : String(data.analysis_engine || "SF19");
    opts.push({ id: "sf19", label: sfLabel, title: `Show ${data.analysis_engine || "Stockfish 19"} evaluation and summary` });
  }
  const html = opts.map(o => `<button type="button" class="et-btn${active === o.id ? " on" : ""}" data-eng-view="${o.id}" aria-pressed="${active === o.id ? "true" : "false"}" title="${esc(o.title)}">${esc(o.label)}</button>`).join("");
  el.hidden = false;
  setHTML(el, html);
}
function thinkMode() { return focusId ? "focus" : "grid"; }
function newThink(key) { return { key, ply: 0, live: false, mode: "running", side: null, name: "", text: "", since: 0, size: 0, exists: null, clipped: false, loaded: false, inflight: false, follow: true, top: 0, fallbackComment: "", emptyNote: "", skipFetch: false, sfSig: null }; }
function sizeText(n) { return n < 1000 ? `${n} chars` : `${(n / 1000).toFixed(1)}k chars`; }
function thinkTarget(game, ply, total, mode) {
  const moves = game.moves || [];
  const m = mode || "running";
  if (m === "sf19") {
    return { ply, live: false, mode: "sf19", side: null, name: (data && data.analysis_engine) || "Stockfish 19", fallbackComment: "", emptyNote: "", skipFetch: true };
  }
  if (m === "white" || m === "black") {
    const liveSide = isGameLive(game) && ply >= total ? liveThinkingSide(game) : null;
    if (liveSide === m) {
      return { ply: total + 1, live: true, mode: m, side: m, name: game[m] || m, fallbackComment: "", emptyNote: "", skipFetch: false };
    }
    const limit = Math.min(moves.length, Math.max(0, ply | 0));
    for (let i = limit - 1; i >= 0; i--) {
      if (moves[i] && moves[i].side === m) {
        return { ply: i + 1, live: false, mode: m, side: m, name: game[m] || m, fallbackComment: String(moves[i].comment || ""), emptyNote: "", skipFetch: false };
      }
    }
    return { ply: 0, live: false, mode: m, side: m, name: game[m] || m, fallbackComment: "", emptyNote: `No ${engineMatch() ? "search report" : "thinking"} recorded yet for ${game[m] || m}.`, skipFetch: true };
  }
  // Following a live game: the side to move is thinking about ply total + 1 right now.
  if (isGameLive(game) && ply >= total) {
    const curSide = liveThinkingSide(game);
    if (curSide && curSide === game.human_side) {
      if (total > 0) {
        const oppSide = curSide === "white" ? "black" : "white";
        const oppMv = moves[total - 1] || null;
        return { ply: total, live: false, mode: "running", side: oppSide, name: game[oppSide] || "", fallbackComment: oppMv ? String(oppMv.comment || "") : "", emptyNote: "", skipFetch: false };
      }
      return { ply: 0, live: false, mode: "running", side: curSide, name: game[curSide] || "", fallbackComment: "", emptyNote: "Your turn - make a move.", skipFetch: true };
    }
    return { ply: total + 1, live: true, mode: "running", side: curSide, name: curSide ? (game[curSide] || "") : "", fallbackComment: "", emptyNote: "", skipFetch: false };
  }
  const mv = ply > 0 && moves[ply - 1] ? moves[ply - 1] : null;
  const mvSide = mv ? mv.side : (ply > 0 ? (ply % 2 ? "white" : "black") : null);
  return { ply, live: false, mode: "running", side: mvSide, name: mvSide ? (game[mvSide] || "") : "", fallbackComment: mv ? String(mv.comment || "") : "", emptyNote: "", skipFetch: false };
}
function sf19SummaryText(game, ply, total) {
  const ev = externalEvalFor(game, ply, total);
  const eng = (ev && ev.engine) || (data && data.analysis_engine) || "Stockfish 19";
  if (hasScore(ev)) {
    const lines = [`Engine: ${eng}`, `Eval (White POV): ${evalText(ev)}`];
    if (ev.depth) lines.push(`Depth: ${ev.depth}`);
    if (ev.best) lines.push(`Best move: ${ev.best}`);
    if (ev.pv) lines.push(`PV: ${ev.pv}`);
    if (ev.hold) lines.push("Holding previous position eval while analysing new position.");
    return lines.join("\n");
  }
  if (ply >= total && gameOver(game)) {
    if (isGameAborted(game)) {
      return `Game stopped${game.termination ? " - " + game.termination : ""}.`;
    }
    return `Game finished (${game.result || ""}${game.termination ? " - " + game.termination : ""}).`;
  }
  return `No ${eng} analysis recorded yet for this position.`;
}
function applyFallbackThinking(c, t) {
  t.loaded = true;
  if (t.fallbackComment && !t.live) {
    t.exists = true;
    t.text = t.fallbackComment;
    t.size = t.fallbackComment.length;
    t.since = t.size;
    t.clipped = false;
  } else {
    t.exists = false;
    t.text = "";
    t.since = 0;
    t.size = 0;
    t.clipped = false;
  }
  paintThinking(c, null);
  drawThinkHead(c);
}
function paintEval(c, game, ev, mode, flipped) {
  const p = c.parts;
  p.wrap.classList.toggle("no-eval", ev === undefined);
  p.evalbar.style.display = ev === undefined ? "none" : "";
  p.evalline.style.display = ev === undefined ? "none" : "";
  p.evalbar.classList.toggle("flipped", !!flipped);
  p.evalbar.title = flipped ? "Evaluation, Black at the bottom" : engineMatch() ? "Evaluation, White at the bottom" : "Stockfish evaluation, White at the bottom";
  if (ev !== undefined) {
    const share = whiteShare(ev);
    // No reading: a hatched bar, never a made up 50% (the middle reads as an even game).
    p.evalbar.classList.toggle("unknown", share === null);
    p.evalbar.classList.toggle("done", !!(ev && ev.result));
    if (share !== null) {
      const h = Math.max(0, Math.min(100, share)).toFixed(1) + "%";
      if (p.evalwhite.style.height !== h) p.evalwhite.style.height = h;
    }
    p.evalline.classList.toggle("hold", !!(ev && ev.hold));
    p.evalline.classList.toggle("result", !!(ev && ev.result));
    setHTML(p.evalline, `<span class="score">${evalText(ev)}</span><span class="pv">${evalPv(ev, mode)}</span><span class="eng">${evalEngine(ev)}</span>`);
  }
}
function drawThinkHead(c) {
  const t = c.think;
  const meta = (t.live ? `<span class="think-dot"></span><span class="live">thinking...</span>` : "") + (t.exists ? `<span>${sizeText(t.size)}</span>` : "");
  setHTML(c.parts.thinkhead, `<span class="chev"></span><span class="label">Thinking${t.name ? " - " + esc(t.name) : ""}</span><span class="meta">${meta}</span>`);
}
function restoreThinkScroll(c) {
  const box = c.parts.thinkbody, t = c.think;
  if (box.hidden) return;
  box.scrollTop = t.live && t.follow ? box.scrollHeight : t.top;
}
// chunk: text just appended to t.text (append only), or null to redraw the whole panel.
function paintThinking(c, chunk) {
  const t = c.think, box = c.parts.thinkbody;
  const em = engineMatch();
  let note = "";
  if (t.emptyNote) note = t.emptyNote;
  else if (t.ply < 1 && t.mode !== "sf19") note = em ? "Start position: pick a move to see the engine's search report." : "Start position: pick a move to see the thinking behind it.";
  else if (!t.loaded) note = "Loading...";
  else if (!t.exists) note = em ? (t.live ? "No search report yet for this move." : "No search report for this move.") : "No visible thinking for this move.";
  else if (!t.text) note = em ? "Waiting for the search report..." : "Waiting for the first words...";
  if (note) {
    if (box._sig !== note) {
      const d = document.createElement("div");
      d.className = "think-note"; d.textContent = note;
      box.replaceChildren(d); box._sig = note; box._text = null;
      t.top = 0; box.scrollTop = 0;
    }
    return;
  }
  if (chunk !== null && box._sig === "text" && box._text) {
    if (!chunk) return;
    box._text.appendData(chunk);
    if (t.live && t.follow) box.scrollTop = box.scrollHeight;   // at the bottom: follow the new words
    return;                                                     // scrolled up: appending leaves the view still
  }
  const nodes = [];
  if (t.clipped) {
    const s = document.createElement("span");
    s.className = "think-clip"; s.textContent = "Older text hidden - showing the newest part.";
    nodes.push(s);
  }
  box._text = document.createTextNode(t.text);
  nodes.push(box._text);
  const first = box._sig !== "text";
  box.replaceChildren(...nodes); box._sig = "text";
  if (t.live) box.scrollTop = t.follow ? box.scrollHeight : t.top;
  else if (first) { box.scrollTop = 0; t.top = 0; }              // replay: read it from the top
  else box.scrollTop = t.top;
}
async function fetchThinking(c) {
  const t = c.think;
  if (t.inflight || t.skipFetch || t.ply < 1) return;
  if (HOSTED && isArchive()) { applyFallbackThinking(c, t); return; }   // the relay keeps the thinking text of the live tournament only
  t.inflight = true;
  const q = archiveId ? `&id=${encodeURIComponent(archiveId)}` : "";
  try {
    const res = await fetch(`${API_BASE}/api/thinking?game=${encodeURIComponent(c.id)}&ply=${t.ply}&since=${t.since}${q}`, { cache: "no-store" });
    const j = res.ok ? await res.json() : null;
    if (c.think !== t) return;   // already on another move
    if (!j) {
      if (!t.loaded && t.fallbackComment && !t.live) applyFallbackThinking(c, t);
      return;
    }
    const firstLoad = !t.loaded;
    t.loaded = true;
    t.exists = !!j.exists;
    let chunk = null;
    if (!j.exists || (!j.text && !t.live && t.fallbackComment)) {
      if (t.fallbackComment && !t.live) {
        t.exists = true; t.text = t.fallbackComment; t.size = t.fallbackComment.length; t.since = t.size; t.clipped = false;
      } else {
        t.text = ""; t.since = 0; t.size = 0; t.clipped = false;
      }
    } else {
      if (!firstLoad && t.since > 0 && j.from === t.since && !j.truncated) { chunk = j.text; t.text += j.text; }
      else { t.text = j.text; t.clipped = !!j.truncated || j.from > 0; }
      t.size = j.size; t.since = j.size;
      if (t.text.length > THINK_KEEP) { t.text = t.text.slice(-Math.floor(THINK_KEEP * 0.8)); t.clipped = true; chunk = null; }
    }
    if (firstLoad || chunk !== "") paintThinking(c, firstLoad ? null : chunk);
    drawThinkHead(c);
    if (t.live && c.game && c.el.isConnected) {
      const ev = analysisOn && (data.analysis_engine || c.won || hasAnyEval(c.game, t) || t.mode !== "running")
        ? evalFor(c.game, c.ply, c.total, { mode: t.mode, liveThink: t }) : undefined;
      paintEval(c, c.game, ev, t.mode, isBoardFlipped(c.game));
    }
  } catch (e) {
    if (c.think === t && !t.loaded && t.fallbackComment && !t.live) applyFallbackThinking(c, t);
  } finally { t.inflight = false; }
}
function updateThinking(c, game, ply, total, mode) {
  const p = c.parts;
  const tg = thinkTarget(game, ply, total, mode);
  const key = `${game.id}|${tg.mode}|${tg.ply}`;
  if (c.think.key !== key) {
    c.think = newThink(key);
    c.think.ply = tg.ply;
    c.think.mode = tg.mode;
    c.think.side = tg.side;
    c.think.name = tg.name;
    c.think.fallbackComment = tg.fallbackComment || "";
    c.think.emptyNote = tg.emptyNote || "";
    c.think.skipFetch = !!tg.skipFetch;
    p.thinkbody._sig = null;
  }
  const t = c.think;
  t.live = tg.live;
  t.fallbackComment = tg.fallbackComment || "";
  t.emptyNote = tg.emptyNote || "";
  t.skipFetch = !!tg.skipFetch;
  if (tg.mode === "sf19") {
    const sum = sf19SummaryText(game, ply, total);
    if (t.sfSig !== sum) {
      t.sfSig = sum;
      t.loaded = true;
      t.exists = true;
      t.text = sum;
      t.size = sum.length;
      t.clipped = false;
      p.thinkbody._sig = null;
    }
  } else if (t.emptyNote) {
    t.loaded = true;
    t.exists = false;
  } else if (HOSTED && isArchive() && !t.loaded) {
    t.loaded = true;
    t.exists = !!t.fallbackComment;
    t.text = t.fallbackComment || "";
    t.size = t.text.length;
    t.clipped = false;
  }
  drawThinkHead(c);
  const open = thinkOpen[thinkMode()];
  p.thinking.classList.toggle("open", open);
  if (p.thinkhead.getAttribute("aria-expanded") !== String(open)) p.thinkhead.setAttribute("aria-expanded", String(open));
  if (!open) {
    if (!p.thinkbody.hidden) p.thinkbody.hidden = true;
    if (p.thinkbody._sig === null || p.thinkbody._sig === undefined) paintThinking(c, null);
    return;
  }
  const opened = p.thinkbody.hidden;
  if (opened) p.thinkbody.hidden = false;
  if (p.thinkbody._sig === null || p.thinkbody._sig === undefined) paintThinking(c, null);
  else if (opened) restoreThinkScroll(c);
  if (!t.loaded && !t.skipFetch) fetchThinking(c);
}
setInterval(() => {
  if (!thinkOpen[thinkMode()]) return;
  for (const c of cards.values()) {
    const t = c.think;
    if (c.el.isConnected && !t.skipFetch && t.ply >= 1 && (t.live || !t.loaded)) fetchThinking(c);
  }
}, HOSTED ? 2000 : 1000);

function commentHtmlForView(game, moves, ply, total, ann, engMode) {
  const mode = engMode || "running";
  if (mode === "sf19") {
    const sfName = (data && data.analysis_engine) || "Stockfish 19";
    return `<div class="who">${esc(sfName)}</div>${esc(sf19SummaryText(game, ply, total))}`;
  }
  let shownMove = null;
  if (mode === "white" || mode === "black") {
    const limit = Math.min(moves.length, Math.max(0, ply | 0));
    for (let i = limit - 1; i >= 0; i--) {
      if (moves[i] && moves[i].side === mode) { shownMove = moves[i]; break; }
    }
    if (!shownMove) {
      const engName = game[mode] || mode;
      return `<div class="who">${esc(engName)}</div>No analysis from ${esc(engName)} yet`;
    }
  } else {
    shownMove = ply > 0 ? moves[ply - 1] : null;
  }
  const commentWho = shownMove ? `${esc(game[shownMove.side])} - ${Math.ceil(shownMove.ply / 2)}${shownMove.side === "white" ? "." : "..."} ${esc(shownMove.san)}${nagHtml(ann[shownMove.ply || ply])}`
    + (shownMove.tries > 1 ? ` (try ${shownMove.tries})` : "") + ` - ${((shownMove.elapsed_ms || 0) / 1000).toFixed(0)}s`
    + (shownMove.hurried ? ` - thinking stopped at the cap` : "") : "No moves yet";
  return `<div class="who">${commentWho}</div>${esc(shownMove ? shownMove.comment : "")}`;
}
function isCaptureSquare(squares, fromSq, toSq) {
  if (!squares || !fromSq || !toSq) return false;
  const f = ch => ch.charCodeAt(0) - 97, r = ch => 8 - (+ch);
  const fx = f(fromSq[0]), fy = r(fromSq[1]), tx = f(toSq[0]), ty = r(toSq[1]);
  if (squares[ty] && squares[ty][tx]) return true;
  const pc = squares[fy] && squares[fy][fx];
  return !!(pc && pc.toLowerCase() === "p" && fx !== tx);
}
function isLatestHumanGame(game) {
  if (!game || !(game.human_side === "white" || game.human_side === "black") || isArchive() || STREAM) return false;
  const all = Object.values((data && data.games) || {}).filter(g => g && (g.human_side === "white" || g.human_side === "black"));
  if (!all.length) return false;
  const live = all.find(g => isGameLive(g));
  if (live) return live.id === game.id;
  return all[all.length - 1].id === game.id;
}
function humanStateFor(c, game, ply, total, squares) {
  const curTid = data && data.id ? String(data.id) : "";
  if (c.humanMoveGameId !== game.id || c.humanSeatTid !== curTid) {
    c.humanMoveGameId = game.id;
    c.humanSeatTid = curTid;
    c.humanSeatClaimedByOther = false;
    c.humanSelectedSq = "";
    c.humanPromo = null;
    c.humanResignConfirm = false;
    c.humanError = "";
    c.humanSubmitting = false;
    c.humanStartingNewGame = false;
    c.humanNewGameFromId = "";
    c.humanPendingPly = undefined;
    c.humanPendingUci = "";
    c.humanOptimisticMove = null;
  }
  if (c.humanPendingPly !== undefined && c.humanPendingPly !== total) {
    c.humanSubmitting = false;
    c.humanPendingPly = undefined;
    c.humanPendingUci = "";
    c.humanOptimisticMove = null;
    c.humanError = "";
    c.humanResignConfirm = false;
    c.humanPromo = null;
    c.humanSelectedSq = "";
  }
  if (c.humanOptimisticMove && (total > c.humanOptimisticMove.ply || gameOver(game))) {
    c.humanOptimisticMove = null;
  }
  const humanSide = game && (game.human_side === "white" || game.human_side === "black") ? game.human_side : "";
  const seatMode = (game && game.human_seat_mode) === "token" ? "token" : "auto";
  const isLive = isGameLive(game) && !gameOver(game) && !isArchive();
  const isFinishedLatest = !isLive && isLatestHumanGame(game);
  const token = seatMode === "token" ? getPlayToken() : (c.humanSeatClaimedByOther ? "" : getOrCreateSeatToken(curTid));
  const isLivePly = ply >= total;
  const legalMoves = Array.isArray(game && game.legal_moves) ? game.legal_moves : [];
  const canMove = !!(humanSide && isLive && game.human_turn === true && isLivePly && token && !c.humanSeatClaimedByOther && !c.humanSubmitting && !c.humanStartingNewGame && !STREAM);
  if (!canMove) {
    c.humanSelectedSq = "";
    c.humanPromo = null;
    if (!(humanSide && isLive && game.human_turn === true && isLivePly && token)) c.humanResignConfirm = false;
    return { humanSide, seatMode, isLive, isFinishedLatest, token, isLivePly, legalMoves, canMove: false, selectedSq: "", fromSquares: null, legalTargets: null };
  }
  const fromSquares = new Set(legalMoves.map(u => String(u).slice(0, 2)));
  if (c.humanSelectedSq && !fromSquares.has(c.humanSelectedSq)) c.humanSelectedSq = "";
  let legalTargets = null;
  if (c.humanSelectedSq) {
    legalTargets = new Map();
    for (const uci of legalMoves) {
      if (String(uci).slice(0, 2) === c.humanSelectedSq) {
        const toSq = String(uci).slice(2, 4);
        if (!legalTargets.has(toSq)) legalTargets.set(toSq, { capture: isCaptureSquare(squares, c.humanSelectedSq, toSq) });
      }
    }
  }
  return { humanSide, seatMode, isLive, isFinishedLatest, token, isLivePly, legalMoves, canMove: true, selectedSq: c.humanSelectedSq || "", fromSquares, legalTargets };
}
function updateHumanUi(c, game, hs) {
  const bar = c.parts.humanbar;
  const pp = c.parts.promopick;
  if (!bar || !pp) return;
  if (!hs.humanSide || (!hs.isLive && !hs.isFinishedLatest) || STREAM) {
    bar.hidden = true;
    pp.hidden = true;
    return;
  }
  bar.hidden = false;
  const sideLabel = hs.humanSide === "white" ? "White" : "Black";
  const oppLabel = hs.humanSide === "white" ? "Black" : "White";
  bar.classList.toggle("your-turn", hs.canMove);
  bar.classList.toggle("sending", !!(c.humanSubmitting || c.humanStartingNewGame));
  bar.classList.toggle("err", !!c.humanError && !c.humanSubmitting && !c.humanStartingNewGame);
  const canNewGame = !!(hs.humanSide && (hs.isLive || hs.isFinishedLatest) && !c.humanSeatClaimedByOther && !(hs.seatMode === "token" && !hs.token) && !STREAM);
  const newGameBtn = canNewGame ? '<button type="button" class="linkbtn small" data-human-new-game>New Game</button>' : "";
  if (c.humanStartingNewGame) {
    setHTML(bar, `<span class="hb-msg">Starting new game...</span>`);
  } else if (c.humanSeatClaimedByOther) {
    const errLine = c.humanError ? `<div class="hb-err">${esc(c.humanError)}</div>` : "";
    setHTML(bar, `<span class="hb-msg">Seat claimed in another browser</span>${errLine}`);
  } else if (hs.seatMode === "token" && !hs.token) {
    const existingInput = bar.querySelector("[data-human-seat-input]");
    if (existingInput && document.activeElement === existingInput) {
      pp.hidden = true;
      return;
    }
    const errLine = c.humanError ? `<div class="hb-err">${esc(c.humanError)}</div>` : "";
    setHTML(bar, `<span class="hb-msg">Human seat (${sideLabel})</span><span class="hb-acts"><input type="text" inputmode="numeric" class="seat-input" data-human-seat-input placeholder="6-digit code" maxlength="32" autocomplete="off"><button type="button" class="linkbtn small" data-human-seat-save>Join</button></span>${errLine}`);
  } else if (hs.isFinishedLatest) {
    const errLine = c.humanError ? `<div class="hb-err">${esc(c.humanError)}</div>` : "";
    setHTML(bar, `<span class="hb-msg">Game finished - ready for another round</span><span class="hb-acts">${newGameBtn}</span>${errLine}`);
  } else if (!hs.isLivePly) {
    setHTML(bar, `<span class="hb-msg">Viewing replay - return to live ply to move</span><span class="hb-acts"><button type="button" class="linkbtn small" data-nav="last">Jump to live</button>${newGameBtn}</span>`);
  } else if (c.humanSubmitting) {
    setHTML(bar, `<span class="hb-msg">Move sent: ${esc(c.humanPendingUci || "resign")} - waiting for AI...</span><span class="hb-acts">${newGameBtn}</span>`);
  } else if (game.human_turn === true) {
    const resignActs = c.humanResignConfirm
      ? `<button type="button" class="linkbtn small danger" data-human-resign-yes>Confirm Resign?</button><button type="button" class="linkbtn small" data-human-resign-no>Cancel</button>`
      : `<button type="button" class="linkbtn small danger" data-human-resign>Resign</button>`;
    const errLine = c.humanError ? `<div class="hb-err">${esc(c.humanError)}</div>` : "";
    setHTML(bar, `<span class="hb-msg">Your turn (${sideLabel}) - click a piece to move</span><span class="hb-acts">${resignActs}${newGameBtn}</span>${errLine}`);
  } else {
    const errLine = c.humanError ? `<div class="hb-err">${esc(c.humanError)}</div>` : "";
    setHTML(bar, `<span class="hb-msg">Waiting for AI (${oppLabel})...</span><span class="hb-acts">${newGameBtn}</span>${errLine}`);
  }
  if (hs.canMove && c.humanPromo && c.humanPromo.moves && c.humanPromo.moves.length) {
    const labels = { q: "Queen", r: "Rook", b: "Bishop", n: "Knight" };
    const btns = c.humanPromo.moves.map(uci => {
      const p = String(uci).slice(4, 5).toLowerCase();
      return `<button type="button" class="pp-btn" data-human-promo="${esc(uci)}"><span class="pp-glyph">${GLYPH[p] || p}</span><span>${labels[p] || p}</span></button>`;
    }).join("");
    setHTML(pp, `<div class="pp-title">Promote pawn on ${esc(c.humanPromo.to)}</div><div class="pp-btns">${btns}</div><button type="button" class="linkbtn small" data-human-promo-cancel>Cancel</button>`);
    pp.hidden = false;
  } else {
    pp.hidden = true;
  }
}
function legalMovesForPair(game, fromSq, toSq) {
  const moves = Array.isArray(game && game.legal_moves) ? game.legal_moves : [];
  return moves.filter(u => String(u).slice(0, 4) === fromSq + toSq);
}
function handleHumanDestination(c, game, fromSq, toSq) {
  const matches = legalMovesForPair(game, fromSq, toSq);
  if (!matches.length) return false;
  if (matches.length === 1) {
    submitHumanMove(c, game, matches[0], "move");
    return true;
  }
  c.humanPromo = { from: fromSq, to: toSq, moves: matches };
  c.humanError = "";
  render();
  return true;
}
async function requestNewHumanGame(c, game) {
  const tid = data && data.id ? String(data.id) : "";
  const seatMode = (game && game.human_seat_mode) === "token" ? "token" : "auto";
  const token = seatMode === "token" ? getPlayToken() : getOrCreateSeatToken(tid);
  if (!token || c.humanStartingNewGame) return;
  c.humanStartingNewGame = true;
  c.humanNewGameFromId = game ? String(game.id || "") : "";
  c.humanSubmitting = false;
  c.humanPendingPly = undefined;
  c.humanPendingUci = "";
  c.humanOptimisticMove = null;
  c.humanError = "";
  c.humanSelectedSq = "";
  c.humanPromo = null;
  c.humanResignConfirm = false;
  render();
  try {
    const res = await fetch(`${API_BASE}/api/human-move`, {
      method: "POST".toString(),
      headers: { "Content-Type": "application/json" },
      cache: "no-store",
      body: JSON.stringify({
        game_id: game ? game.id : "",
        tournament_id: tid,
        action: "new_game",
        token,
      }),
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      c.humanStartingNewGame = false;
      if (res.status === 403 && body && body.error === "seat_claimed") {
        c.humanSeatClaimedByOther = true;
        c.humanError = "Seat already claimed in another browser";
      } else if (res.status === 403 && body && body.error === "invalid_seat_token") {
        if (seatMode === "token") {
          setPlayToken("");
          c.humanError = "Invalid or expired code - enter current match code";
        } else {
          c.humanError = "Seat not ready - please try again";
        }
      } else {
        c.humanError = body && body.error ? `New game rejected: ${body.error}` : `New game failed (HTTP ${res.status})`;
      }
      render();
      return;
    }
    for (let attempt = 0; attempt < 16; attempt++) {
      await poll();
      const nextGame = Object.values((data && data.games) || {}).find(
        g => g && g.id !== c.humanNewGameFromId && isGameLive(g) && (g.human_side === "white" || g.human_side === "black")
      );
      if (nextGame) {
        c.humanStartingNewGame = false;
        humanUnfocusedByUser = false;
        setFocus(nextGame.id, { auto: true });
        syncHumanGameHash();
        return;
      }
      await new Promise(r => setTimeout(r, 250));
    }
    c.humanStartingNewGame = false;
    render();
  } catch (err) {
    c.humanStartingNewGame = false;
    c.humanError = "Network error starting new game";
    render();
  }
}
async function submitHumanMove(c, game, uci, action) {
  const seatMode = (game && game.human_seat_mode) === "token" ? "token" : "auto";
  const token = seatMode === "token" ? getPlayToken() : getOrCreateSeatToken(data && data.id ? String(data.id) : "");
  if (!token || c.humanSubmitting) return;
  const ply = (game.moves || []).length;
  c.humanSubmitting = true;
  c.humanPendingPly = ply;
  c.humanPendingUci = action === "resign" ? "resign" : uci;
  c.humanOptimisticMove = action === "move" && uci ? { ply, uci } : null;
  c.humanError = "";
  c.humanSelectedSq = "";
  c.humanPromo = null;
  c.humanResignConfirm = false;
  render();
  try {
    const res = await fetch(`${API_BASE}/api/human-move`, {
      method: "POST".toString(),
      headers: { "Content-Type": "application/json" },
      cache: "no-store",
      body: JSON.stringify({ game_id: game.id, ply, uci: uci || "", action: action || "move", token }),
    });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      c.humanSubmitting = false;
      c.humanPendingPly = undefined;
      c.humanPendingUci = "";
      c.humanOptimisticMove = null;
      if (res.status === 403 && body && body.error === "seat_claimed") {
        c.humanSeatClaimedByOther = true;
        c.humanError = "Seat already claimed in another browser";
      } else if (res.status === 403 && body && body.error === "invalid_seat_token") {
        if (seatMode === "token") {
          setPlayToken("");
          c.humanError = "Invalid or expired code - enter current match code";
        } else {
          c.humanError = "Seat not ready - please try again";
        }
      } else {
        c.humanError = body && body.error ? `Move rejected: ${body.error}` : `Move failed (HTTP ${res.status})`;
      }
      render();
      return;
    }
    for (let attempt = 0; attempt < 12; attempt++) {
      await poll();
      const latest = data && data.games && data.games[game.id];
      if (latest && ((latest.moves || []).length > ply || latest.human_turn === false || gameOver(latest))) {
        c.humanSubmitting = false;
        c.humanPendingPly = undefined;
        c.humanPendingUci = "";
        if ((latest.moves || []).length > ply || gameOver(latest)) c.humanOptimisticMove = null;
        break;
      }
      await new Promise(r => setTimeout(r, 250));
    }
    render();
  } catch (e) {
    c.humanSubmitting = false;
    c.humanPendingPly = undefined;
    c.humanPendingUci = "";
    c.humanOptimisticMove = null;
    c.humanError = "Network error sending move - please try again";
    render();
  }
}
function updateCard(c, game, now) {
  const p = c.parts;
  const live = isGameLive(game);
  const pinned = selected === game.id;
  const focused = focusId === game.id;
  const moves = game.moves || [];
  const total = moves.length;
  const ply = pinned && replayPly !== null ? Math.min(replayPly, total) : total;
  const ann = (data.annotations || {})[game.id] || {};
  c.el.classList.toggle("focused", focused);
  const onAir = (!focusId || !focusPinned) && clipPlaying && caption && caption.game === game.id;
  c.el.classList.toggle("on-air", !!onAir);
  const stopped = isGameAborted(game);
  const pill = live ? `<span class="result-pill live">LIVE - move ${Math.floor(total / 2) + 1}</span>`
    : stopped ? `<span class="result-pill stopped">STOPPED</span>`
    : `<span class="result-pill">${esc(game.status === "pending" ? "next" : (game.result || "*"))}</span>`;
  const flipped = isBoardFlipped(game);
  c.el.classList.toggle("flipped", flipped);
  const flipBtn = `<button type="button" class="linkbtn small" data-flip-board title="${flipped ? "Black at bottom (click to flip)" : "White at bottom (click to flip)"}">Flip</button>`;
  const btn = focused ? `<button class="linkbtn small" data-unfocus title="Back to all boards (Esc)">Back to all boards</button>`
    : `<button class="linkbtn small" data-focus="${esc(game.id)}" title="Show only this board, large">Focus</button>`;
  const hit = pairingOf(game.id);
  const pr = hit ? hit.pairing : null;
  const label = (pr && pr.label) || game.label || `${roundWord()} ${game.round} - Board ${game.board}`;
  const koGame = !!((pr && pr.match) || game.match);
  const cfg = data.config || {};
  const armaInc = cfg.armageddonIncrementMs ?? cfg.incrementMs ?? 0;
  const arma = isArmageddon(game, pr) ? `<span class="arma-band" title="Armageddon decider: White has more time, a draw counts as a Black win"><b>ARMAGEDDON</b><span class="odds">draw = Black wins</span>`
    + `<span class="clk">White ${clock(cfg.armageddonWhiteMs || 600000)}, Black ${clock(cfg.armageddonBlackMs || 450000)}${armaInc ? `, +${Math.round(armaInc / 1000)} s` : ""}</span></span>` : "";
  setHTML(p.head, `<span class="tag ${koGame ? "ko" : ""}">${esc(label)}${pinned && ply < total ? " - replay" : ""}</span><span class="head-right">${onAir ? `<span class="air-tag" title="The spoken commentary is about this board">On commentary</span>` : ""}${pill}${flipBtn}${btn}</span>${arma}`);
  const engMode = engViewFor(game);
  updateBar(p.top, game, flipped ? "white" : "black", now, engMode, ply, total);
  updateBar(p.bottom, game, flipped ? "black" : "white", now, engMode, ply, total);
  const strip = focused && autoFocus && !focusPinned;   // only when the camera moves by itself
  p.strip.classList.toggle("on", strip);
  setHTML(p.striphead, strip ? liveStripHead(game.id, Date.now()) : "");
  setHTML(p.stripgrid, strip ? liveStripGrid(game.id) : "");
  const lb = focused ? leaderboardHtml(game) : "";   // CSS shows it beside the board (wide) or under it
  setHTML(p.lbside, lb);
  setHTML(p.lbunder, lb);
  let pos = ply < total ? fenAt(game, ply) : { squares: fenBoard(game.fen), last: total ? moves[total - 1].uci : null };
  if (c.humanOptimisticMove && ply >= total && total === c.humanOptimisticMove.ply && !gameOver(game)) {
    pos = { squares: applyUci(pos.squares, c.humanOptimisticMove.uci), last: c.humanOptimisticMove.uci.slice(0, 4) };
  }
  const hs = humanStateFor(c, game, ply, total, pos.squares);
  const optKey = c.humanOptimisticMove ? c.humanOptimisticMove.uci : "";
  const hBoardKey = hs.canMove ? `1|${hs.selectedSq}|${hs.legalMoves.length}` : "0";
  const boardKey = `${total}|${ply}|${game.fen}|${flipped ? 1 : 0}|${hBoardKey}|${optKey}`;
  p.board.classList.toggle("human-interactive", hs.canMove);
  if (c.boardKey !== boardKey) {
    c.boardKey = boardKey;
    p.board.innerHTML = boardHtml(pos.squares, pos.last, flipped, hs.canMove ? hs : null);
  }
  updateHumanUi(c, game, hs);
  // A finished game shows its winner in the middle of the board (until the viewer replays an earlier move).
  const won = ply >= total && gameOver(game) ? resultCard(game) : null;
  p.boardwin.hidden = !won;
  if (won) {
    p.boardwin.classList.toggle("draw", !!won.draw);
    setHTML(p.boardwin, won.html);
  }
  // undefined = analysis panel hidden; null = no number for this position (the bar keeps its last fill).
  // A finished game shows its result even when this page has no engine (an earlier tournament on marvijo.com).
  c.game = game; c.ply = ply; c.total = total; c.won = won;
  updateEngToggle(c, game);
  const ev = analysisOn && (data.analysis_engine || won || hasAnyEval(game, c.think) || engMode !== "running") ? evalFor(game, ply, total, { mode: engMode, liveThink: c.think }) : undefined;
  paintEval(c, game, ev, engMode, flipped);
  setHTML(p.comment, commentHtmlForView(game, moves, ply, total, ann, engMode));
  p.result.style.display = game.termination ? "" : "none";
  setHTML(p.result, game.termination ? `<div class="who">Result</div>${esc(game.termination)}` : "");
  const cap = caption && caption.game === game.id ? caption.text : "";
  p.caption.style.display = cap ? "" : "none";
  setHTML(p.caption, (cap && caption.tag ? `<span class="cap-on">${esc(caption.tag)}</span>` : "") + esc(cap));
  updateMoves(c, game, ply, pinned, ann);
  updateThinking(c, game, ply, total, engMode);
  setHTML(p.nav, `<button data-nav="first" title="First position (Home)">|&lt;</button><button data-nav="prev" title="Previous move (Left arrow)">&lt;</button><button data-nav="next" title="Next move (Right arrow)">&gt;</button><button data-nav="last" title="Last move (End)">&gt;|</button>`
    + (pinned ? `<button data-nav="close">Back to live</button>` : "") + `<span class="ply">ply ${ply} / ${total}</span>`);
}
function shownGames() {
  const games = data.games || {};
  if (focusId) return games[focusId] ? [games[focusId]] : [];
  const rnd = (data.rounds || []).find(r => r.round === data.current_round);
  let shown = rnd ? rnd.pairings.map(p => games[p.game_id]).filter(Boolean) : [];
  if (selected && games[selected] && !shown.some(g => g.id === selected)) shown = [games[selected]].concat(shown.filter(g => isGameLive(g)));
  return shown;
}
function renderBoards() {
  const boards = document.getElementById("boards");
  document.body.classList.toggle("focus-mode", !!focusId);
  const shown = shownGames();
  const wait = waitNow();   // no game is live: the waiting card sits above the finished boards (alone on the stream)
  document.body.classList.toggle("waiting", !!wait);
  if (wait) setHTML(waitCard(), waitHtml(wait));
  const sig = shown.map(g => g.id).join(",") + "|" + (focusId || "") + (wait ? "|wait" : "");
  if (boards._sig !== sig) {
    boards._sig = sig;
    let nodes;
    if (shown.length || wait) {
      nodes = shown.map(g => cardFor(g.id).el);
      if (wait) nodes.unshift(waitCard());
    } else {
      const empty = document.createElement("div");
      empty.className = "empty card";
      empty.innerHTML = focusId ? `Game ${esc(focusId)} is not in this tournament yet. <button class="linkbtn" data-unfocus>Back to all boards</button>` : "Waiting for pairings...";
      nodes = [empty];
    }
    boards.replaceChildren(...nodes);
    // Re-attached cards lose their scroll offset: redraw their move lists once.
    for (const g of shown) { const c = cardFor(g.id); c.movesKey = null; c.moveTotal = undefined; restoreThinkScroll(c); }
  }
  // Hosted and offline: the clocks stop at the last update instead of running down to 0:00.
  const age = HOSTED ? stateAgeS() : null;
  const now = typeof age === "number" && age >= 90 && data.updated_epoch_ms ? Number(data.updated_epoch_ms) : Date.now();
  for (const g of shown) updateCard(cardFor(g.id), g, now);
  syncGridCards();
}
function syncGridCards() {
  if (STREAM) return;
  const boards = document.getElementById("boards");
  if (!boards) return;
  const list = Array.from(boards.children).filter(el => el.matches && el.matches(".card[data-game]"));
  const wide = [];
  for (const el of list) {
    const eligible = !el.classList.contains("focused") && list.length > 1;
    const isWide = eligible && el.getBoundingClientRect().width >= 530;
    el.classList.toggle("grid-wide", isWide);
    const c = cards.get(el.dataset.game);
    if (c && c.parts && c.parts.thinking) {
      const info = el.querySelector(".infocol");
      const lbSide = el.querySelector(".lb-side");
      const curParent = c.parts.thinking.parentElement;
      if (isWide && curParent !== el) {
        if (lbSide && lbSide.parentElement === el) el.insertBefore(c.parts.thinking, lbSide);
        else el.appendChild(c.parts.thinking);
        restoreThinkScroll(c);
      } else if (!isWide && info && curParent !== info) {
        info.appendChild(c.parts.thinking);
        restoreThinkScroll(c);
      }
    }
    if (isWide) wide.push(el);
    else el.style.removeProperty("--grid-think-h");
  }
  if (!wide.length) return;
  const tops = wide.map(el => Math.round(el.getBoundingClientRect().top + window.scrollY));
  const multiRow = Math.max(...tops) - Math.min(...tops) > 40;
  const extras = document.getElementById("extras");
  const extrasReserve = extras && !extras.hidden ? Math.min(extras.offsetHeight || 0, 64) : 0;
  for (const el of wide) {
    const bc = el.querySelector(".boardcol");
    if (!bc) continue;
    let h;
    if (multiRow) {
      h = 200;
    } else {
      const th = el.querySelector(":scope > .thinking .think-head");
      const bcBottom = bc.getBoundingClientRect().bottom + window.scrollY;
      const headH = th ? th.getBoundingClientRect().height : 32;
      const avail = Math.floor(window.innerHeight - bcBottom - headH - extrasReserve - 38);
      h = Math.max(150, Math.min(520, avail));
    }
    const prev = parseInt(el.style.getPropertyValue("--grid-think-h"), 10);
    if (!prev || Math.abs(prev - h) >= 2) el.style.setProperty("--grid-think-h", h + "px");
  }
}

// Stream mode: if the side column or the boards grow taller than the screen (bracket, long notes), shrink
// them to fit instead of cutting anything off (Chrome's zoom keeps layout and hit boxes consistent).
function fitStream() {
  for (const el of [document.getElementById("side"), document.getElementById("boards")]) {
    if (!el) continue;
    el.style.zoom = "";
    const room = el.clientHeight, need = el.scrollHeight;
    if (room > 0 && need > room + 1) el.style.zoom = Math.max(0.5, Math.floor(room / need * 1000) / 1000);
  }
}
function render() {
  if (STREAM) requestAnimationFrame(fitStream);
  renderLinks();
  renderArchiveBar();
  if (!data || !data.id) return;
  syncHumanGameHash();
  document.body.classList.toggle("archive", isArchive());
  document.body.classList.toggle("no-think", HOSTED && isArchive());
  const em = engineMatch(), fallbackTitle = em ? "Chess engine match" : "AI Chess Swiss";
  document.getElementById("title").textContent = data.title || fallbackTitle;
  document.title = (focusId && data.games && data.games[focusId] ? `${data.games[focusId].white} vs ${data.games[focusId].black} - ` : "") + (data.title || fallbackTitle);
  const cfg = data.config || {};
  const finished = data.finished;
  const fmt = fmtInfo();
  const koSize = (fmt && fmt.ko_size) || cfg.knockoutSize || 4;
  setHTML(document.getElementById("chips"), [
    stageChip(cfg),
    data.paused ? `<span class="chip" title="${esc(data.paused)}">Paused: a provider is unavailable; the game will be replayed</span>` : "",
    noClockMatch() ? `<span class="chip">No clock</span>`
      : `<span class="chip"><b>${Math.round((cfg.timeControlMs || 0) / 60000)} min${cfg.incrementMs ? " + " + Math.round(cfg.incrementMs / 1000) + " s" : ""}</b> per player</span>`,
    em ? "" : `<span class="chip"><b>${cfg.maxAttempts}</b> tries per move, then forfeit</span>`,
    em ? `<span class="chip">Match${matchGames() ? `, up to <b>${matchGames()}</b> games` : ""}</span>`
      : fmt ? `<span class="chip">Round robin, top <b>${koSize}</b> to the knockouts, Elo start <b>${cfg.startElo}</b></span>`
      : `<span class="chip">Swiss, Elo start <b>${cfg.startElo}</b>, K=${cfg.eloK}</span>`,
    isArchive() ? "" : `<span class="chip btn ${autoFocus ? "on" : ""}" data-toggle-autofocus title="${autoFocus ? `One live game: the camera stays on it. Several: it moves between them, ${Math.round(FOCUS_MIN_MS / 1000)} to ${Math.round(FOCUS_MAX_MS / 1000)} s each, following the commentary. Click a board yourself to stay on it.` : "Click to let the camera follow the live games and the commentary automatically"}">Auto-focus: <b>${autoFocus ? "on" : "off"}</b>${autoFocus && focusId && autoReason ? ` - ${esc(autoReason)}` : ""}</span>`,
    data.analysis_engine ? `<span class="chip btn ${analysisOn ? "on" : ""}" data-toggle-analysis title="Viewer-only engine analysis; the ${em ? "" : "AI "}players never see it">${esc(data.analysis_engine)} analysis: <b>${analysisOn ? "on" : "off"}</b></span>` : "",
    `<span class="chip btn ${soundOn ? "on" : ""}" data-toggle-sound title="A short click whenever a new move appears on a visible board">Move sound: <b>${soundOn ? "on" : "off"}</b></span>`,
    data.commentary ? `<span class="chip btn ${commentaryOn ? (needGesture ? "gesture" : "on") : ""}" data-toggle-commentary title="Spoken commentary: it moves between the leaders and the most interesting games; in focus mode it stays on the focused board">Commentary: <b>${commentaryOn ? (needGesture ? "click to start" : "on") : "muted"}</b></span>` : "",
    publishChip(),
  ].join(""));
  renderBanner();
  renderBoards();
  applySplit();
  const games = data.games || {};
  document.getElementById("standingsTitle").textContent = fmt ? "Round robin table (Elo)" : "Standings (Elo)";
  renderTicker();
  renderBracket();
  const rows = (data.standings || []).map(r => {
    const d = r.elo_delta || 0;
    return `<tr class="${r.rank === 1 && (r.played || 0) > 0 ? "rank1" : ""}"><td>${r.rank}</td><td class="player">${pn(r.name)}${ladderTag(r.name)}<span class="route">${esc(route(r.name))}</span>${ladderLine(r.name)}</td>`
      + `<td class="num"><b>${r.points}</b></td><td class="num">${Math.round(r.elo)} <span class="${d > 0 ? "up" : d < 0 ? "down" : ""}">${Math.round(d) ? (d > 0 ? "+" : "") + Math.round(d) : ""}</span></td>`
      + `<td class="num">${r.wins}/${r.draws}/${r.losses}</td><td class="num">${r.forfeits}</td><td class="num">${r.flags}</td><td class="num">${r.invalid_attempts}</td></tr>`;
  }).join("");
  renderAgents();
  setHTML(document.getElementById("standings"), `<table><thead><tr><th>#</th><th>Player</th><th class="num">Pts</th><th class="num">Elo</th><th class="num">W/D/L</th><th class="num" title="${em ? "Lost by forfeit, for example an illegal move" : "Lost by 3 invalid replies"}">Forf</th><th class="num" title="Lost on time">Flag</th><th class="num" title="Rejected replies">Bad</th></tr></thead><tbody>${rows}</tbody></table>`);
  setHTML(document.getElementById("rounds"), (data.rounds || []).slice().reverse().map(r => {
    const pairs = r.pairings.map(p => {
      const g = games[p.game_id] || {};
      const gLive = isGameLive(g);
      const gStopped = isGameAborted(g);
      const res = gLive ? `<span class="r live">LIVE</span>`
        : gStopped ? `<span class="r stopped">STOPPED</span>`
        : `<span class="r">${esc(g.result && g.result !== "*" ? g.result.replace("1/2-1/2", "½-½") : "-")}</span>`;
      const lbl = p.label ? `<span class="lbl">${esc(p.label)}${p.armageddon ? `<span class="a">ARMAGEDDON</span>` : ""}</span>` : "";
      return `<div class="pair ${selected === p.game_id ? "sel" : ""}" data-pick="${esc(p.game_id)}">${lbl}<span class="w">${pn(p.white)}</span>${res}<span class="b">${pn(p.black)}</span>`
        + (g.termination ? `<span class="why">${esc(g.termination)}</span>` : "") + `</div>`;
    }).join("");
    const title = r.label || (fmt && !r.stage ? `Round ${r.round} of ${fmt.rr_rounds || cfg.rounds}` : `Round ${r.round}`);
    const rStatus = r.status === "finished" ? "done" : (r.status === "aborted" || data.abandoned ? "stopped" : "playing");
    return `<div class="round"><div class="round-title"><span>${esc(title)}</span><span>${rStatus}</span></div>${pairs}${r.bye ? `<div class="bye">Bye: ${esc(r.bye)} (sits out this round${cfg.byePoints ? `, +${cfg.byePoints}` : ", no points"})</div>` : ""}</div>`;
  }).join("") || `<div class="empty">No rounds yet</div>`);
  const formatRules = fmt ? [
    `Round robin, everyone plays everyone once; top ${koSize} to the knockouts.`,
    "Points: 1 for a win, 0.5 for a draw, 0 for a loss. The round-robin table seeds the knockouts.",
    `Knockouts: semifinals 1 v ${koSize} and 2 v ${koSize - 1}, then the Final and a third-place match.`,
    `Knockout draw: an Armageddon decider with colours swapped; White ${clock(cfg.armageddonWhiteMs || 600000)}, Black ${clock(cfg.armageddonBlackMs || 450000)}, a draw counts as a Black win.`,
  ] : [
    "Points: 1 for a win, 0.5 for a draw, 0 for a loss or a bye.",
    "Swiss pairing: same score meets same score, no rematches, one bye each.",
  ];
  setHTML(document.getElementById("rules"), (em ? engineMatchRules() : [
    "Each AI picks every move itself: no tools, no code, no chess engine.",
    `${cfg.maxAttempts} replies per move; an illegal or broken reply is rejected with the reason, the third one forfeits the game.`,
    `${Math.round((cfg.timeControlMs || 0) / 60000)} minutes of model thinking time per player, ${cfg.incrementMs ? "+" + Math.round(cfg.incrementMs / 1000) + " s per move" : "no increment"}; the clock runs out = loss on time.`,
    "Every model thinks at High effort. Past the move cap (1.5x its time budget) its thinking stops, it gets all of that thinking back and gives its move. Running out of time is never an invalid reply.",
    ...formatRules,
    "Stockfish analysis is for viewers only: the AI players never see it.",
    data.annotation_engine ? "Move marks (?? ? ?! !) come from Stockfish 19 for viewers only." : "",
    "Thinking shows what each model chose to reveal while deciding: raw reasoning for most API models, summaries for GPT and Claude, search lines for Stockfish.",
  ]).filter(Boolean).map(x => `<li>${esc(x)}</li>`).join(""));
  syncCommentaryTarget();
}

// ---- engine match wording (see engineMatch) -----
function noClockMatch() { return engineMatch() && !Number((data.config || {}).timeControlMs); }
// Most games the match can have; 0 = unknown.
function matchGames() { return Number(data.games_total) || 0; }
// A round is a pair of games (uci-vijo-op) or one game (other engines).
function matchPairs() { return matchGames() > 0 && matchGames() === 2 * Number((data.config || {}).rounds); }
function matchRounds() { return Number((data.config || {}).rounds) || 0; }
function roundWord() { return engineMatch() && matchPairs() ? "Pair" : "Round"; }
function matchScoreLine() {
  return (data.standings || []).map(r => `<b>${esc(r.name)}</b>&nbsp;${esc(r.points ?? 0)}`).join(" - ");
}
// Plain text: render() escapes every line.
function engineMatchRules() {
  const cfg = data.config || {};
  return [
    "Two chess engines play each other.",
    ...data.players.filter(p => p.model).map(p => String(p.model).startsWith(p.name) ? `${p.model}.` : `${p.name}: ${p.model}.`),
    noClockMatch() ? "There is no clock."
      : `${Math.round(cfg.timeControlMs / 60000)} min per player, ${cfg.incrementMs ? "+" + Math.round(cfg.incrementMs / 1000) + " s per move" : "no increment"}; the clock runs out = loss on time.`,
    matchPairs() ? "Games come in pairs: both games start from the same opening, and the engines swap colours." : "",
    "Points: 1 for a win, 0.5 for a draw, 0 for a loss. An illegal move loses the game.",
    // tools/run_vijo_op_ladder.py, verdict(). Other engines have other rules.
    String(data.id || "").startsWith("vijo-op-") ? "Ladder: uci-vijo-op passes a depth when the results show with at least 99% likelihood that it is the stronger side, after 8 to 60 games." : "",
    data.analysis_engine || data.annotation_engine ? "The analysis and the move marks that this page adds are for viewers only: the players never see them." : "",
    "Thinking shows what each engine reports about its own search, such as depth, score and main line.",
  ];
}

// ---- round robin + knockouts (state fields "format", "stage", "knockout"; all optional) -----
function fmtInfo() { return data && data.format && typeof data.format === "object" ? data.format : null; }
function ko() { return data && data.knockout && typeof data.knockout === "object" ? data.knockout : null; }
function stageOf() { return data.stage || (data.finished ? "finished" : (fmtInfo() ? "round-robin" : "")); }
function pairingOf(gid) {
  for (const r of data.rounds || []) for (const p of r.pairings || []) if (p.game_id === gid) return { round: r, pairing: p };
  return null;
}
function isArmageddon(game, pairing) {
  if (!pairing && game && game.id) { const hit = pairingOf(game.id); pairing = hit ? hit.pairing : null; }
  return !!((game && game.armageddon) || (pairing && pairing.armageddon));
}
function crownSvg(cls, uid, dim) {
  const g = `crown-${uid}`;
  return `<svg class="${cls}" viewBox="0 0 64 54" aria-hidden="true"${dim ? ` opacity=".35"` : ""}><defs><linearGradient id="${g}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff3c4"/><stop offset=".55" stop-color="#f5b942"/><stop offset="1" stop-color="#b9780f"/></linearGradient></defs>`
    + `<path d="M6 19 L19 31 L32 9 L45 31 L58 19 L53 43 H11 Z" fill="url(#${g})" stroke="#8a5a06" stroke-width="1.6" stroke-linejoin="round"/>`
    + `<rect x="10" y="44" width="44" height="8" rx="2.5" fill="url(#${g})" stroke="#8a5a06" stroke-width="1.6"/>`
    + `<circle cx="6" cy="17" r="4.2" fill="url(#${g})" stroke="#8a5a06" stroke-width="1.4"/><circle cx="32" cy="7" r="4.6" fill="url(#${g})" stroke="#8a5a06" stroke-width="1.4"/><circle cx="58" cy="17" r="4.2" fill="url(#${g})" stroke="#8a5a06" stroke-width="1.4"/>`
    + `<circle cx="22" cy="48" r="2.3" fill="#ff5d5d"/><circle cx="32" cy="48" r="2.3" fill="#5b9dff"/><circle cx="42" cy="48" r="2.3" fill="#34c77b"/></svg>`;
}
function stageChip(cfg) {
  if (data.finished && data.abandoned) return `<span class="chip stopped">Stopped</span>`;
  const k = ko(), st = stageOf(), f = fmtInfo();
  if (k && k.champion) return `<span class="chip stage ko champ btn" data-show-champion title="Show the champion moment again">${crownSvg("ico", "chip")}Champion: <b>${pn(k.champion)}</b></span>`;
  if (f) {
    const rnd = (data.rounds || []).find(r => r.round === data.current_round);
    const armaLive = rnd && (rnd.pairings || []).some(p => p.armageddon && ((data.games || {})[p.game_id] || {}).status === "live");
    if (st === "semifinals" || st === "final") return `<span class="chip stage ko">${st === "final" ? "Final" : "Semifinals"}${armaLive ? " - Armageddon live" : ""}</span>`;
    if (st === "finished" || data.finished) return `<span class="chip done">Finished${data.winner ? ` - winner <b>${esc(data.winner)}</b>` : ""}</span>`;
    return `<span class="chip stage">Round robin - round <b>${data.current_round}</b> of ${f.rr_rounds || cfg.rounds}</span>`;
  }
  if (engineMatch()) {
    const max = matchRounds();
    return data.finished ? `<span class="chip done">Finished${data.winner ? ` - winner <b>${esc(data.winner)}</b>` : ""}</span>`
      : `<span class="chip live">${roundWord()} <b>${esc(data.current_round)}</b>${max ? ` of up to ${max}` : ""}</span>`;
  }
  return data.finished ? `<span class="chip done">Finished - winner <b>${esc(data.winner || "")}</b></span>` : `<span class="chip live">Round <b>${data.current_round}</b> of ${cfg.rounds}</span>`;
}
function matchGameList(m) {
  const ids = Array.isArray(m.games) ? m.games.slice() : [];
  for (const r of data.rounds || []) for (const p of r.pairings || []) if (p.match === m.id && !ids.includes(p.game_id)) ids.push(p.game_id);
  return ids.map(id => (data.games || {})[id]).filter(Boolean);
}
function seedOf(name) { const k = ko(); const s = k && (k.seeds || []).find(x => x.name === name); return s ? s.seed : ""; }
function loserOf(m) { return m && m.winner ? (m.winner === m.a ? m.b : m.a) : null; }
function bkRow(name, seed, tbd, m, games) {
  if (!name) return `<div class="bk-p"><span class="bk-seed">${seed || "-"}</span><span class="bk-name tbd">${esc(tbd)}</span><span class="bk-res"></span></div>`;
  const win = m && m.winner === name, out = m && m.winner && m.winner !== name;
  const res = games.filter(g => g.white === name || g.black === name).map(g => {
    const colour = g.white === name ? "White" : "Black";
    if (g.status === "live") return `<span class="lv" title="Playing now with ${colour}">${colour[0]}</span>`;
    if (!g.result || g.result === "*") return "";
    const sc = g.result === "1/2-1/2" ? "½" : ((g.result === "1-0") === (g.white === name) ? "1" : "0");
    return `<span class="${isArmageddon(g) ? "a" : ""}" title="${isArmageddon(g) ? "Armageddon decider" : "Game"} with ${colour}">${sc}</span>`;
  }).join("");
  return `<div class="bk-p ${win ? "win" : ""} ${out ? "out" : ""}"><span class="bk-seed" title="Seed">${seed || "-"}</span><span class="bk-name">${pn(name)}</span><span class="bk-res">${res}</span></div>`;
}
// o: { label, a, b, aSeed, bSeed, aTbd, bTbd, preview, cls }
function bkMatchHtml(m, o) {
  const games = m ? matchGameList(m) : [];
  const live = games.find(g => g.status === "live");
  const armaLive = live && isArmageddon(live);
  const arma = games.find(g => isArmageddon(g));
  let state = "", why = "";
  if (m && m.winner) {
    state = `<span class="bk-state won">${m.decided_by === "armageddon" ? "Won in Armageddon" : (m.stage === "semifinals" ? "Through" : "Won")}</span>`;
    if (arma && m.decided_by === "armageddon") why = arma.result === "1/2-1/2" ? `Armageddon drawn: ${m.winner} goes through on Black's draw odds` : `${m.winner} won the Armageddon decider`;
  } else if (armaLive) { state = `<span class="bk-state arma">Armageddon live</span>`; why = "Game 1 drawn: colours swapped, draw = Black wins"; }
  else if (live) state = `<span class="bk-state live">Live</span>`;
  else if (o.preview) state = `<span class="bk-state">Projected</span>`;
  else state = `<span class="bk-state">${games.length ? "Decider next" : "Up next"}</span>`;
  const shown = live || games.filter(g => (g.moves || []).length || g.status === "finished").slice(-1)[0];
  const cls = ["bk-match", o.cls || "", live ? "live" : "", armaLive ? "arma" : "", m && m.winner ? "done" : "", shown && !o.preview ? "click" : ""].filter(Boolean).join(" ");
  const attrs = shown && !o.preview ? ` data-bk-game="${esc(shown.id)}" title="${live ? "Watch this game" : "Show this game"}"` : "";
  return `<div class="${cls}"${attrs}><div class="bk-head"><span class="t">${esc(o.label)}</span>${state}</div>`
    + bkRow(o.a, o.aSeed, o.aTbd, m, games) + bkRow(o.b, o.bSeed, o.bTbd, m, games)
    + (why ? `<div class="bk-why">${esc(why)}</div>` : "") + `</div>`;
}
// The bracket as data: the side panel and the compact focus-mode bracket draw the same slots.
function bracketSlots() {
  const f = fmtInfo(), k = ko();
  if (!(k || (f && String(f.type || "").includes("knockout")))) return null;
  const out = { ko: !!k, champion: k && k.champion ? k.champion : null };
  if (k) {
    const ms = k.matches || [];
    const semis = ms.filter(m => m.stage === "semifinals");
    const sf1 = ms.find(m => m.id === "sf1") || semis[0] || null, sf2 = ms.find(m => m.id === "sf2") || semis[1] || null;
    const fin = ms.find(m => m.id === "final") || null, third = ms.find(m => m.id === "third") || null;
    const semi = (m, n) => ({ m, o: { label: (m && m.label) || `Semifinal ${n}`, a: m && m.a, b: m && m.b, aSeed: m && seedOf(m.a), bSeed: m && seedOf(m.b), aTbd: "To be decided", bTbd: "To be decided" } });
    const fa = fin ? fin.a : sf1 && sf1.winner, fb = fin ? fin.b : sf2 && sf2.winner;
    const ta = third ? third.a : loserOf(sf1), tb = third ? third.b : loserOf(sf2);
    out.sf1 = semi(sf1, 1); out.sf2 = semi(sf2, 2);
    out.fin = { m: fin, o: { label: "Final", cls: "bk-final", a: fa, b: fb, aSeed: seedOf(fa), bSeed: seedOf(fb), aTbd: "Winner of Semifinal 1", bTbd: "Winner of Semifinal 2" } };
    out.third = { m: third, o: { label: "Third place", a: ta, b: tb, aSeed: seedOf(ta), bSeed: seedOf(tb), aTbd: "Loser of Semifinal 1", bTbd: "Loser of Semifinal 2" } };
  } else {
    const cfg = data.config || {};
    const size = f.ko_size || 4, rr = f.rr_rounds || cfg.rounds;
    const rows = (data.standings || []).slice().sort((a, b) => (a.rank || 99) - (b.rank || 99));
    const played = rows.some(r => (r.played || 0) > 0);
    const done = (data.rounds || []).filter(r => !r.stage && r.status === "finished").length;
    const nm = i => (played && rows[i] ? rows[i].name : null);
    out.note = played ? `Projected only: who would meet if the round robin ended now (after ${done} of ${rr} rounds). It changes after every game; the real semifinals (1 v ${size}, 2 v ${size - 1}) start after round ${rr}.`
      : `The top ${size} of the round robin meet here: 1 v ${size} and 2 v ${size - 1}.`;
    out.short = played ? `Projected if it ended now (after round ${done} of ${rr})` : `Top ${size} of the round robin`;
    out.sf1 = { m: null, o: { label: "Semifinal 1", preview: true, a: nm(0), b: nm(size - 1), aSeed: 1, bSeed: size, aTbd: "Seed 1", bTbd: `Seed ${size}` } };
    out.sf2 = { m: null, o: { label: "Semifinal 2", preview: true, a: nm(1), b: nm(size - 2), aSeed: 2, bSeed: size - 1, aTbd: "Seed 2", bTbd: `Seed ${size - 1}` } };
    out.fin = { m: null, o: { label: "Final", preview: true, cls: "bk-final", aTbd: "Winner of Semifinal 1", bTbd: "Winner of Semifinal 2" } };
    out.third = null;
  }
  return out;
}
function renderBracket() {
  const card = document.getElementById("bracketCard");
  const sl = bracketSlots();
  // The page reads the road to the final across the top; the stream keeps it in the side column (one screen).
  const sideShows = !!sl && STREAM;
  if (card.hidden === sideShows) card.hidden = !sideShows;
  document.getElementById("side").classList.toggle("ko-first", !!(sl && sl.ko));
  const top = document.getElementById("topBracket"), topBox = document.getElementById("bracketTop");
  if (top && topBox) {
    top.hidden = !sl;
    setHTML(topBox, sl ? miniBracketHtml(focusId || selected || null) : "");
  }
  if (!sl) return;
  document.getElementById("bracketTitle").textContent = sl.ko ? "Knockout bracket" : "Road to the final (projected)";
  const champ = sl.champion ? `<div class="bk-champ won">${crownSvg("", "bk")}<span><span class="bk-head" style="justify-content:center;margin:0">Champion</span><b>${esc(sl.champion)}</b></span></div>`
    : `<div class="bk-champ">${crownSvg("", "bk", true)}<span>Champion: to be crowned</span></div>`;
  const html = (sl.note ? `<div class="bk-note">${esc(sl.note)}</div>` : "")
    + `<div class="bk-semis">${bkMatchHtml(sl.sf1.m, sl.sf1.o)}${bkMatchHtml(sl.sf2.m, sl.sf2.o)}</div><div class="bk-join"></div>`
    + bkMatchHtml(sl.fin.m, sl.fin.o) + champ
    + (sl.third ? `<div class="bk-third">${bkMatchHtml(sl.third.m, sl.third.o)}</div>` : "");
  setHTML(document.getElementById("bracket"), html);
}
// The compact road to the final that reads across the top of the page (and the same slots the side panel
// draws). `curId` marks the match the focused board belongs to.
function miniMatch(m, o, curId) {
  const games = m ? matchGameList(m) : [];
  const live = games.find(g => g.status === "live");
  const armaLive = live && isArmageddon(live);
  const arma = games.some(g => isArmageddon(g));
  let state;
  if (m && m.winner) state = `<span class="won">${m.decided_by === "armageddon" ? "Won in Armageddon" : (m.stage === "semifinals" ? "Through" : "Won")}</span>`;
  else if (armaLive) state = `<span class="arma">Armageddon live</span>`;
  else if (live) state = `<span class="live">Live</span>`;
  else if (arma) state = `<span class="arma">Armageddon next</span>`;
  else state = `<span>${o.preview ? "Projected" : (games.length ? "Decider next" : "Up next")}</span>`;
  const shown = live || games.filter(g => (g.moves || []).length || g.status === "finished").slice(-1)[0];
  const here = !!curId && games.some(g => g.id === curId);
  const click = shown && !o.preview && shown.id !== curId;
  const row = (name, seed, tbd) => {
    tbd = String(tbd || "").replace(/^(Winner|Loser) of Semifinal (\d)$/, (x, w, n) => `${w}, semi ${n}`);
    if (!name) return `<div class="mb-p"><span class="bk-seed">${seed || "-"}</span><span class="mb-n tbd">${esc(tbd)}</span></div>`;
    const win = m && m.winner === name, out = m && m.winner && m.winner !== name;
    return `<div class="mb-p ${win ? "win" : ""} ${out ? "out" : ""}"><span class="bk-seed">${seed || "-"}</span><span class="mb-n">${pn(name)}</span></div>`;
  };
  const cls = ["mb-m", o.label === "Third place" ? "third" : "", live ? "live" : "", armaLive ? "arma" : "", m && m.winner ? "done" : "", here ? "here" : "", click ? "click" : ""].filter(Boolean).join(" ");
  const attrs = click ? ` data-bk-game="${esc(shown.id)}" title="${live ? "Watch this game" : "Show this game"}"` : "";
  return `<div class="${cls}"${attrs}><div class="mb-h"><span class="t">${esc(o.label)}</span>${state}</div>`
    + row(o.a, o.aSeed, o.aTbd) + row(o.b, o.bSeed, o.bTbd) + `</div>`;
}
function miniBracketHtml(curId) {
  const sl = bracketSlots();
  if (!sl) return "";
  const champ = sl.champion ? `<div class="mb-m mb-champ won">${crownSvg("", "mb")}<span class="mb-h"><span class="t">Champion</span></span><b>${esc(sl.champion)}</b></div>`
    : `<div class="mb-m mb-champ">${crownSvg("", "mb", true)}<span class="mb-h"><span class="t">Champion</span></span><span class="tbd">To be crowned</span></div>`;
  return `<div class="mb-title"><span>${sl.ko ? "Knockout bracket" : "Road to the final (projected)"}</span>${sl.short ? `<span class="mb-note">${esc(sl.short)}</span>` : ""}</div><div class="mb-grid">`
    + miniMatch(sl.sf1.m, sl.sf1.o, curId) + miniMatch(sl.sf2.m, sl.sf2.o, curId) + miniMatch(sl.fin.m, sl.fin.o, curId)
    + (sl.third ? miniMatch(sl.third.m, sl.third.o, curId) : "") + champ + `</div>`;
}

// Standings strip in the sticky header, for layouts where the full table is not on screen.
function renderTicker() {
  const rows = (data.standings || []).slice().sort((a, b) => (a.rank || 99) - (b.rank || 99));
  const f = fmtInfo(), size = f ? (f.ko_size || (data.config || {}).knockoutSize || 4) : 0;
  const fg = focusId && data.games ? data.games[focusId] : null;
  const html = rows.length ? `<span class="tk-h">Standings</span>` + rows.map((r, i) =>
    `<span class="tk${size && i < size ? " zone" : ""}${fg && (r.name === fg.white || r.name === fg.black) ? " me" : ""}"><i>${r.rank || i + 1}</i>${pn(r.name)}<b>${esc(r.points ?? 0)}</b></span>`).join("") : "";
  setHTML(document.getElementById("ticker"), html);
}

// Compact leaderboard for focus mode: the round-robin table (final once the knockouts start).
function leaderboardHtml(game) {
  const rows = (data.standings || []).slice().sort((a, b) => (a.rank || 99) - (b.rank || 99));
  if (!rows.length) return "";
  const f = fmtInfo(), k = ko();
  const size = f ? (f.ko_size || (data.config || {}).knockoutSize || 4) : 0;
  const seeds = {};
  if (k) for (const sd of k.seeds || []) seeds[sd.name] = sd.seed;
  const title = k ? "Round robin table (final)" : (f ? "Leaderboard" : "Standings");
  const note = k ? "Seeds S1 to S" + size : (f ? `Top ${size} go to the knockouts` : "");
  let html = `<div class="lb-title"><span>${esc(title)}</span>${note ? `<span class="n">${esc(note)}</span>` : ""}</div>`
    + `<div class="lb-list"><div class="lb-r lb-head"><span class="lb-k">#</span><span>Player</span><span class="lb-p">Pts</span><span class="lb-e">Elo</span></div>`;
  rows.forEach((r, i) => {
    const side = r.name === game.white ? "w" : r.name === game.black ? "b" : "";
    const d = Math.round(r.elo_delta || 0);
    const seed = seeds[r.name] ? `<span class="sd" title="Knockout seed ${seeds[r.name]}">S${seeds[r.name]}</span>` : "";
    const crown = k && k.champion === r.name ? crownSvg("cr", "lb" + i) : "";
    const ll = ladderLine(r.name);
    html += `<div class="lb-r ${side ? "me" : ""} ${size && i < size ? "zone" : ""}"${side ? ` title="Playing ${side === "w" ? "White" : "Black"} in this game"` : ""}>`
      + `<span class="lb-k">${r.rank || i + 1}</span><span class="lb-n"><span class="lb-name-row">${side ? `<span class="dot ${side}"></span>` : ""}${pn(r.name)}${ladderTag(r.name)}${seed}${crown}</span>${ll}</span>`
      + `<span class="lb-p">${esc(r.points ?? 0)}</span><span class="lb-e">${r.elo ? Math.round(r.elo) : ""}<i class="${d > 0 ? "up" : d < 0 ? "down" : ""}">${d ? (d > 0 ? "+" : "") + d : ""}</i></span></div>`;
    if (size && i === size - 1 && rows.length > size) html += `<div class="lb-cut">&uarr; knockout zone</div>`;
  });
  return html + `</div>`;
}

// ---- auto-focus: which board the camera shows ----------------------------------------------------
// chooseFocus is pure (the tests run it in node). s = {now, current, since, currentLiveAt, clip, minMs, maxMs,
// lingerMs, freshMs, live: [{id, board, movedAt, event, shownAt}]}. It returns {id, why}: id null = all
// boards; why "" = keep the reason already shown. One live game: that board until it ends. Two or more:
// at least minMs per board, never more than maxMs; inside that the commentary's board wins, then a fresh
// check, capture or mistake; the next board is the one unseen longest (fresh events first).
// FOCUS-CHOOSER-START
function chooseFocus(s) {
  const live = s.live || [];
  const cur = s.current ? live.find(g => g.id === s.current) || null : null;
  const fresh = g => s.now - (g.movedAt || 0) < s.freshMs;
  const lingering = !!s.current && !cur && s.now - (s.currentLiveAt || 0) < s.lingerMs;
  if (lingering) return { id: s.current, why: "the result" };   // a game that just ended: show its result first
  if (!live.length) return { id: null, why: "" };
  if (live.length === 1) return { id: live[0].id, why: "the only game still playing" };
  const clip = s.clip ? live.find(g => g.id === s.clip) || null : null;
  const pick = cands => {
    const rank = g => (s.now - (g.shownAt || 0) >= live.length * s.maxMs ? 0 : fresh(g) && g.event ? 1 : fresh(g) ? 2 : 3);
    const best = cands.slice().sort((a, b) => rank(a) - rank(b) || (a.shownAt || 0) - (b.shownAt || 0)
      || (a.board || 0) - (b.board || 0) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))[0];
    const why = fresh(best) && best.event ? `a fresh ${best.event}` : fresh(best) ? "a fresh move" : "rotating the live boards";
    return { id: best.id, why };
  };
  if (!cur) return clip ? { id: clip.id, why: "following the commentary" } : pick(live);
  const held = s.now - (s.since || 0);
  const others = live.filter(g => g.id !== cur.id);
  if (held >= s.maxMs) {                              // hard cap while another game is live
    return clip && clip.id !== cur.id ? { id: clip.id, why: "following the commentary" } : pick(others);
  }
  if (held < s.minMs) return { id: cur.id, why: "" };   // no flicker
  if (clip) return { id: clip.id, why: "following the commentary" };
  const hot = others.filter(g => fresh(g) && g.event);
  if (hot.length && !(fresh(cur) && cur.event)) return pick(hot);
  return { id: cur.id, why: "" };
}
// FOCUS-CHOOSER-END
function lastMoveAt(game, now) {
  const n = (game.moves || []).length;
  const seen = moveSeen[game.id];
  if (!seen || seen.n !== n) moveSeen[game.id] = { n, at: seen ? now : 0 };   // first sight: age unknown, not fresh
  if (!n) return 0;
  const t = game.thinking && Number(game.thinking.since_epoch_ms);   // the side to move started thinking = the last move
  return t ? t - serverSkewMs : moveSeen[game.id].at;
}
function boardEvent(game) {
  const moves = game.moves || [], n = moves.length;
  if (!n) return "";
  const mark = ((data.annotations || {})[game.id] || {})[n];
  if (mark === "??") return "blunder";
  if (mark === "?") return "mistake";
  const san = String(moves[n - 1].san || "");
  return san.includes("#") ? "checkmate" : san.includes("+") ? "check" : san.includes("x") ? "capture" : "";
}
function autoTick() {
  if (isArchive()) return;
  if (!autoFocus || !data || !data.games || tour || (focusId && focusPinned) || (selected && replayPly !== null)) return;
  const now = Date.now(), games = data.games;
  const live = Object.values(games).filter(g => g.status === "live")
    .map(g => ({ id: g.id, board: g.board || 0, movedAt: lastMoveAt(g, now), event: boardEvent(g), shownAt: shownAt[g.id] || 0 }));
  const current = focusId && games[focusId] ? focusId : null;
  if (current && games[current].status === "live") focusLiveAt = now;
  if (current) shownAt[current] = now;
  const clip = clipPlaying && caption && caption.game ? caption.game : null;
  const pick = chooseFocus({ now, current, since: focusSince, currentLiveAt: focusLiveAt, live, clip,
    minMs: FOCUS_MIN_MS, maxMs: FOCUS_MAX_MS, lingerMs: FOCUS_LINGER_MS, freshMs: FOCUS_FRESH_MS });
  if (pick.why) autoReason = pick.why;
  if (pick.id === focusId) return;
  focusSince = now;
  if (pick.id) { shownAt[pick.id] = now; focusLiveAt = now; }
  focusLog.push({ t: now, id: pick.id, why: pick.why, live: live.map(g => g.id) });
  if (focusLog.length > 300) focusLog.splice(0, focusLog.length - 300);
  setFocus(pick.id, { auto: true });
}
// The other live boards beside the focused one: viewers see that the camera moves between them.
// Two parts so the countdown can tick without redrawing the small boards.
function liveOthers(curId) {
  return Object.values(data.games || {}).filter(g => g.status === "live" && g.id !== curId).sort((a, b) => (a.board || 0) - (b.board || 0));
}
function liveStripHead(curId, now) {
  const games = data.games || {};
  if (!liveOthers(curId).length) {
    const live = games[curId] && games[curId].status === "live";
    return `<div class="ls-title"><span>Auto-focus</span><span class="n">${live ? "the only game still playing: the camera stays here until it ends" : "no other game is playing"}</span></div>`;
  }
  const held = Math.max(0, now - focusSince);
  const left = Math.max(0, Math.ceil((FOCUS_MAX_MS - held) / 1000));
  const pct = Math.min(100, held / FOCUS_MAX_MS * 100).toFixed(0);
  return `<div class="ls-title"><span>Also live</span><span class="n">the camera moves on within ${left} s</span></div><div class="ls-bar"><i style="width:${pct}%"></i></div>`;
}
function liveStripGrid(curId) {
  return liveOthers(curId).map(g => {
    const moves = g.moves || [], n = moves.length;
    const air = clipPlaying && caption && caption.game === g.id;
    return `<div class="ls-g ${air ? "air" : ""}" data-focus="${esc(g.id)}" title="Show this board">`
      + `<div class="board ls-b">${boardHtml(fenBoard(g.fen), n ? moves[n - 1].uci : null, isBoardFlipped(g))}</div>`
      + `<div class="ls-t"><span class="ls-n">${esc(g.white || "")}</span><span class="ls-v">vs</span><span class="ls-n">${esc(g.black || "")}</span>`
      + `<span class="ls-m">${air ? "on commentary" : `move ${Math.floor(n / 2) + 1}`}</span></div></div>`;
  }).join("");
}

// ---- opening hook: a 6 second title card --------------------------------------------------
let polls = 0;
let introEl = null, introDone = false, introTimer = null;
function maybeIntro() {
  if (introDone || !data || !data.id) return;
  const games = Object.values(data.games || {});
  const anyFinished = games.some(g => g.status === "finished");
  const started = games.some(g => g.status === "live" && (g.moves || []).length > 0);
  if (introForced || (!anyFinished && started)) showIntro();
  else if (anyFinished) introDone = true;
}
function showIntro() {
  introDone = true;
  const cfg = data.config || {}, f = fmtInfo();
  const em = engineMatch();
  const names = (data.players || []).map(p => p.name).filter(Boolean);
  const steps = em ? [["", matchGames() ? `Match: up to ${matchGames()} games` : "Match"], ["ko", matchPairs() ? "Same opening twice, colours swapped" : "Most points wins"]]
    : f ? [["", `Round robin: ${f.rr_rounds || cfg.rounds} rounds`], ["ko", `Top ${f.ko_size || 4}: semifinals`], ["ko", "Final"], ["arma", "Draw? Armageddon decides"]]
    : [["", `Swiss: ${cfg.rounds || ""} rounds`], ["ko", "Most points takes the crown"]];
  const fmtHtml = steps.map(([cls, t], i) => (i ? `<span class="arr" style="--i:${i * 2 - 1}">&rarr;</span>` : "") + `<span class="${cls}" style="--i:${i * 2}">${esc(t)}</span>`).join("");
  const grid = names.map((nm, i) => {
    const dx = (i % 2 ? 1 : -1) * (30 + (i * 17) % 40), dy = ((i * 37) % 70) - 35, r = ((i * 53) % 50) - 25;
    return `<div class="intro-p" style="--i:${i};--dx:${dx}vw;--dy:${dy}vh;--r:${r}deg">${pn(nm)}</div>`;
  }).join("");
  const el = document.createElement("div");
  el.className = "intro";
  el.dataset.intro = "";
  el.setAttribute("role", "dialog");
  el.setAttribute("aria-label", `${em ? "Match" : "Tournament"} intro, click or press Escape to skip`);
  el.innerHTML = `<div class="intro-kicker">${esc(data.title || (em ? "Chess engine match" : "AI Chess"))}</div>`
    + (em ? `<h2 class="intro-head"><span class="a">2 engines.</span> <span class="b">1 match.</span></h2>`
      : `<h2 class="intro-head"><span class="a">${names.length ? names.length + " AIs." : "The AIs."}</span> <span class="b">1 crown.</span></h2>`)
    + `<div class="intro-grid">${grid}</div><div class="intro-fmt">${fmtHtml}</div><div class="intro-skip">Click or press Esc to skip</div><div class="intro-bar"></div>`;
  document.body.appendChild(el);
  introEl = el;
  introTimer = setTimeout(hideIntro, 6000);
}
function hideIntro() {
  if (!introEl) return;
  clearTimeout(introTimer);
  const el = introEl;
  introEl = null;
  el.classList.add("leaving");
  setTimeout(() => el.remove(), 380);
}

// ---- director: time-lapse tours of every board ---------------------------------------------------
// The host only speaks when something matters. After TOUR_QUIET_S seconds without a line, or every
// TOUR_EVERY_MS, the page visits every live board for TOUR_DWELL_MS each under a "time lapse" ribbon
// (the recorder plays these spans TOUR_SPEED times faster), the host is held, and afterwards it sums up
// what changed. Events for the recorder go out as "acl-director" window events.
// ?tourDwell=<ms>&tourEvery=<ms> shorten the tour for testing.
const TOUR_SPEED = 10, TOUR_DWELL_MS = Number(params.get("tourDwell")) || 30000, TOUR_EVERY_MS = Number(params.get("tourEvery")) || 360000;
const TOUR_QUIET_S = 18, TOUR_MIN_BOARDS = 3;
const TOUR_PENDING_MAX_MS = 45000;
let tour = null;               // { ids, i, dwellAt, why }
let tourPending = false;       // a tour is due: the line playing now finishes, then the tour starts
let tourPendingAt = 0;
let lastTourEnd = 0;
let roundSeen = null, roundSeenAt = Date.now();
let quietS = 0;                // seconds the host reports it has had nothing to say
function director(detail) {
  try { window.dispatchEvent(new CustomEvent("acl-director", { detail })); } catch (e) { /* ignore */ }
}
function tourBoards() {
  return Object.values(data.games || {}).filter(g => g.status === "live" && (g.moves || []).length > 0)
    .sort((a, b) => (a.board || 0) - (b.board || 0)).map(g => g.id);
}
function tourReady() {
  return autoFocus && !(focusId && focusPinned) && !introEl && !rcardEl && !needGesture && document.getElementById("champOverlay").hidden;
}
function directorTick() {
  if (!data || !data.id) return;
  if (data.current_round !== roundSeen) { roundSeen = data.current_round; roundSeenAt = Date.now(); }
  // The public page and the live stream never tour: the time lapse is a recorder feature (sped up afterwards).
  if (HOSTED || STREAM) { tourPending = false; return; }
  if (tour) { runTour(); return; }
  const ids = tourBoards();
  if (!tourReady() || ids.length < TOUR_MIN_BOARDS || !stateMoving()) { tourPending = false; return; }
  const now = Date.now();
  const due = now - Math.max(lastTourEnd, roundSeenAt) >= TOUR_EVERY_MS;
  const quiet = !!(data.commentary && commentaryOn) && quietS >= TOUR_QUIET_S && !clipPlaying && !commentaryQueue.length;
  if (!due && !quiet) { tourPending = false; return; }
  if (clipPlaying) {                                       // let the line finish; no new line starts meanwhile
    if (!tourPending) { tourPending = true; tourPendingAt = now; }
    if (now - tourPendingAt < TOUR_PENDING_MAX_MS) return;
  }
  startTour(ids, quiet ? "quiet" : "due");
}
function startTour(ids, why) {
  tour = { ids, i: 0, dwellAt: Date.now(), why };
  tourPending = false;
  if (!HOSTED) fetch(`${API_BASE}/api/commentary/tour?on=1`, { method: "POST", cache: "no-store" }).catch(() => {});
  director({ k: "tour", a: "start", speed: TOUR_SPEED, boards: ids, why });
  tourShow(0);
}
function tourShow(i) {
  tour.i = i;
  tour.dwellAt = Date.now();
  const id = tour.ids[i];
  autoReason = "time lapse tour";
  focusSince = Date.now();
  setFocus(id, { auto: true });
  director({ k: "tour", a: "board", game: id, n: i + 1, of: tour.ids.length });
  renderRibbon();
}
function runTour() {
  if (!tourReady()) { endTour("interrupted"); return; }
  if (Date.now() - tour.dwellAt < TOUR_DWELL_MS) { renderRibbon(); return; }
  let i = tour.i + 1;
  while (i < tour.ids.length && (data.games[tour.ids[i]] || {}).status !== "live") i++;
  if (i >= tour.ids.length) { endTour("done"); return; }
  tourShow(i);
}
function endTour(why) {
  if (!tour) return;
  tour = null;
  lastTourEnd = Date.now();
  focusSince = Date.now() - FOCUS_MIN_MS;   // auto-focus may move on at once
  if (!HOSTED) fetch(`${API_BASE}/api/commentary/tour?on=0`, { method: "POST", cache: "no-store" }).catch(() => {});
  director({ k: "tour", a: "end", why });
  renderRibbon();
}
function renderRibbon() {
  const el = document.getElementById("lapse");
  if (!tour) { el.hidden = true; return; }
  const g = (data.games || {})[tour.ids[tour.i]] || {};
  const pct = Math.min(100, (Date.now() - tour.dwellAt) / TOUR_DWELL_MS * 100);
  el.hidden = false;
  setHTML(el, `<span class="ff">&raquo;&raquo;</span><span>TIME LAPSE x${TOUR_SPEED}</span><span class="of">Board ${tour.i + 1} of ${tour.ids.length}</span>`
    + `<span class="names">${esc(g.white || "")} vs ${esc(g.black || "")}</span><span class="bar"><i style="width:${pct.toFixed(0)}%"></i></span>`);
}

// ---- round preview and round results ---------------------------------------------------------
// Every round robin round opens with a preview card (pairings, the match of the round, the table)
// and closes with a results card (results, the new table, the next round's headline match). The
// card closes automatically after 2 s.
const roundCardForced = (location.hash.match(/(?:^#|[#&])round-(intro|results)\b/) || [])[1] || "";
const roundCardsShown = new Set();
let rcardEl = null, rcardKey = "", rcardTimer = null, rcardShownAt = 0, rcardMode = "", rcardRound = 0;
const RCARD_MIN_MS = 2000, RCARD_WAIT_MS = 2000, RCARD_MAX_MS = 2000;
const heardEvents = new Set();   // host lines (event keys) that started playing on this page
let serverSkewMs = 0;         // server clock minus this page's clock
function rrRounds() { return (data.rounds || []).filter(r => !r.stage); }
function stateMoving() { const age = stateAgeS(); return typeof age === "number" ? age < 240 : true; }

// ---- state freshness, hosted banner and publish chip ---------------------------------------------
// The hosted page can show a state that is hours old (the laptop that runs the tournament is off), so
// the age keeps growing between answers: state_age_s from the last answer + the time since it arrived.
let stateAt = 0;              // when the last /api/tournament answer arrived (this page's clock)
let feedFailed = false;       // hosted: the last poll got no answer (relay or function unreachable)
function stateAgeS() {
  if (!data || typeof data.state_age_s !== "number") return null;
  return HOSTED && stateAt ? data.state_age_s + (Date.now() - stateAt) / 1000 : data.state_age_s;
}
function lastUpdateText() {
  let ms = Number(data && data.updated_epoch_ms) || 0;
  if (!ms && data && data.updated_at) ms = Date.parse(data.updated_at) || 0;
  if (!ms) return "an unknown time";
  const d = new Date(ms);
  try { return d.toLocaleString([], { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }); }
  catch (e) { return d.toLocaleString(); }
}
function humanAgeText(sec) {
  const s = Math.max(0, Math.floor(Number(sec) || 0));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${s % 60}s`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ${m % 60}m`;
  const d = Math.floor(h / 24);
  return `${d}d ${h % 24}h`;
}
function renderBanner() {
  const el = document.getElementById("hostedBanner");
  if (!el) return;
  const bs = data && data.backend_status && typeof data.backend_status === "object" ? data.backend_status : null;
  const isStopped = !!(data && data.id && data.finished && data.abandoned);
  const isRetrying = !!(data && data.id && !data.finished && bs && bs.state === "retrying");
  if (!HOSTED && !isStopped && !isRetrying) {
    el.style.display = "none";
    return;
  }
  if (archiveId && (!data || isArchive())) {
    el.style.display = "none";   // an earlier tournament has its own bar
    return;
  }
  el.style.display = "";
  let cls, msg;
  const k = data && data.id ? ko() : null;
  const champ = (k && k.champion) || (data && data.winner) || "";
  if (isStopped) {
    cls = "stopped";
    msg = `<b>${engineMatch() ? "Match" : "Tournament"} stopped</b> - ` + esc(data.stop_reason || (bs && bs.reason) || "backend disconnected");
  } else if (isRetrying) {
    cls = "retrying";
    const rem = Math.max(0, Math.ceil((Number(bs.next_retry_epoch_ms || 0) - (Date.now() + serverSkewMs)) / 1000));
    msg = "<b>Retrying " + esc(bs.player || "backend") + "</b> (" + esc(bs.reason || "disconnected") + ") - attempt "
      + esc(bs.attempt || 1) + "/" + esc(bs.max_attempts || 1)
      + (rem > 0 ? ", next retry in " + rem + "s" : ", retrying now...");
  } else if (data && data.id && data.finished && champ) {
    cls = "final"; msg = `<b>Final result</b> - ${engineMatch() ? "winner" : "champion"} ${esc(champ)}`;
  } else if (!data || !data.id) {
    cls = feedFailed ? "off" : "connecting";
    msg = feedFailed ? "Offline: the tournament feed cannot be reached right now" : "Connecting to the tournament...";
  } else {
    let age = stateAgeS();
    if (age === null && data && data.updated_epoch_ms) {
      age = Math.max(0, (Date.now() + serverSkewMs - Number(data.updated_epoch_ms)) / 1000);
    }
    if (typeof age === "number" && age < 90) { cls = "live"; msg = `Live from the ${engineMatch() ? "match" : "tournament"}`; }
    else {
      cls = "off";
      const ageLabel = typeof age === "number" ? humanAgeText(age) : "";
      msg = ageLabel
        ? `Offline / stalled: no updates for ${esc(ageLabel)} (last update ${esc(lastUpdateText())})`
        : `Offline / stalled: last update ${esc(lastUpdateText())}`;
    }
  }
  const name = `hosted-banner ${cls}`;
  if (el.className !== name) el.className = name;
  const hear = data && data.commentary && commentaryOn && needGesture ? `<span class="hear"><span class="wide">Commentary is on - click anywhere to hear it</span><span class="narrow">Tap to hear the commentary</span></span>` : "";
  setHTML(el, `<span class="dot" aria-hidden="true"></span><span class="msg">${msg}</span>${hear}`);
}
function publishChip() {
  const p = !HOSTED && data ? data.publish : null;
  if (!p || typeof p !== "object") return "";
  const age = typeof p.push_age_s === "number" ? p.push_age_s : null;
  const live = !!(p.ok && p.relay_up && (age === null || age < 90));
  const bits = [];
  if (age !== null) bits.push(`last state push ${Math.round(age)} s ago`);
  if (typeof p.clips_pushed === "number") bits.push(`${p.clips_pushed} clips pushed`);
  if (p.error) bits.push(`error: ${p.error}`);
  const title = (live ? "The public page is receiving this tournament" : "The public page is not receiving updates") + (bits.length ? ` (${bits.join(", ")})` : "");
  const inner = `Published: <b>${live ? "live" : "offline"}</b>`;
  const cls = `chip pub ${live ? "live" : "off"}`;
  return p.url ? `<a class="${cls}" href="${esc(p.url)}" target="_blank" rel="noopener" title="${esc(title)}">${inner}</a>`
    : `<span class="${cls}" title="${esc(title)}">${inner}</span>`;
}
function maybeRoundCard() {
  if (!data || !data.id || introEl || rcardEl) return;
  const games = data.games || {}, rr = rrRounds();
  const tourOnly = !!tour;           // a tour in progress gives way to a results card, never to a preview
  const cur = rr.find(r => r.round === data.current_round);
  if (roundCardForced && !roundCardsShown.has("forced")) {
    roundCardsShown.add("forced");
    const done = rr.filter(r => r.status === "finished");
    if (roundCardForced === "results" && done.length) showRoundCard("results", done[done.length - 1]);
    else if (cur) showRoundCard("intro", cur);
    return;
  }
  // Results first: the round that just ended (seen live, not on a page opened long after).
  const fin = rr.filter(r => r.status === "finished");
  const last = fin[fin.length - 1];
  if (last && !roundCardsShown.has("recap-" + last.round)) {
    const ends = (last.pairings || []).map(p => Date.parse((games[p.game_id] || {}).end || "")).filter(x => !isNaN(x));
    const ago = ends.length ? Date.now() + serverSkewMs - Math.max(...ends) : Infinity;
    if (ago < 300000 && polls > 1) { roundCardsShown.add("recap-" + last.round); endTour("round over"); showRoundCard("results", last); return; }
    if (ago >= 300000) roundCardsShown.add("recap-" + last.round);
  }
  if (cur && cur.round > 1 && !roundCardsShown.has("round-" + cur.round)) {
    const rg = (cur.pairings || []).map(p => games[p.game_id] || {});
    const anyDone = rg.some(g => g.status === "finished");
    const maxPly = Math.max(0, ...rg.map(g => (g.moves || []).length));
    if (anyDone || maxPly > 30) { roundCardsShown.add("round-" + cur.round); return; }   // joined mid round
    if (tourOnly) return;
    // The first move of the round, not its pairing: a round paired and then paused is not previewed.
    if (stateMoving() && maxPly >= 1 && rg.some(g => g.status === "live")) { roundCardsShown.add("round-" + cur.round); showRoundCard("intro", cur); return; }
  }
  maybeKoCard();
}
// Knockouts: one card when the semifinals start and one for the final (and third place game).
function maybeKoCard() {
  const k = ko(), stage = data.stage;
  if (!k || (stage !== "semifinals" && stage !== "final") || roundCardsShown.has("ko-" + stage) || tour) return;
  const games = data.games || {};
  const ms = (k.matches || []).filter(m => m.stage === stage);
  const gs = ms.flatMap(m => m.games || []).map(id => games[id] || {});
  if (!gs.length) return;
  const maxPly = Math.max(0, ...gs.map(g => (g.moves || []).length));
  if (maxPly < 1 && gs.every(g => g.status !== "finished")) return;       // wait for the first move
  roundCardsShown.add("ko-" + stage);
  if (maxPly <= 30 && stateMoving() && gs.some(g => g.status === "live") && !gs.some(g => g.status === "finished")) showKoCard(stage, ms);
}
function fmtClock(ms) { const s = Math.round((ms || 0) / 1000); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }
function showKoCard(stage, ms) {
  const k = ko(), cfg = data.config || {};
  const seed = n => (k.seeds || []).find(x => x.name === n) || {};
  const pl = n => `${pn(n)}<small>${seed(n).seed ? `Seed ${esc(seed(n).seed)} - ${esc(seed(n).points)} pts` : ""}</small>`;
  const rows = ms.map((m, i) => `<div class="rc-m${m.id === "final" ? " star" : ""}" style="--i:${i}">`
    + (m.id === "final" ? `<span class="tag">For the crown</span>` : "")
    + `<span class="bd">${esc(m.label || m.id)}</span><span class="pl">${pl(m.a)}</span><span class="vs">vs</span><span class="pl b">${pl(m.b)}</span></div>`).join("");
  const arma = `Lose and you are out. A drawn game goes to an Armageddon decider: White gets ${fmtClock(cfg.armageddonWhiteMs || 600000)}, `
    + `Black gets ${fmtClock(cfg.armageddonBlackMs || 450000)}, and a draw sends Black through.`;
  const head = stage === "semifinals" ? `<span>Semifinals</span>` : `<span>The</span> <span class="gold">final</span>`;
  const el = document.createElement("div");
  el.className = "rcard";
  el.dataset.rcard = "ko";
  el.setAttribute("role", "dialog");
  el.setAttribute("aria-label", "Knockout stage, click or press Escape to skip");
  el.style.setProperty("--dur", RCARD_MIN_MS / 1000 + "s");
  el.innerHTML = `<div class="rc-kicker">${esc(stage === "semifinals" ? "The round robin is over. The knockouts begin" : "One game for the crown")}</div><h2 class="rc-head">${head}</h2>`
    + `<div class="rc-sub">${esc(arma)}</div>`
    + `<div class="rc-body"><div class="rc-col"><h3>${stage === "semifinals" ? "The matches" : "The games"}</h3>${rows}</div>`
    + `<div class="rc-col"><h3>Round robin table (final)</h3>${rcTable(null)}</div></div>`
    + `<div class="rc-skip">Click or press Esc to skip</div><div class="rc-bar"></div>`;
  document.body.appendChild(el);
  rcardEl = el;
  rcardKey = stage === "semifinals" ? "knockouts" : "final";
  rcardMode = "ko";
  rcardRound = data.current_round;
  rcardShownAt = Date.now();
  director({ k: "rcard", a: "show", mode: "ko", round: rcardRound });
  clearTimeout(rcardTimer);
  rcardTimer = setTimeout(tickRoundCard, RCARD_MIN_MS);
}
function rcPlayer(name, extra = "") {
  const r = standingRow(name);
  const meta = r.rank ? `#${r.rank} - ${r.points ?? 0} pt${r.points === 1 ? "" : "s"}` : "";
  return `${pn(name)}${meta || extra ? `<small>${esc(meta)}${extra}</small>` : ""}`;
}
function rcTable(changed) {
  const rows = (data.standings || []).slice().sort((a, b) => (a.rank || 99) - (b.rank || 99));
  const f = fmtInfo(), size = f ? (f.ko_size || (data.config || {}).knockoutSize || 4) : 0;
  let html = `<div class="rc-r head"><span class="k">#</span><span>Player</span><span class="p">Pts</span><span class="wdl">W-D-L</span></div>`;
  rows.forEach((r, i) => {
    const gain = changed ? changed.get(r.name) : 0;
    html += `<div class="rc-r${size && i < size ? " zone" : ""}"><span class="k">${r.rank || i + 1}</span><span class="n">${pn(r.name)}</span>`
      + `<span class="p">${esc(r.points ?? 0)}${gain ? `<span class="gain" title="This ${roundWord().toLowerCase()}">+${gain === 0.5 ? "&frac12;" : esc(gain)}</span>` : ""}</span><span class="wdl">${r.wins || 0}-${r.draws || 0}-${r.losses || 0}</span></div>`;
    if (size && i === size - 1 && rows.length > size) html += `<div class="rc-cut">top ${size} reach the knockouts</div>`;
  });
  return `<div class="rc-t">${html}</div>`;
}
function showRoundCard(mode, rnd) {
  const games = data.games || {}, f = fmtInfo(), cfg = data.config || {};
  const em = engineMatch(), word = roundWord();
  const total = em ? matchRounds() : f ? (f.rr_rounds || cfg.rounds) : cfg.rounds;
  const pairs = rnd.pairings || [];
  const rankOf = n => standingRow(n).rank || 99;
  // Match of the round: the two best-placed players meeting (lowest rank sum).
  const star = pairs.slice().sort((a, b) => (rankOf(a.white) + rankOf(a.black)) - (rankOf(b.white) + rankOf(b.black)))[0];
  let left = "", sub = "", next = "", changed = null;
  if (mode === "intro") {
    left = `<h3>The ${em ? "games" : "matches"}</h3>` + pairs.map((p, i) => `<div class="rc-m${p === star && !em ? " star" : ""}" style="--i:${i}">`
      + (p === star && !em ? `<span class="tag">Match of the round</span>` : "")
      + `<span class="bd">Board ${esc(p.board)}</span><span class="pl">${rcPlayer(p.white)}</span><span class="vs">vs</span><span class="pl b">${rcPlayer(p.black)}</span></div>`).join("");
    const leader = (data.standings || []).find(r => r.rank === 1);
    sub = em ? matchScoreLine() : (leader ? `Leader: <b>${esc(leader.name)}</b> on ${esc(leader.points)} - ` : "") + (f ? `top ${f.ko_size || 4} after round ${total} reach the knockouts` : "");
  } else {
    changed = new Map();
    left = `<h3>Results</h3>` + pairs.map((p, i) => {
      const g = games[p.game_id] || {}, res = g.result || "*";
      const ww = res === "1-0", bw = res === "0-1";
      const gain = (name, pts) => changed.set(name, pts + (em ? changed.get(name) || 0 : 0));   // a pair: both games count
      if (ww) gain(p.white, 1); if (bw) gain(p.black, 1);
      if (res === "1/2-1/2") { gain(p.white, 0.5); gain(p.black, 0.5); }
      const score = res === "1/2-1/2" ? "&frac12;-&frac12;" : esc(res);
      const how = String(g.termination || "").replace(/^.*?\b(lost on time|checkmate|stalemate|forfeit\w*|resign\w*|draw by [a-z ]+|threefold repetition|insufficient material|fifty-move rule|invalid replies)\b.*$/i, "$1");
      return `<div class="rc-m" style="--i:${i}"><span class="bd">Board ${esc(p.board)}</span>`
        + `<span class="pl ${ww ? "won" : bw ? "lost" : ""}">${nbw(p.white)}</span><span class="vs res">${score}</span><span class="pl b ${bw ? "won" : ww ? "lost" : ""}">${nbw(p.black)}</span>`
        + (how ? `<span class="how">${esc(how)}</span>` : "") + `</div>`;
    }).join("");
    const nx = rrRounds().find(r => r.round === rnd.round + 1);
    const top = nx && (nx.pairings || []).slice().sort((a, b) => (rankOf(a.white) + rankOf(a.black)) - (rankOf(b.white) + rankOf(b.black)))[0];
    if (top) next = `<div class="rc-next">Next: ${word.toLowerCase()} ${nx.round} - <b>${esc(top.white)}</b> vs <b>${esc(top.black)}</b></div>`;
    else if (f && rnd.round >= total) next = `<div class="rc-next">Next: <b>the knockouts</b></div>`;
    const leader = (data.standings || []).find(r => r.rank === 1);
    sub = em ? matchScoreLine() : leader ? `<b>${esc(leader.name)}</b> leads on ${esc(leader.points)}` + (total && total > rnd.round ? ` - ${total - rnd.round} round${total - rnd.round === 1 ? "" : "s"} to go` : "") : "";
  }
  const head = mode === "intro"
    ? `<span>${word} ${esc(rnd.round)}</span>${total ? `<span class="of">of ${em ? "up to " : ""}${esc(total)}</span>` : ""}`
    : `<span>${word} ${esc(rnd.round)}</span> <span class="gold">results</span>`;
  const el = document.createElement("div");
  el.className = "rcard";
  el.dataset.rcard = mode;
  el.setAttribute("role", "dialog");
  el.setAttribute("aria-label", `${word} ${rnd.round} ${mode === "intro" ? "preview" : "results"}, click or press Escape to skip`);
  el.style.setProperty("--dur", RCARD_MIN_MS / 1000 + "s");
  el.innerHTML = `<div class="rc-kicker">${esc(data.title || "AI Chess")}</div><h2 class="rc-head">${head}</h2>`
    + (sub ? `<div class="rc-sub">${sub}</div>` : "")
    + `<div class="rc-body"><div class="rc-col">${left}</div><div class="rc-col"><h3>${mode === "intro" ? "The table" : "The table now"}</h3>${rcTable(changed)}</div></div>`
    + next + `<div class="rc-skip">Click or press Esc to skip</div><div class="rc-bar"></div>`;
  document.body.appendChild(el);
  rcardEl = el;
  rcardKey = (mode === "intro" ? "round-" : "recap-") + rnd.round;
  rcardMode = mode;
  rcardRound = rnd.round;
  rcardShownAt = Date.now();
  director({ k: "rcard", a: "show", mode, round: rnd.round });
  clearTimeout(rcardTimer);
  rcardTimer = setTimeout(tickRoundCard, RCARD_MIN_MS);
}
function tickRoundCard() {
  if (!rcardEl) return;
  const age = Date.now() - rcardShownAt;
  // Stay while the host's line for this round is still queued or playing.
  const talking = (clipPlaying && caption && caption.event === rcardKey) || commentaryQueue.some(c => c.event === rcardKey);
  const coming = data.commentary && commentaryOn && !heardEvents.has(rcardKey) && age < RCARD_WAIT_MS;   // still being voiced
  if (age >= RCARD_MAX_MS || (age >= RCARD_MIN_MS && !talking && !coming)) { hideRoundCard(); return; }
  rcardTimer = setTimeout(tickRoundCard, 500);
}
function hideRoundCard() {
  if (!rcardEl) return;
  clearTimeout(rcardTimer);
  const el = rcardEl;
  rcardEl = null;
  director({ k: "rcard", a: "hide", mode: rcardMode, round: rcardRound });
  el.classList.add("leaving");
  setTimeout(() => el.remove(), 380);
}

// ---- waiting screen: no game is live (between rounds, before a decider, between tournaments) ------
// Owner 2026-10-12: "add a screen to show the countdown when waiting for the next round, with current
// winners banner". The next game starts when the AIs have written their notes on the last one, so no
// exact start time exists. The countdown is the usual length of such a wait (wait_stats from the viewer:
// the median over the newest tournaments) and it is worded "about"; past it the screen says "any moment
// now" and shows how long the wait has been. With no measured wait it shows only the time waited.
// WAIT-PLAN-START
const WAIT_LONG_FACTOR = 3;      // waited this many times the usual length: say "longer than usual"
function waitMatchDecided(m, games) {
  for (const id of m.games || []) {
    const g = games[id] || {};
    if (g.result === "1-0" || g.result === "0-1" || (g.result === "1/2-1/2" && g.armageddon)) return true;
  }
  return false;
}
function waitRoundDone(r, games) {
  const ps = (r && r.pairings) || [];
  return ps.length > 0 && ps.every(p => (games[p.game_id] || {}).status === "finished");
}
// What starts next: { what: "game" | "crown" | "tournament", label, detail }.
function waitNext(d) {
  const games = d.games || {}, cfg = d.config || {};
  const k = d.knockout && typeof d.knockout === "object" ? d.knockout : null;
  const f = d.format && typeof d.format === "object" ? d.format : null;
  if (d.finished) return { what: "tournament", label: d.number ? `Tournament #${Number(d.number) + 1}` : "The next tournament", detail: "" };
  if (k && (d.stage === "semifinals" || d.stage === "final")) {
    const ms = (k.matches || []).filter(m => m.stage === d.stage);
    const open = ms.filter(m => !m.winner && !waitMatchDecided(m, games));
    const drawn = open.filter(m => (m.games || []).length > 0);   // its game is over and nobody won
    if (drawn.length) return { what: "game", label: "Armageddon decider", detail: drawn.map(m => m.label).join(" and ") };
    if (open.length || !ms.length) return { what: "game", label: d.stage === "semifinals" ? "The Semifinals" : "The Final", detail: "" };
    return d.stage === "semifinals" ? { what: "game", label: "The Final", detail: "" } : { what: "crown", label: "The champion is crowned", detail: "" };
  }
  const total = Number((f && f.rr_rounds) || cfg.rounds) || 0, cur = Number(d.current_round) || 0;
  const of = n => total ? `Round ${n} of ${total}` : `Round ${n}`;
  if (!waitRoundDone((d.rounds || []).find(r => r.round === cur), games)) return { what: "game", label: of(cur || 1), detail: "" };
  if (!total || cur < total) return { what: "game", label: of(cur + 1), detail: "" };
  if (f) return { what: "game", label: Number(f.ko_size) >= 4 ? "The Semifinals" : "The Final", detail: "" };
  return { what: "game", label: "The final standings", detail: "" };
}
// The winners to show while waiting: the champion after a tournament, else the results of the newest
// round with a finished game, plus the leader of the table while the round robin runs.
function waitWinners(d) {
  const games = d.games || {};
  const k = d.knockout && typeof d.knockout === "object" ? d.knockout : null;
  const champion = (k && k.champion) || (d.finished && d.winner) || "";
  if (d.finished && champion) {
    return { title: d.number ? `Champion of Tournament #${d.number}` : "Champion", champion, runnerUp: (k && k.runner_up) || "", third: (k && k.third) || "", rows: [], leader: null };
  }
  const done = g => g && g.status === "finished" && g.result && g.result !== "*";
  const rnd = (d.rounds || []).slice().sort((a, b) => b.round - a.round).find(r => (r.pairings || []).some(p => done(games[p.game_id])));
  const rows = [];
  for (const p of (rnd && rnd.pairings) || []) {
    const g = games[p.game_id];
    if (!done(g)) continue;
    const tag = p.label || "";
    if (g.result === "1-0" || g.result === "0-1") rows.push({ tag, winner: g.result === "1-0" ? g.white : g.black, loser: g.result === "1-0" ? g.black : g.white, how: "beat" });
    else if (g.armageddon) rows.push({ tag, winner: g.black, loser: g.white, how: "held the draw as Black against" });
    else rows.push({ tag, draw: [g.white, g.black] });
  }
  const top = (d.standings || [])[0];
  const leader = !(k && k.seeds) && top && (top.played || 0) > 0 ? { name: top.name, points: top.points } : null;
  const won = rows.some(r => r.winner);
  const name = rnd ? (rnd.label || `Round ${rnd.round}`) : "";
  return { title: name ? `${name}: ${won ? "winners" : "results"}` : "", champion: "", runnerUp: "", third: "", rows, leader };
}
// null while a game is live or before the first game has ended. nowMs is on the server's clock.
function waitPlan(d, nowMs) {
  if (!d || !d.id || d.archived || d.abandoned) return null;
  const all = Object.values(d.games || {});
  if (all.some(g => isGameLive(g))) return null;
  const ends = all.filter(g => g.status === "finished").map(g => Date.parse(g.end || "")).filter(x => !isNaN(x));
  if (!ends.length) return null;
  const ws = d.wait_stats && typeof d.wait_stats === "object" ? d.wait_stats : {};
  const kind = d.finished ? "tournament" : "game";
  const since = Math.max(...ends, d.finished ? Number(d.updated_epoch_ms) || 0 : 0);
  const typical = Math.max(0, Number(kind === "tournament" ? ws.tournament_typical_s : ws.game_typical_s) || 0);
  const elapsed = Math.max(0, Math.floor((nowMs - since) / 1000));
  return {
    kind, since, elapsedS: elapsed, typicalS: typical || null,
    leftS: typical ? Math.max(0, typical - elapsed) : null,
    pct: typical ? Math.min(100, Math.round(elapsed / typical * 100)) : null,
    overdue: !!typical && elapsed >= typical,
    long: typical ? elapsed >= typical * WAIT_LONG_FACTOR : elapsed >= 1800,
    paused: d.paused ? String(d.paused) : "",
    next: waitNext(d), winners: waitWinners(d),
  };
}
// WAIT-PLAN-END
function waitCard() {
  const boards = document.getElementById("boards");
  if (!boards._wait) {
    const el = document.createElement("section");
    el.className = "wait card";
    el.id = "waitScreen";
    el.setAttribute("aria-label", "Waiting for the next game");
    boards._wait = el;
  }
  return boards._wait;
}
// A focused board (a viewer's own pick, or a #focus link) keeps the whole screen: no waiting card there.
function waitNow() { return focusId ? null : waitPlan(data, Date.now() + serverSkewMs); }
function waitAbout(s) { return s < 90 ? `${Math.round(s / 5) * 5 || 5} s` : `${Math.round(s / 60)} min`; }
function waitHtml(w) {
  const em = engineMatch(), over = w.kind === "tournament";
  const nx = em ? { what: w.next.what, label: over ? "The next match" : "The next game", detail: "" } : w.next;
  const win = em && w.winners.champion ? { ...w.winners, title: "Winner of the match" } : w.winners;
  let lbl, time, cls = "", note;
  if (em && !w.paused) {   // the usual wait is measured on AI tournaments: show only the time waited
    lbl = "waited so far"; time = fmtClock(w.elapsedS * 1000);
    note = over ? "This match is over. The next one appears here when it starts." : "The next game of this match appears here when it starts.";
  } else if (w.paused) {
    lbl = "paused"; time = "a provider is unavailable"; cls = " txt";
    note = "The game will be replayed as soon as the provider answers again.";
  } else {
    if (w.leftS !== null && !w.overdue) { lbl = nx.what === "crown" ? "in about" : "starts in about"; time = fmtClock(w.leftS * 1000); }
    else if (w.typicalS) { lbl = `waited ${fmtClock(w.elapsedS * 1000)}${w.long ? ", longer than usual" : ""}`; time = "any moment now"; cls = " txt"; }
    else { lbl = "waited so far"; time = fmtClock(w.elapsedS * 1000); }
    note = w.kind === "tournament" ? "A short break between tournaments. Every AI gives one real move as a check, then round 1 starts."
      : nx.what === "crown" ? "The AIs are writing their notes on the last game. Then the champion is crowned."
      : "The AIs are writing their notes on the last game. The next game starts when they finish.";
    if (w.typicalS) note += ` The usual wait is about ${waitAbout(w.typicalS)}.`;
  }
  const bar = !em && w.pct !== null && !w.paused && !w.overdue ? `<div class="wt-bar"><i style="width:${w.pct}%"></i></div>` : "";
  const up = `<div class="wt-up"><div class="wt-kicker">Up next</div><div class="wt-next">${esc(nx.label)}</div>`
    + (nx.detail ? `<div class="wt-detail">${esc(nx.detail)}</div>` : "")
    + `<div class="wt-lbl">${esc(lbl)}</div><div class="wt-time${cls}">${esc(time)}</div>${bar}<div class="wt-note">${esc(note)}</div></div>`;
  let banner = "";
  if (win.champion) {
    const rest = [win.runnerUp ? `Runner-up: <b>${pn(win.runnerUp)}</b>` : "", win.third ? `Third place: <b>${pn(win.third)}</b>` : ""].filter(Boolean).join(" - ");
    banner = `<div class="wt-win"><div class="wt-wt">${crownSvg("", "wait")}<span>${esc(win.title)}</span></div><div class="wt-champ">${pn(win.champion)}</div>`
      + (rest ? `<div class="wt-lead">${rest}</div>` : "") + `</div>`;
  } else if (win.rows.length) {
    const rows = win.rows.map(r => `<div class="wt-row">${r.tag ? `<span class="tag">${esc(r.tag)}</span>` : ""}`
      + (r.winner ? `<b>${pn(r.winner)}</b><span class="v">${esc(r.how)}</span>${pn(r.loser)}` : `${pn(r.draw[0])}<span class="v">drew with</span>${pn(r.draw[1])}`) + `</div>`).join("");
    banner = `<div class="wt-win"><div class="wt-wt">${crownSvg("", "wait")}<span>${esc(win.title)}</span></div><div class="wt-rows">${rows}</div>`
      + (win.leader ? `<div class="wt-lead">Leader of the table: <b>${pn(win.leader.name)}</b> - ${esc(win.leader.points)} ${win.leader.points === 1 ? "point" : "points"}</div>` : "") + `</div>`;
  }
  const follow = STREAM ? `<div class="wt-follow">Follow the channel so you do not miss the next game</div>` : "";
  return up + banner + follow;
}

// ---- champion moment ------------------------------------------------------------------------
let champSeen = null;
let champTimer = 0;
let champEnds = 0;
// Owner 2026-10-08: "the winner banner stays on the screen, which hides the games; fix by having it countdown
// for 30 secs". Every page (stream, local viewer, marvijo.com) counts down and closes it by itself.
const CHAMP_AUTOCLOSE_MS = 30000;
function checkChampion() {
  const k = ko();
  const name = k && k.champion;
  if (!name || champSeen === name) return;
  champSeen = name;
  // Crowned while watching (or #champion): play it. Page opened later: show it without the show.
  showChampion(polls > 1 || champForced);
}
function champHtml(k) {
  const seed = (k.seeds || []).find(s => s.name === k.champion);
  const fin = (k.matches || []).find(m => m.id === "final");
  let line = "";
  if (fin) {
    const done = matchGameList(fin).filter(g => g.result && g.result !== "*");
    const g = done[done.length - 1];
    if (g) line = `Final: ${g.white} ${g.result === "1/2-1/2" ? "½-½" : g.result} ${g.black}${fin.decided_by === "armageddon" ? ", Armageddon decider" : ""}${g.termination ? ` (${g.termination})` : ""}`;
  }
  return crownSvg("champ-crown", "big")
    + `<div class="champ-kicker">${esc(data.title || "AI Chess")}</div>`
    + `<div class="champ-name" id="champName">${pn(k.champion)}</div><div class="champ-sub">is the champion</div>`
    + (seed ? `<div class="champ-seed">Seed ${seed.seed} after the round robin${seed.points !== undefined && seed.points !== null ? `, ${seed.points} points` : ""}</div>` : "")
    + `<div class="podium">${k.runner_up ? `<div class="silver"><div class="lbl">Runner-up</div><div class="nm">${pn(k.runner_up)}</div></div>` : ""}`
    + `${k.third ? `<div class="bronze"><div class="lbl">Third place</div><div class="nm">${pn(k.third)}</div></div>` : ""}</div>`
    + (line ? `<p class="champ-line">${esc(line)}</p>` : "")
    + `<div class="champ-count" aria-live="polite"><span id="champCountText">Back to the games in ${Math.round(CHAMP_AUTOCLOSE_MS / 1000)} s</span>`
    + `<i class="champ-count-bar"><b id="champCountBar"></b></i></div>`
    + `<button type="button" class="champ-btn" data-close-champion>Back to the boards</button>`;
}
function champTick() {
  const left = Math.max(0, champEnds - Date.now());
  const txt = document.getElementById("champCountText");
  const bar = document.getElementById("champCountBar");
  if (txt) txt.textContent = `Back to the games in ${Math.ceil(left / 1000)} s`;
  if (bar) bar.style.width = `${(100 * left / CHAMP_AUTOCLOSE_MS).toFixed(1)}%`;
  if (left <= 0) hideChampion();
}
function showChampion(animate) {
  const k = ko();
  if (!k || !k.champion) return;
  const ov = document.getElementById("champOverlay");
  document.getElementById("champCard").innerHTML = champHtml(k);
  ov.classList.toggle("play", !!animate);
  ov.hidden = false;
  director({ k: "champion", a: "show" });
  clearInterval(champTimer);
  champEnds = Date.now() + CHAMP_AUTOCLOSE_MS;
  champTimer = setInterval(champTick, 250);
  champTick();
  stopConfetti();
  let still = false;
  try { still = matchMedia("(prefers-reduced-motion: reduce)").matches; } catch (e) { /* old browser */ }
  if (animate && !still) startConfetti();
}
function hideChampion() {
  clearInterval(champTimer);
  if (!document.getElementById("champOverlay").hidden) director({ k: "champion", a: "hide" });
  document.getElementById("champOverlay").hidden = true;
  stopConfetti();
}
let confettiRaf = 0;
function stopConfetti() {
  if (confettiRaf) cancelAnimationFrame(confettiRaf);
  confettiRaf = 0;
  const cv = document.getElementById("confetti");
  const ctx = cv.getContext && cv.getContext("2d");
  if (ctx) ctx.clearRect(0, 0, cv.width, cv.height);
}
function startConfetti() {
  const cv = document.getElementById("confetti");
  const ctx = cv.getContext && cv.getContext("2d");
  if (!ctx) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  cv.width = innerWidth * dpr; cv.height = innerHeight * dpr;
  cv.style.opacity = "1";
  const colors = ["#f5b942", "#ffd479", "#5b9dff", "#34c77b", "#ff5d5d", "#eef1f5", "#c58bff"];
  const parts = [];
  const spawn = (n, burst) => {
    for (let i = 0; i < n; i++) {
      const left = Math.random() < 0.5;
      const p = burst
        ? { x: left ? -10 : innerWidth + 10, y: innerHeight * (0.55 + Math.random() * 0.3), vx: (left ? 1 : -1) * (5 + Math.random() * 10), vy: -(9 + Math.random() * 11) }
        : { x: Math.random() * innerWidth, y: -20 - Math.random() * 60, vx: (Math.random() - 0.5) * 2, vy: 1.5 + Math.random() * 2.5 };
      Object.assign(p, { w: 6 + Math.random() * 6, h: 9 + Math.random() * 8, rot: Math.random() * 6.3, vr: (Math.random() - 0.5) * 0.3,
        phase: Math.random() * 6.3, c: colors[(Math.random() * colors.length) | 0], round: Math.random() < 0.2 });
      parts.push(p);
    }
  };
  spawn(160, true);
  const t0 = performance.now();
  let last = t0;
  const frame = t => {
    const age = (t - t0) / 1000, dt = Math.min(2.5, (t - last) / 16.67);
    last = t;
    if (age < 6) spawn(Math.random() < 0.6 ? 2 : 1, false);
    if (age > 8.2 && cv.style.opacity !== "0") cv.style.opacity = "0";     // settles: fades out over ~1.2 s
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, innerWidth, innerHeight);
    for (let i = parts.length - 1; i >= 0; i--) {
      const p = parts[i];
      p.vx *= Math.pow(0.985, dt);
      p.vy = Math.min(p.vy + 0.2 * dt, 4.5 + p.h * 0.1);
      p.x += (p.vx + Math.sin(p.phase + age * 3) * 0.7) * dt;
      p.y += p.vy * dt;
      p.rot += p.vr * dt;
      if (p.y > innerHeight + 30) { parts.splice(i, 1); continue; }
      ctx.save();
      ctx.translate(p.x, p.y);
      ctx.rotate(p.rot);
      ctx.scale(1, Math.cos(p.rot * 1.7));
      ctx.fillStyle = p.c;
      if (p.round) { ctx.beginPath(); ctx.arc(0, 0, p.w / 2, 0, 6.283); ctx.fill(); } else ctx.fillRect(-p.w / 2, -p.h / 2, p.w, p.h);
      ctx.restore();
    }
    if (age < 9.6) confettiRaf = requestAnimationFrame(frame);
    else { ctx.clearRect(0, 0, innerWidth, innerHeight); confettiRaf = 0; }
  };
  confettiRaf = requestAnimationFrame(frame);
}

// ---- move sound: a short wooden click, synthesized (no audio files) -------------------------
let audioCtx = null;
function unlockAudio() {
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") audioCtx.resume();
  } catch (e) { audioCtx = null; }
}
function playClick(delay) {
  if (!soundOn || !audioCtx || audioCtx.state !== "running") return;
  try {
    const t = audioCtx.currentTime + (delay || 0);
    const len = Math.floor(audioCtx.sampleRate * 0.045);
    const buf = audioCtx.createBuffer(1, len, audioCtx.sampleRate);
    const d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, 5);
    const src = audioCtx.createBufferSource(); src.buffer = buf;
    const bp = audioCtx.createBiquadFilter(); bp.type = "bandpass"; bp.frequency.value = 1800; bp.Q.value = 2.5;
    const g = audioCtx.createGain(); g.gain.setValueAtTime(0.7, t); g.gain.exponentialRampToValueAtTime(0.001, t + 0.05);
    src.connect(bp); bp.connect(g); g.connect(audioCtx.destination); src.start(t);
    const o = audioCtx.createOscillator(); o.type = "sine";
    o.frequency.setValueAtTime(260, t); o.frequency.exponentialRampToValueAtTime(120, t + 0.07);
    const g2 = audioCtx.createGain(); g2.gain.setValueAtTime(0.35, t); g2.gain.exponentialRampToValueAtTime(0.001, t + 0.08);
    o.connect(g2); g2.connect(audioCtx.destination); o.start(t); o.stop(t + 0.1);
  } catch (e) { /* audio unavailable */ }
}
const moveCounts = {};        // game id -> moves seen at the last poll
function soundForNewMoves() {
  const visible = new Set(shownGames().map(g => g.id));
  let clicks = 0;
  for (const [id, g] of Object.entries(data.games || {})) {
    const n = (g.moves || []).length;
    const prev = moveCounts[id];
    if (prev !== undefined && n > prev && visible.has(id)) clicks++;
    moveCounts[id] = n;
  }
  for (let i = 0; i < Math.min(clicks, 3); i++) playClick(i * 0.09);
}

// ---- commentary player ------------------------------------------------------------------
// The commentator picks the board itself (leaders, interesting games): clips arrive for every
// game in one sequence. Focus mode pins it to the focused board and plays only that board.
let caption = null;           // { game, text } shown under that board
let needGesture = HOSTED && !(navigator.userActivation && navigator.userActivation.hasBeenActive);   // the browser blocks sound until a click
const commentaryQueue = [];
let lastSeq = 0;              // highest clip seq received (all games)
let seqPrimed = false;        // first poll done (older clips of finished games are skipped)
let clipPlaying = false;
let clipTimer = null;
let clipToken = 0;            // bumped by stopClip so a stopped clip's late callbacks are ignored
let focusSent;                // undefined = nothing sent yet; null = auto mode sent; id = pinned
let lastUserScroll = 0;       // last time the viewer scrolled the page themselves
const clipAudio = new Audio();
clipAudio.preload = "auto";
// Count only the viewer's own scrolling (wheel, touch, keys, scrollbar), never our scrollIntoView.
function userScrolled() { lastUserScroll = Date.now(); }
for (const type of ["wheel", "touchmove"]) window.addEventListener(type, userScrolled, { passive: true });
window.addEventListener("keydown", ev => { if (ev.defaultPrevented) return; if (["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End", " "].includes(ev.key)) userScrolled(); });
window.addEventListener("pointerdown", ev => { if (ev.target === document.documentElement) userScrolled(); });   // page scrollbar
function stopClip() {
  clipToken++;
  clearTimeout(clipTimer);
  try { clipAudio.pause(); } catch (e) { /* ignore */ }
  clipPlaying = false;
  caption = null;
}
function clipWanted(clip) {
  const game = (data.games || {})[clip.game];
  if (!game) return false;
  if (focusId && focusPinned && clip.game !== focusId) return false;   // viewer's own focus: only that board
  // Speech must stay on the move it describes: drop a line once its board is 2 moves on, or when
  // it waited too long (a round or champion line may wait for the line before it).
  const age = Date.now() - (clip.got || Date.now());
  if (clip.event) return age < 60000;
  return (game.moves || []).length - (clip.ply || 0) <= 1 && age < 20000;
}
function clipTag(clip) {
  // The move the line is about, so a viewer can tie the words to the board.
  if (clip.thinking) return "thinking now";
  if (clip.event) return "";
  const game = (data.games || {})[clip.game] || {};
  const mv = (game.moves || [])[(clip.ply || 0) - 1];
  return mv ? `${Math.ceil(mv.ply / 2)}${mv.side === "white" ? "." : "..."} ${mv.san}` : "";
}
function syncCommentaryTarget() {
  if (!data || !data.commentary) return;
  if (focusId && focusPinned && caption && caption.game !== focusId) stopClip();   // the viewer focused another board
  // A board the viewer picks pins the commentator; auto-focus and leaving focus hand the choice back.
  const want = focusId && focusPinned && data.games && data.games[focusId] ? focusId : null;
  if (want !== focusSent && !(focusSent === undefined && want === null)) {
    focusSent = want;
    const q = want ? `?game=${encodeURIComponent(want)}` : "";
    // The public page only reads: one viewer must never steer the shared commentator.
    if (!HOSTED) fetch(`${API_BASE}/api/commentary/focus${q}`, { method: "POST", cache: "no-store" }).catch(() => {});
  }
}
function showOnAir(gameId) {
  // Grid only: bring the commented card into view if it is fully off-screen and the
  // viewer has not scrolled in the last 10 s.
  if (focusId || Date.now() - lastUserScroll < 10000) return;
  const c = cards.get(gameId);
  if (!c || !c.el.isConnected) return;
  const r = c.el.getBoundingClientRect();
  if (r.bottom > 0 && r.top < innerHeight) return;
  c.el.scrollIntoView({ block: "nearest", behavior: "smooth" });
}
function clipDone() {
  clearTimeout(clipTimer);
  clipPlaying = false;
  caption = null;
  render();
  playNextClip();
}
function playNextClip() {
  if (clipPlaying || needGesture || !commentaryOn) return;
  if (tour || tourPending) return;                      // the host waits for the time-lapse tour
  while (commentaryQueue.length) {
    const clip = commentaryQueue.shift();
    if (!clipWanted(clip)) continue;
    clipPlaying = true;
    caption = { game: clip.game, text: clip.text || "", event: clip.event || "", tag: clipTag(clip) };
    if (clip.event) heardEvents.add(clip.event);
    // Auto-focus follows the commentary: it shows the board this clip is about as soon as the dwell limits allow.
    autoTick();
    render();
    showOnAir(clip.game);
    if (clip.audio) {
      const token = clipToken;
      clipAudio.src = `${API_BASE}/api/commentary/audio/${encodeURIComponent(clip.audio)}`;
      clipAudio.play().catch(err => {
        if (token !== clipToken) return;             // stopped on purpose (mute, focus change)
        if (err && err.name === "NotAllowedError") {
          // Autoplay blocked until a user gesture: keep the clip and wait for the next click.
          clearTimeout(clipTimer);
          commentaryQueue.unshift(clip);
          clipPlaying = false; caption = null; needGesture = true; render();
        } else clipDone();                           // broken clip: skip it
      });
      clipTimer = setTimeout(clipDone, 90000);   // safety net if "ended" never fires
    } else {
      clipTimer = setTimeout(clipDone, Math.max(2500, (clip.text || "").length * 60));
    }
    return;
  }
}
clipAudio.addEventListener("ended", clipDone);
clipAudio.addEventListener("error", () => { if (clipPlaying) clipDone(); });
async function pollCommentary() {
  if (!data || !data.commentary || !commentaryOn || isArchive()) return;
  try {
    const res = await fetch(`${API_BASE}/api/commentary?after=${lastSeq}`, { cache: "no-store" });
    if (!res.ok) return;
    const j = await res.json();
    quietS = Number(j.quiet_s) || 0;                    // seconds the host has had nothing worth saying
    const clips = (j.clips || []).filter(c => typeof c.seq === "number" && c.seq > lastSeq && c.game).sort((a, b) => a.seq - b.seq);
    for (const [i, clip] of clips.entries()) {
      lastSeq = clip.seq;
      clip.got = Date.now() - Math.max(0, Number(clip.age_s) || 0) * 1000;   // when the server made it
      const game = (data.games || {})[clip.game];
      // Page just opened: no backlog, only the newest clip and only for a game still playing.
      if (!seqPrimed && (i < clips.length - 1 || !(game && game.status === "live"))) continue;
      commentaryQueue.push(clip);
    }
    seqPrimed = true;
    playNextClip();
  } catch (e) { /* try again next tick */ }
}
setInterval(pollCommentary, HOSTED ? 1500 : 1000);

// ---- the handle between the board and its panel column ---------------------------------------
// Dragging it right grows the board; dragging it left gives the move list and the thinking panel more
// room. The board is square, so its height follows its width and everything beside it scales with it.
// The width is remembered for the next visit; the stream keeps one fixed 1920x1080 geometry.
const SPLIT_KEY = "aichessFocusBoard";
const SPLIT_OVERVIEW_KEY = "aichessOverviewBoard";
let splitDrag = false;
function splitCard() {
  return document.querySelector(".boards > .card.focused")
    || (!STREAM ? document.querySelector(".boards > .card[data-game]:only-child") : null);
}
function splitKeyFor(card) { return card && card.classList.contains("focused") ? SPLIT_KEY : SPLIT_OVERVIEW_KEY; }
function splitActive(card) {
  if (!card || STREAM) return false;
  const h = card.querySelector(".vsplit");
  return !!h && getComputedStyle(h).display !== "none";
}
function splitStored(card) { const v = parseFloat(store(splitKeyFor(card)) || ""); return isFinite(v) && v >= 200 ? v : null; }
function splitLimits(card) {
  const cs = getComputedStyle(card);
  const gap = parseFloat(cs.columnGap) || 0;
  const tracks = (cs.gridTemplateColumns || "").trim().split(/\s+/).map(parseFloat).filter(isFinite);
  const inner = card.clientWidth - (parseFloat(cs.paddingLeft) || 0) - (parseFloat(cs.paddingRight) || 0);
  const handle = tracks.length >= 3 ? tracks[1] : 0;      // the handle's own column
  const lb = tracks.length >= 4 ? tracks[3] : 0;          // the leaderboard column of a wide screen
  const min = 360, panel = card.classList.contains("focused") ? 260 : 220;
  return { min, max: Math.max(min, inner - handle - lb - gap * Math.max(0, tracks.length - 1) - panel) };
}
function splitTo(px, targetCard) {
  const card = targetCard || splitCard();
  if (!card) return null;
  const lim = splitLimits(card);
  const w = Math.round(Math.min(lim.max, Math.max(lim.min, px)));
  card.style.setProperty("--fboard", w + "px");
  const h = card.querySelector(".vsplit");
  if (h) h.setAttribute("aria-valuenow", String(w));
  return w;
}
function splitCommit(targetCard) {
  const card = targetCard || splitCard();
  if (!card) return;
  const w = parseFloat(getComputedStyle(card).getPropertyValue("--fboard"));
  if (isFinite(w)) store(splitKeyFor(card), Math.round(w) + "px");
}
function applySplit() {
  if (splitDrag) return;   // a drag is the viewer's own hand
  const active = splitCard();
  for (const c of document.querySelectorAll(".boards > .card[data-game]")) {
    if (c !== active || !splitActive(c)) c.style.removeProperty("--fboard");
  }
  if (STREAM || !active || !splitActive(active)) return;
  const w = splitStored(active);
  if (w === null) active.style.removeProperty("--fboard");
  else splitTo(w, active);
}
window.addEventListener("resize", () => applySplit());
function wireSplitter(el) {
  if (el.dataset.wired) return;
  el.dataset.wired = "1";
  const card = () => el.closest(".card[data-game]");
  const now = () => { const c = card(); return c ? (c.querySelector(".boardcol") || c).getBoundingClientRect().width : 0; };
  el.addEventListener("pointerdown", ev => {
    const c = card();
    if (!c) return;
    ev.preventDefault();
    const x0 = ev.clientX, start = now();
    splitDrag = true;
    c.classList.add("resizing");
    try { el.setPointerCapture(ev.pointerId); } catch (e) { /* no pointer capture: still drags */ }
    const move = e => { splitTo(start - (e.clientX - x0), c); };
    const end = () => {
      splitDrag = false;
      c.classList.remove("resizing");
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", end);
      window.removeEventListener("pointercancel", end);
      splitCommit(c);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", end);
    window.addEventListener("pointercancel", end);
  });
  el.addEventListener("dblclick", () => {
    const c = card();
    if (!c) return;
    c.style.removeProperty("--fboard");
    store(splitKeyFor(c), "");
  });
  el.addEventListener("keydown", ev => {
    const c = card();
    if (!c) return;
    const step = ev.shiftKey ? 80 : 24, cur = now();
    if (ev.key === "ArrowLeft") splitTo(cur + step, c);
    else if (ev.key === "ArrowRight") splitTo(cur - step, c);
    else if (ev.key === "Home") splitTo(splitLimits(c).min, c);
    else if (ev.key === "End") splitTo(splitLimits(c).max, c);
    else return;
    ev.preventDefault();
    ev.stopPropagation();     // arrows on the handle never step through the moves
    splitCommit(c);
  });
}

// ---- input --------------------------------------------------------------------------------
let suppressBoardClickUntil = 0;
document.addEventListener("dragstart", ev => {
  if (ev.target && ev.target.closest && ev.target.closest(".board.human-interactive")) ev.preventDefault();
});
document.addEventListener("pointerdown", ev => {
  if (ev.button !== 0 && ev.pointerType === "mouse") return;
  const sqEl = ev.target && ev.target.closest ? ev.target.closest(".board.human-interactive .sq[data-sq]") : null;
  if (!sqEl) return;
  const cardEl = sqEl.closest("[data-game]");
  const game = cardEl && data && data.games && data.games[cardEl.dataset.game];
  const c = game ? cards.get(game.id) : null;
  if (!c || !game) return;
  const moves = game.moves || [];
  const total = moves.length;
  const ply = selected === game.id && replayPly !== null ? Math.min(replayPly, total) : total;
  const pos = ply < total ? fenAt(game, ply) : { squares: fenBoard(game.fen) };
  const hs = humanStateFor(c, game, ply, total, pos.squares);
  const fromSq = sqEl.dataset.sq;
  if (!hs.canMove || !hs.fromSquares || !hs.fromSquares.has(fromSq)) return;
  const pcEl = sqEl.querySelector(".pc");
  if (!pcEl) return;
  ev.preventDefault();
  const startX = ev.clientX, startY = ev.clientY;
  let dragging = false;
  let ghost = null;
  const onMove = mv => {
    if (!dragging && Math.hypot(mv.clientX - startX, mv.clientY - startY) > 4) {
      dragging = true;
      c.humanSelectedSq = fromSq;
      c.humanPromo = null;
      c.humanError = "";
      render();
      const curSq = c.parts.board.querySelector(`.sq[data-sq="${fromSq}"]`);
      if (curSq) curSq.classList.add("sq-dragging");
      ghost = document.createElement("div");
      ghost.className = "drag-ghost " + (pcEl.classList.contains("w") ? "w" : "b");
      ghost.textContent = pcEl.textContent;
      document.body.appendChild(ghost);
    }
    if (dragging && ghost) {
      ghost.style.left = mv.clientX + "px";
      ghost.style.top = mv.clientY + "px";
    }
  };
  const cleanup = () => {
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", onUp);
    window.removeEventListener("pointercancel", onCancel);
    if (ghost) { ghost.remove(); ghost = null; }
    const curSq = c.parts.board.querySelector(`.sq[data-sq="${fromSq}"]`);
    if (curSq) curSq.classList.remove("sq-dragging");
  };
  const onCancel = () => cleanup();
  const onUp = up => {
    const wasDragging = dragging;
    cleanup();
    if (!wasDragging) return;
    suppressBoardClickUntil = Date.now() + 250;
    const under = document.elementFromPoint(up.clientX, up.clientY);
    const targetEl = under && under.closest ? under.closest(".sq[data-sq]") : null;
    if (!targetEl || !c.parts.board.contains(targetEl)) return;
    const toSq = targetEl.dataset.sq;
    if (toSq && toSq !== fromSq) handleHumanDestination(c, game, fromSq, toSq);
  };
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
  window.addEventListener("pointercancel", onCancel);
});
document.addEventListener("click", ev => {
  unlockAudio();
  if (needGesture) { needGesture = false; playNextClip(); }
  const clickedCard = ev.target && ev.target.closest ? ev.target.closest("[data-game]") : null;
  if (clickedCard && clickedCard.dataset.game) activeGameId = clickedCard.dataset.game;
  if (ev.target.closest("[data-human-seat-open]")) {
    const card = ev.target.closest("[data-game]");
    const c = card && cards.get(card.dataset.game);
    if (c) { c.humanSeatInputOpen = true; render(); const inp = c.parts.humanbar.querySelector("[data-human-seat-input]"); if (inp) inp.focus(); }
    return;
  }
  if (ev.target.closest("[data-human-seat-cancel]")) {
    const card = ev.target.closest("[data-game]");
    const c = card && cards.get(card.dataset.game);
    if (c) { c.humanSeatInputOpen = false; render(); }
    return;
  }
  if (ev.target.closest("[data-human-seat-save]")) {
    const card = ev.target.closest("[data-game]");
    const c = card && cards.get(card.dataset.game);
    if (c) {
      const inp = c.parts.humanbar.querySelector("[data-human-seat-input]");
      if (inp && inp.value.trim()) { setPlayToken(inp.value); c.humanSeatInputOpen = false; c.humanError = ""; render(); }
    }
    return;
  }
  if (ev.target.closest("[data-human-resign]")) {
    const card = ev.target.closest("[data-game]");
    const c = card && cards.get(card.dataset.game);
    if (c) { c.humanResignConfirm = true; render(); }
    return;
  }
  if (ev.target.closest("[data-human-resign-no]")) {
    const card = ev.target.closest("[data-game]");
    const c = card && cards.get(card.dataset.game);
    if (c) { c.humanResignConfirm = false; render(); }
    return;
  }
  if (ev.target.closest("[data-human-resign-yes]")) {
    const card = ev.target.closest("[data-game]");
    const game = card && data && data.games && data.games[card.dataset.game];
    const c = game ? cards.get(game.id) : null;
    if (c && game) submitHumanMove(c, game, "", "resign");
    return;
  }
  if (ev.target.closest("[data-human-new-game]")) {
    const card = ev.target.closest("[data-game]");
    const game = card && data && data.games && data.games[card.dataset.game];
    const c = game ? cards.get(game.id) : null;
    if (c && game) requestNewHumanGame(c, game);
    return;
  }
  const promoBtn = ev.target.closest("[data-human-promo]");
  if (promoBtn) {
    const card = promoBtn.closest("[data-game]");
    const game = card && data && data.games && data.games[card.dataset.game];
    const c = game ? cards.get(game.id) : null;
    if (c && game) submitHumanMove(c, game, promoBtn.dataset.humanPromo, "move");
    return;
  }
  if (ev.target.closest("[data-human-promo-cancel]")) {
    const card = ev.target.closest("[data-game]");
    const c = card && cards.get(card.dataset.game);
    if (c) { c.humanPromo = null; c.humanSelectedSq = ""; render(); }
    return;
  }
  const sqEl = ev.target.closest(".board.human-interactive .sq[data-sq]");
  if (sqEl) {
    if (Date.now() < suppressBoardClickUntil) return;
    const card = sqEl.closest("[data-game]");
    const game = card && data && data.games && data.games[card.dataset.game];
    const c = game ? cards.get(game.id) : null;
    if (c && game) {
      const moves = game.moves || [];
      const total = moves.length;
      const ply = selected === game.id && replayPly !== null ? Math.min(replayPly, total) : total;
      const pos = ply < total ? fenAt(game, ply) : { squares: fenBoard(game.fen) };
      const hs = humanStateFor(c, game, ply, total, pos.squares);
      if (hs.canMove) {
        const sqName = sqEl.dataset.sq;
        if (c.humanSelectedSq) {
          if (sqName === c.humanSelectedSq) { c.humanSelectedSq = ""; c.humanPromo = null; render(); return; }
          if (handleHumanDestination(c, game, c.humanSelectedSq, sqName)) return;
        }
        if (hs.fromSquares && hs.fromSquares.has(sqName)) {
          c.humanSelectedSq = sqName;
          c.humanPromo = null;
          c.humanError = "";
          render();
          return;
        }
        if (c.humanSelectedSq) { c.humanSelectedSq = ""; c.humanPromo = null; render(); return; }
      }
    }
  }
  if (ev.target.closest("[data-intro]")) { hideIntro(); return; }
  if (ev.target.closest("[data-rcard]")) { hideRoundCard(); return; }
  if (ev.target.closest("[data-close-champion]")) { hideChampion(); return; }
  if (ev.target.closest("[data-show-champion]")) { showChampion(false); return; }
  if (ev.target.closest("[data-toggle-autofocus]")) { setAutoFocus(!autoFocus); return; }
  const bk = ev.target.closest("[data-bk-game]");
  if (bk) { setFocus(bk.dataset.bkGame); return; }
  if (ev.target.closest("[data-toggle-analysis]")) {
    analysisOn = !analysisOn;
    store("swissAnalysis", analysisOn ? "on" : "off");
    render();
    return;
  }
  if (ev.target.closest("[data-toggle-sound]")) {
    soundOn = !soundOn;
    store("swissMoveSound", soundOn ? "on" : "off");
    render();
    if (soundOn) setTimeout(() => playClick(0), 30);
    return;
  }
  if (ev.target.closest("[data-toggle-commentary]")) {
    commentaryOn = !commentaryOn;
    store("swissCommentary", commentaryOn ? "on" : "off");
    if (!commentaryOn) { commentaryQueue.length = 0; stopClip(); }
    render();
    if (commentaryOn) pollCommentary();
    return;
  }
  if (ev.target.closest("[data-think-toggle]")) {
    const mode = thinkMode();
    thinkOpen[mode] = !thinkOpen[mode];
    store(`swissThinking.${mode}`, thinkOpen[mode] ? "open" : "closed");
    render();
    return;
  }
  const engBtn = ev.target.closest("[data-eng-view]");
  if (engBtn) {
    const card = engBtn.closest("[data-game]");
    if (card) {
      setEngView(card.dataset.game, engBtn.dataset.engView);
      render();
    }
    return;
  }
  const pbarBtn = ev.target.closest(".pbar[data-eng-side]");
  if (pbarBtn) {
    const card = pbarBtn.closest("[data-game]");
    const game = card && data && data.games && data.games[card.dataset.game];
    if (game) {
      const side = pbarBtn.dataset.engSide;
      setEngView(game.id, engViewFor(game) === side ? "running" : side);
      render();
    }
    return;
  }
  const flipBtn = ev.target.closest("[data-flip-board]");
  if (flipBtn) {
    ev.stopPropagation();
    const card = flipBtn.closest("[data-game]");
    if (card && data && data.games && data.games[card.dataset.game]) {
      toggleBoardFlip(data.games[card.dataset.game]);
      render();
    }
    return;
  }
  if (ev.target.closest("[data-unfocus]")) { setFocus(null); return; }
  const focusBtn = ev.target.closest("[data-focus]");
  if (focusBtn) { setFocus(focusBtn.dataset.focus); return; }
  const head = ev.target.closest("[data-focus-head]");
  if (head && !focusId) { setFocus(head.closest("[data-game]").dataset.game); return; }
  const pick = ev.target.closest("[data-pick]");
  if (pick) { selected = pick.dataset.pick; replayPly = null; render(); return; }
  const mv = ev.target.closest("[data-ply]");
  if (mv) {
    const id = mv.closest("[data-game]").dataset.game;
    selected = id; replayPly = +mv.dataset.ply; render(); return;
  }
  const nav = ev.target.closest("[data-nav]");
  if (!nav) return;
  const card = nav.closest("[data-game]");
  if (!card || !data || !data.games || !data.games[card.dataset.game]) return;
  stepGameNav(card.dataset.game, nav.dataset.nav);
});
function isTextInputEl(el) {
  if (!el) return false;
  if (el.isContentEditable) return true;
  const tag = (el.tagName || "").toUpperCase();
  if (tag === "TEXTAREA") return true;
  if (tag !== "INPUT") return false;
  const type = String(el.type || "text").toLowerCase();
  return !["button", "submit", "reset", "checkbox", "radio"].includes(type);
}
function isNaturallyShown(gid) {
  if (!gid || !data) return false;
  if (focusId) return focusId === gid;
  const rnd = (data.rounds || []).find(r => r.round === data.current_round);
  return !!(rnd && (rnd.pairings || []).some(p => p.game_id === gid));
}
function navTargetGameId() {
  if (!data || !data.games) return null;
  const games = data.games;
  if (focusId && games[focusId]) return focusId;
  if (selected && games[selected]) return selected;
  const shown = shownGames();
  if (activeGameId && shown.some(g => g && g.id === activeGameId)) return activeGameId;
  const liveShown = shown.find(g => g && isGameLive(g));
  if (liveShown) return liveShown.id;
  const movedShown = shown.find(g => g && (g.moves || []).length > 0);
  if (movedShown) return movedShown.id;
  if (shown.length && shown[0]) return shown[0].id;
  const all = Object.values(games).filter(Boolean);
  const liveAny = all.find(g => isGameLive(g));
  if (liveAny) return liveAny.id;
  const movedAny = all.find(g => (g.moves || []).length > 0);
  return movedAny ? movedAny.id : (all[0] ? all[0].id : null);
}
function stepGameNav(gid, act) {
  if (!gid || !data || !data.games || !data.games[gid]) return false;
  const game = data.games[gid];
  const total = (game.moves || []).length;
  const cur = selected === gid && replayPly !== null ? Math.min(replayPly, total) : total;
  if (act === "close") { selected = null; replayPly = null; render(); return true; }
  const next = act === "first" ? 0
    : act === "prev" ? Math.max(0, cur - 1)
    : act === "next" ? Math.min(total, cur + 1)
    : total;
  activeGameId = gid;
  if (next >= total && (act === "last" || act === "next") && isNaturallyShown(gid)) {
    selected = null;
    replayPly = null;
  } else {
    selected = gid;
    replayPly = next;
  }
  render();
  return true;
}
document.addEventListener("keydown", ev => {
  if (ev.target && ev.target.matches && ev.target.matches("[data-human-seat-input]")) {
    if (ev.key === "Enter") {
      ev.preventDefault();
      const card = ev.target.closest("[data-game]");
      const c = card && cards.get(card.dataset.game);
      if (c && ev.target.value.trim()) {
        setPlayToken(ev.target.value);
        c.humanError = "";
        render();
      }
    }
    return;
  }
  if ((ev.key === "Enter" || ev.key === " ") && ev.target && ev.target.closest) {
    const pbarBtn = ev.target.closest(".pbar[data-eng-side]");
    if (pbarBtn) {
      ev.preventDefault();
      pbarBtn.click();
      return;
    }
  }
  if (ev.key === "Escape" && introEl) { hideIntro(); return; }
  if (ev.key === "Escape" && rcardEl) { hideRoundCard(); return; }
  if (ev.key === "Escape" && !document.getElementById("champOverlay").hidden) { hideChampion(); return; }
  if (!data || !data.games) return;
  if (ev.key === "Escape") {
    if (focusId) setFocus(null);
    else if (selected) { selected = null; replayPly = null; render(); }
    return;
  }
  if (ev.altKey || ev.ctrlKey || ev.metaKey || ev.isComposing) return;
  if (isTextInputEl(ev.target)) return;
  if (introEl || rcardEl || !document.getElementById("champOverlay").hidden) return;
  const act = ev.key === "ArrowLeft" ? "prev"
    : ev.key === "ArrowRight" ? "next"
    : ev.key === "Home" ? "first"
    : ev.key === "End" ? "last"
    : null;
  if (!act) return;
  const gid = navTargetGameId();
  if (!gid) return;
  if (ev.target && ev.target.tagName === "SELECT" && typeof ev.target.blur === "function") ev.target.blur();
  ev.preventDefault();
  stepGameNav(gid, act);
});

// The pointer moved to the next tournament (forever runner): close the champion, drop the old boards
// (game ids like r1b1 repeat in every tournament) and start the new one from a clean page.
function newTournament() {
  setPlayToken("");
  humanUnfocusedByUser = false;
  lastHumanGameId = "";
  lastHumanTid = "";
  hideChampion();
  champSeen = null;
  cards.forEach(c => c.el.remove());
  cards.clear();
  for (const k of Object.keys(liveEvalHold)) delete liveEvalHold[k];
  document.getElementById("boards")._sig = null;   // same game ids in the new tournament: attach the new cards
  selected = null;
  replayPly = null;
  activeGameId = null;
  if (focusId) {
    focusId = null;
    document.body.classList.remove("focus-mode");
    try { history.replaceState(null, "", location.pathname + location.search); } catch (e) { /* ignore */ }
  }
  focusPinned = false;
  focusSince = 0; focusLiveAt = 0; shownAt = {}; moveSeen = {};
  autoReason = "";
}
// ---- livestream link, earlier tournaments, what each AI has learnt --------------------------------
function renderLinks() {
  const link = document.getElementById("liveLink");
  let url = data && typeof data.live_url === "string" && /^https:\/\//.test(data.live_url) ? data.live_url : "";
  if (url && engineMatch() && !/^https:\/\/([\w-]+\.)*(youtube\.com|youtu\.be)\//.test(url)) url = "";   // its live_url is this page, not a stream
  if (url && link.getAttribute("href") !== url) link.setAttribute("href", url);
  if (url || data) link.hidden = !url;
  renderTourPick();
  if (data && data.id && data.ladder) ladderArchiveCache[data.id] = data;
  renderClimbs();
  renderEngineLeaderboard();
}
// CLIMBS-START
function canonicalModelName(name) {
  const s = String(name || "").trim();
  if (!s) return "";
  if (/^uci[_ -]?vijo[_ -]?neo\b/i.test(s)) return "uci-vijo-neo";
  if (/^uci[_ -]?vijo[_ -]?op\b/i.test(s)) return "uci-vijo-op";
  if (/^uci[_ -]?carlsen[_ -]?mind\b/i.test(s)) return "uci_carlsen_mind";
  if (/^uci[_ -]?natural[_ -]?theory\b/i.test(s)) return "uci_natural_theory";
  if (/^queen\b/i.test(s)) return "Queen (pawn-8 4-bit)";
  if (/^ai[_ -]?natural[_ -]?neon\b/i.test(s)) return "ai_natural_neon";
  return s;
}
function groupTrophies(players) {
  if (!Array.isArray(players)) return [];
  const byModel = new Map();
  for (const p of players) {
    if (!p || !p.name) continue;
    const canon = canonicalModelName(p.name);
    if (!canon) continue;
    let entry = byModel.get(canon);
    if (!entry) { entry = { name: canon, wins: 0, runners_up: 0 }; byModel.set(canon, entry); }
    entry.wins += Number(p.wins) || 0;
    entry.runners_up += Number(p.runners_up) || 0;
  }
  return Array.from(byModel.values())
    .filter(p => p.wins > 0 || p.runners_up > 0)
    .sort((a, b) => (b.wins - a.wins) || (b.runners_up - a.runners_up) || a.name.toLowerCase().localeCompare(b.name.toLowerCase()));
}
const CLIMB_ENGINES = [
  { engine: "uci-vijo-op", prefixes: ["vijo-op-"], dedicated: true },
  { engine: "uci-vijo-neo", prefixes: ["vijo-neo-"], dedicated: true },
  { engine: "uci_carlsen_mind", prefixes: ["carlsen-mind-"], dedicated: false },
  { engine: "uci_natural_theory", prefixes: ["natural-theory-", "carlsen-mind-"], dedicated: false },
  { engine: "Queen (pawn-8 4-bit)", prefixes: ["aichess-queen-sf19-", "queen-"], dedicated: true },
  { engine: "ai_natural_neon", prefixes: ["aichess-neon-"], dedicated: true },
];
function tourNewestFirst(a, b) {
  return String((b && b.created_at) || "").localeCompare(String((a && a.created_at) || ""))
    || (Number((b && b.updated_epoch_ms) || 0) - Number((a && a.updated_epoch_ms) || 0));
}
function depthRankValue(d) {
  if (d === "unlimited") return 999;
  const n = Number(d);
  return Number.isFinite(n) && n > 0 ? n : 0;
}
function pickHigherDepth(a, b) {
  const va = depthRankValue(a), vb = depthRankValue(b);
  if (va === 0 && vb === 0) return null;
  return vb > va ? b : a;
}
function parseDepthValue(v) {
  if (v === null || v === undefined) return null;
  if (typeof v === "string" && /^unlimited$/i.test(v.trim())) return "unlimited";
  const n = Number(v);
  return Number.isFinite(n) && n > 0 ? n : null;
}
function formatDepthLabel(beatenDepth, activeDepth) {
  const bVal = depthRankValue(beatenDepth);
  const aVal = depthRankValue(activeDepth);
  if (bVal === 0 && aVal === 0) return "-";
  if (bVal > 0 && aVal > bVal) {
    const bTxt = beatenDepth === "unlimited" ? "Unl" : "D" + beatenDepth;
    const aTxt = activeDepth === "unlimited" ? "Unl" : "D" + activeDepth;
    return `Beat ${bTxt} \u00b7 at ${aTxt}`;
  }
  if (bVal > 0) return `Beat ${beatenDepth === "unlimited" ? "Unlimited" : "D" + beatenDepth}`;
  return `Trying ${activeDepth === "unlimited" ? "Unlimited" : "D" + activeDepth}`;
}
function formatDepthTitle(beatenDepth, activeDepth) {
  const bVal = depthRankValue(beatenDepth);
  const aVal = depthRankValue(activeDepth);
  const nameOf = d => d === "unlimited" ? "Unlimited" : "Depth " + d;
  if (bVal === 0 && aVal === 0) return "No Stockfish 19 depth recorded";
  if (bVal > 0 && aVal > bVal) return `Beat Stockfish 19 ${nameOf(beatenDepth)}; currently at ${nameOf(activeDepth)}`;
  if (bVal > 0) return `Beat Stockfish 19 ${nameOf(beatenDepth)}`;
  return `Trying Stockfish 19 ${nameOf(activeDepth)} (no rung beaten yet)`;
}
function playerNamesOf(t, cached) {
  const out = [];
  const addList = arr => {
    if (!Array.isArray(arr)) return;
    for (const p of arr) {
      if (typeof p === "string" && p.trim()) out.push(p.trim());
      else if (p && typeof p === "object" && p.name && p.provider !== "human") out.push(String(p.name).trim());
    }
  };
  const addLadder = obj => {
    const lp = obj && obj.ladder && obj.ladder.players;
    if (lp && typeof lp === "object") {
      for (const k of Object.keys(lp)) if (k) out.push(k);
    }
  };
  if (t) {
    addList(t.players);
    addLadder(t);
    if (t.champion) out.push(String(t.champion));
    if (t.winner) out.push(String(t.winner));
    if (t.runner_up) out.push(String(t.runner_up));
  }
  if (cached) {
    addList(cached.players);
    addLadder(cached);
  }
  return out;
}
function tourHasSpec(t, spec, ladderCache) {
  if (!t || !t.id) return false;
  const id = String(t.id);
  if (spec.dedicated && spec.prefixes.some(p => id.startsWith(p))) return true;
  const cached = ladderCache && ladderCache[id];
  const names = playerNamesOf(t, cached);
  if (names.some(n => canonicalModelName(n) === spec.engine)) return true;
  if (!spec.dedicated && !names.length && spec.prefixes.some(p => id.startsWith(p))) return true;
  return false;
}
function extractEngineDepthDetails(t, engineName, isDedicatedMatch, ladderCache) {
  let active = null;
  let beaten = null;
  let matchDepth = null;
  let unadvancedAtActive = false;
  const cached = t && t.id && ladderCache ? ladderCache[t.id] : null;
  const scanLadder = obj => {
    const lad = obj && obj.ladder;
    if (!lad || typeof lad !== "object") return;
    const sd = parseDepthValue(lad.start_depth);
    const lp = lad.players;
    if (lp && typeof lp === "object") {
      for (const [k, info] of Object.entries(lp)) {
        if (canonicalModelName(k) !== engineName || !info || typeof info !== "object") continue;
        const d = parseDepthValue(info.depth);
        active = pickHigherDepth(active, d);
        matchDepth = pickHigherDepth(matchDepth, d);
        if (Array.isArray(info.steps)) {
          let stepBeaten = null;
          for (const s of info.steps) {
            const stepD = parseDepthValue(s && (s.depth ?? s.from));      // {from: 6, to: 7} = depth 6 was beaten
            if (stepD !== null) {
              stepBeaten = pickHigherDepth(stepBeaten, stepD);
              active = pickHigherDepth(active, stepD);
            }
          }
          beaten = pickHigherDepth(beaten, stepBeaten);
          if (stepBeaten === null && typeof sd === "number" && typeof d === "number" && sd === d) {
            unadvancedAtActive = true;
          }
        } else if (typeof d === "number" && d > 1) {
          const baseStart = typeof sd === "number" ? sd : 1;
          if (d > baseStart) beaten = pickHigherDepth(beaten, d - 1);
          else if (typeof sd === "number" && sd === d) unadvancedAtActive = true;
        }
      }
    }
    if (isDedicatedMatch && Array.isArray(lad.steps)) {
      for (const s of lad.steps) {
        const stepD = parseDepthValue(s && s.depth);
        if (stepD !== null) {
          beaten = pickHigherDepth(beaten, stepD);
          active = pickHigherDepth(active, stepD);
        }
      }
    }
  };
  if (t) scanLadder(t);
  if (cached) scanLadder(cached);
  if (isDedicatedMatch && t) {
    const fallbackDepth = (d) => {
      active = pickHigherDepth(active, d);
      matchDepth = pickHigherDepth(matchDepth, d);
    };
    fallbackDepth(parseDepthValue(t.depth));
    if (t.ladder) fallbackDepth(parseDepthValue(t.ladder.depth));
    if (cached && cached.ladder) fallbackDepth(parseDepthValue(cached.ladder.depth));
    const hit = /\bdepth (\d+)/i.exec(t.title || "") || /-d(\d+)(?:-|$)/i.exec(String(t.id || ""));
    if (hit) fallbackDepth(Number(hit[1]));
    if (/\bunlimited\b/i.test(t.title || "") || /-unlimited(?:-|$)/i.test(String(t.id || ""))) {
      fallbackDepth("unlimited");
    }
  }
  const isAbandoned = !!(t && (t.abandoned || (cached && cached.abandoned)));
  if (isDedicatedMatch && t && t.finished && !isAbandoned && !/-turn-/.test(String(t.id || ""))) {
    const champ = canonicalModelName(t.champion || t.winner || "");
    if (champ === engineName && matchDepth !== null) {
      beaten = pickHigherDepth(beaten, matchDepth);
      unadvancedAtActive = false;
    }
  }
  return { active, beaten, unadvancedAtActive };
}
function extractEngineDepth(t, engineName, isDedicatedMatch, ladderCache) {
  return extractEngineDepthDetails(t, engineName, isDedicatedMatch, ladderCache).active;
}
// The newest match of every climbing engine. list = /api/tournaments (it names the current match only by id);
// live = the state of the current match, or null while it is not known. nowMs = the server's clock.
// ladderCache = optional map of tournament id -> full state (for multi-player archive ladder depths).
// A match without news for 5 minutes is not called LIVE: its runner may have stopped.
function climbRows(list, live, nowMs, ladderCache) {
  const cur = (live && live.id) || (list && list.current) || "";
  const rows = ((list && list.tournaments) || []).filter(t => t && t.id);
  const curObj = cur ? ((live && live.id === cur ? live : null) || rows.find(x => x.id === cur) || { id: cur }) : null;
  return CLIMB_ENGINES.map(spec => {
    const isCur = !!(curObj && tourHasSpec(curObj, spec, ladderCache));
    const t = isCur ? curObj
      : rows.filter(x => tourHasSpec(x, spec, ladderCache)).sort(tourNewestFirst)[0];
    if (!t) return null;
    const isDedicatedMatch = spec.dedicated && spec.prefixes.some(p => String(t.id || "").startsWith(p));
    const depth = extractEngineDepth(t, spec.engine, isDedicatedMatch, ladderCache);
    const champ = String(t.champion || t.winner || "");
    const champCanon = canonicalModelName(champ);
    const isLive = isCur && t.finished === false && nowMs - (Number(t.updated_epoch_ms) || 0) < 300000;
    const result = isLive ? "LIVE"
      : t.finished && t.abandoned ? "stopped"
      : t.finished ? (isDedicatedMatch
          ? (champ ? (champCanon === spec.engine || champ.startsWith(spec.engine) ? "match won" : "match lost") : "finished")
          : (champ && champCanon === spec.engine ? "won" : "finished"))
      : t.finished === false ? "not finished" : "";
    const depthText = depth === "unlimited" ? "unlimited" : (depth > 0 ? `depth ${depth}` : "");
    return {
      id: t.id,
      engine: spec.engine,
      title: t.title || t.id,
      current: isCur,
      live: isLive,
      depth: depth || null,
      status: [result, depthText].filter(Boolean).join(", "),
    };
  }).filter(Boolean);
}
// A showing match (run_engine_turns.py): it never counts for the climb.
function isShowMatch(t) { return /-turn-/.test(String((t && t.id) || "")); }
function extractClimbPoints(model, spec, fullMatch) {
  const isNum = d => typeof d === "number" && Number.isFinite(d);
  const lad = fullMatch && fullMatch.ladder;
  const need = lad && isNum(lad.wins_to_step) && lad.wins_to_step > 0 ? lad.wins_to_step : null;
  const name = lad && lad.players ? Object.keys(lad.players).find(k => canonicalModelName(k) === model) : null;
  const info = name ? lad.players[name] : null;
  let score = info && isNum(info.score) ? info.score : null;
  let games = info && isNum(info.games) && info.games > 0 ? info.games : null;
  const gList = fullMatch && fullMatch.games && typeof fullMatch.games === "object"
    ? (Array.isArray(fullMatch.games) ? fullMatch.games : Object.values(fullMatch.games))
    : [];
  let sfScore = 0;
  let sfGames = 0;
  for (const g of gList) {
    if (!g || typeof g !== "object") continue;
    const res = g.result;
    if (res !== "1-0" && res !== "0-1" && res !== "1/2-1/2") continue;
    const w = canonicalModelName(g.white);
    const b = canonicalModelName(g.black);
    if (w === model && isStockfishModel(b)) {
      sfGames++;
      sfScore += res === "1-0" ? 1 : (res === "1/2-1/2" ? 0.5 : 0);
    } else if (b === model && isStockfishModel(w)) {
      sfGames++;
      sfScore += res === "0-1" ? 1 : (res === "1/2-1/2" ? 0.5 : 0);
    }
  }
  if (sfGames > 0) {
    if (score === null || (info && info.games === 0 && fullMatch.finished)) {
      score = sfScore;
      games = sfGames;
    } else if (games === null) {
      games = sfGames;
    }
  }
  if (spec && spec.dedicated && (score === null || games === null) && Array.isArray(fullMatch && fullMatch.standings)) {
    const s = fullMatch.standings.find(x => canonicalModelName(x && x.name) === model);
    if (s && isNum(s.points) && isNum(s.played) && s.played > 0) {
      if (score === null) score = s.points;
      if (games === null) games = s.played;
    }
  }
  if (score === 0 && games === null && info && info.games === 0) score = null;
  let pct = null;
  if (score !== null && games !== null && games > 0) {
    pct = Math.max(0, Math.min(1, score / games));
  } else if (score !== null && need !== null && need > 0) {
    pct = Math.max(0, Math.min(1, score / need));
  }
  return { score, games, need, pct };
}
function formatPointsLabel(p) {
  if (!p || typeof p.score !== "number") return "-";
  if (typeof p.games === "number" && p.games > 0) {
    return `${p.score}/${p.games} (${Math.round((p.pct || 0) * 100)}%)`;
  }
  if (typeof p.need === "number" && p.need > 0) return `${p.score}/${p.need}`;
  return `${p.score}`;
}
// How far an engine is on its way to the next depth. climbMatch = its newest match that counts, latest = its newest match of any kind.
// { next: depth to beat or null, climbing, attempt, score, games, need, pct, result: "won" | "lost" | "stopped" | "playing" | "", at }
function climbProgress(model, spec, climbMatch, latest, beaten, active, nowMs, ladderCache) {
  const isNum = d => typeof d === "number";
  const next = depthRankValue(active) > depthRankValue(beaten) ? active
    : isNum(beaten) && beaten > 0 && beaten < 18 ? beaten + 1 : null;      // after depth 18 comes full strength
  const out = { next, climbing: false, attempt: null, score: null, games: null, need: null, pct: null, result: "",
    at: Number(climbMatch && climbMatch.updated_epoch_ms) || 0, show: isShowMatch(latest) };
  if (!climbMatch || !spec) return out;
  out.climbing = nowMs - out.at < 3600000;
  const hit = spec.dedicated && /-a(\d+)(?:-|$)/.exec(String(climbMatch.id));
  out.attempt = hit ? Number(hit[1]) : null;
  const champ = canonicalModelName(climbMatch.champion || climbMatch.winner || "");
  out.result = climbMatch.finished === false ? "playing" : climbMatch.abandoned ? "stopped"
    : champ === model ? "won" : champ ? "lost" : "";
  const hasInlineData = !!(climbMatch && (
    climbMatch.ladder
    || (Array.isArray(climbMatch.standings) && climbMatch.standings.length)
    || (climbMatch.games && typeof climbMatch.games === "object" && (Array.isArray(climbMatch.games) ? climbMatch.games.length : Object.keys(climbMatch.games).length))
  ));
  const fullMatch = hasInlineData ? climbMatch : ((climbMatch && ladderCache && ladderCache[climbMatch.id]) || climbMatch);
  const pts = extractClimbPoints(model, spec, fullMatch);
  out.score = pts.score;
  out.games = pts.games;
  out.need = pts.need;
  out.pct = pts.pct;
  return out;
}
function isStockfishModel(name) { return /^stockfish\b/i.test(String(name || "").trim()); }
function engineLeaderboardRows(list, live, winsTotals, ladderCache, nowMs) {
  const cur = (live && live.id) || (list && list.current) || "";
  const rawRows = ((list && list.tournaments) || []).filter(t => t && t.id);
  const byId = new Map();
  for (const t of rawRows) byId.set(t.id, t);
  if (cur) {
    const curObj = (live && live.id === cur ? live : null) || byId.get(cur) || { id: cur };
    byId.set(cur, curObj);
  }
  const allTours = Array.from(byId.values()).sort(tourNewestFirst);
  const totalsArr = Array.isArray(winsTotals) ? winsTotals
    : (winsTotals && Array.isArray(winsTotals.players) ? winsTotals.players : []);
  const groupedTotals = new Map(groupTrophies(totalsArr).map(p => [p.name, p]));
  const listTallies = new Map();
  const bumpTally = (canon, field) => {
    if (!canon || isStockfishModel(canon)) return;
    let e = listTallies.get(canon);
    if (!e) { e = { wins: 0, runners_up: 0 }; listTallies.set(canon, e); }
    e[field]++;
  };
  for (const t of allTours) {
    if (!t.finished) continue;
    const champ = canonicalModelName(t.champion || t.winner || "");
    if (champ) bumpTally(champ, "wins");
    const runner = canonicalModelName(t.runner_up || "");
    if (runner && runner !== champ) bumpTally(runner, "runners_up");
  }
  const climbs = climbRows(list, live, nowMs, ladderCache);
  const climbByEngine = new Map(climbs.map(r => [r.engine, r]));
  const specByEngine = new Map(CLIMB_ENGINES.map(s => [s.engine, s]));
  const models = new Set();
  for (const r of climbs) if (!isStockfishModel(r.engine)) models.add(r.engine);
  for (const [name, p] of groupedTotals.entries()) {
    if (!isStockfishModel(name) && (p.wins > 0 || p.runners_up > 0)) models.add(name);
  }
  for (const t of allTours) {
    const cached = ladderCache && ladderCache[t.id];
    for (const rawName of playerNamesOf(t, cached)) {
      const canon = canonicalModelName(rawName);
      if (canon && !isStockfishModel(canon)) models.add(canon);
    }
  }
  if (ladderCache && typeof ladderCache === "object") {
    for (const state of Object.values(ladderCache)) {
      if (!state || typeof state !== "object") continue;
      for (const rawName of playerNamesOf(state, null)) {
        const canon = canonicalModelName(rawName);
        if (canon && !isStockfishModel(canon)) models.add(canon);
      }
    }
  }
  const out = [];
  for (const model of models) {
    const spec = specByEngine.get(model) || null;
    const climb = climbByEngine.get(model) || null;
    let bestActive = climb ? climb.depth : null;
    let bestBeaten = null;
    let unadvancedDepth = null;
    let latest = climb ? byId.get(climb.id) || null : null;
    let climbMatch = null;
    for (const t of allTours) {
      const cached = ladderCache && ladderCache[t.id];
      const isDed = !!(spec && spec.dedicated && spec.prefixes.some(p => String(t.id || "").startsWith(p)));
      const matches = isDed || (spec ? tourHasSpec(t, spec, ladderCache)
        : playerNamesOf(t, cached).some(n => canonicalModelName(n) === model));
      if (!matches) continue;
      if (!latest || t.id === cur) latest = t;
      if (!isShowMatch(t) && t.updated_epoch_ms && (!climbMatch || t.id === cur)) climbMatch = t;
      const d = extractEngineDepthDetails(t, model, isDed, ladderCache);
      bestActive = pickHigherDepth(bestActive, d.active);
      bestBeaten = pickHigherDepth(bestBeaten, d.beaten);
      if (d.active !== null && d.beaten === null && d.unadvancedAtActive) {
        unadvancedDepth = pickHigherDepth(unadvancedDepth, d.active);
      }
    }
    if (ladderCache && typeof ladderCache === "object") {
      for (const state of Object.values(ladderCache)) {
        if (!state || typeof state !== "object") continue;
        const d = extractEngineDepthDetails(state, model, false, null);
        bestActive = pickHigherDepth(bestActive, d.active);
        bestBeaten = pickHigherDepth(bestBeaten, d.beaten);
        if (d.active !== null && d.beaten === null && d.unadvancedAtActive) {
          unadvancedDepth = pickHigherDepth(unadvancedDepth, d.active);
        }
      }
    }
    let beatenDepth = bestBeaten;
    if (beatenDepth === null && bestActive !== null) {
      if (typeof bestActive === "number" && bestActive > 1) {
        beatenDepth = depthRankValue(unadvancedDepth) === depthRankValue(bestActive) ? 0 : (bestActive - 1);
      } else {
        beatenDepth = 0;
      }
    }
    const tot = groupedTotals.get(model) || { wins: 0, runners_up: 0 };
    const lt = listTallies.get(model) || { wins: 0, runners_up: 0 };
    const wins = Math.max(tot.wins, lt.wins);
    const runners_up = Math.max(tot.runners_up, lt.runners_up);
    const isCur = !!(latest && latest.id === cur) || !!(climb && climb.current);
    const isLive = !!(climb && climb.live) || !!(isCur && latest && latest.finished === false && nowMs - (Number(latest.updated_epoch_ms) || 0) < 300000);
    const champ = latest ? canonicalModelName(latest.champion || latest.winner || "") : "";
    const status = isLive ? "LIVE"
      : latest && latest.finished && latest.abandoned ? "stopped"
      : latest && latest.finished ? (champ === model ? "won" : "finished")
      : latest && latest.finished === false ? "not finished"
      : "-";
    const depthLabel = formatDepthLabel(beatenDepth, bestActive);
    const depthTitle = formatDepthTitle(beatenDepth, bestActive);
    const progress = climbProgress(model, spec, climbMatch, latest, beatenDepth, bestActive, nowMs, ladderCache);
    out.push({
      model,
      depth: bestActive || null,
      activeDepth: bestActive || null,
      beatenDepth,
      depthLabel,
      depthTitle,
      progress,
      pointsLabel: formatPointsLabel(progress),
      wins,
      runners_up,
      status,
      live: isLive,
      at: Number(latest && latest.updated_epoch_ms) || 0,
      id: (climb && climb.id) || (latest && latest.id) || "",
      current: isCur,
      title: (climb && climb.title) || (latest && (latest.title || latest.id)) || model,
    });
  }
  const pctRank = r => (r.progress && typeof r.progress.pct === "number" ? r.progress.pct : -1);
  const scoreRank = r => (r.progress && typeof r.progress.score === "number" ? r.progress.score : -1);
  out.sort((a, b) =>
    (pctRank(b) - pctRank(a))
    || (scoreRank(b) - scoreRank(a))
    || (depthRankValue(b.beatenDepth) - depthRankValue(a.beatenDepth))
    || (depthRankValue(b.activeDepth) - depthRankValue(a.activeDepth))
    || (b.wins - a.wins)
    || (b.runners_up - a.runners_up)
    || (Number(b.live) - Number(a.live))
    || a.model.toLowerCase().localeCompare(b.model.toLowerCase())
  );
  return out.map((r, i) => ({ rank: i + 1, ...r }));
}
function ladderArchiveIdsToFetch(list, live, ladderCache) {
  const rows = ((list && list.tournaments) || []).filter(t => t && t.id);
  const cur = (live && live.id) || (list && list.current) || "";
  const curObj = cur ? ((live && live.id === cur ? live : null) || rows.find(x => x.id === cur) || { id: cur }) : null;
  const ids = [];
  const seen = new Set();
  for (const spec of CLIMB_ENGINES) {
    const isCur = !!(curObj && tourHasSpec(curObj, spec, ladderCache));
    const t = (isCur && !isShowMatch(curObj)) ? curObj
      : (rows.filter(x => tourHasSpec(x, spec, ladderCache) && !isShowMatch(x)).sort(tourNewestFirst)[0]
         || (isCur ? curObj : rows.filter(x => tourHasSpec(x, spec, ladderCache)).sort(tourNewestFirst)[0]));
    if (!t || !t.id) continue;
    if (ladderCache && Object.prototype.hasOwnProperty.call(ladderCache, t.id)) continue;
    if (t.id === cur && live && live.id === cur) continue;
    const hasInlineGames = !!(t.games && typeof t.games === "object" && (Array.isArray(t.games) ? t.games.length : Object.keys(t.games).length));
    if (t.ladder || (Array.isArray(t.standings) && t.standings.length) || hasInlineGames) continue;
    if (!seen.has(t.id)) { seen.add(t.id); ids.push(t.id); }
  }
  return ids;
}
// CLIMBS-END
let climbLive = null;         // the current match when it was last seen: the list has only its id
const ladderArchiveCache = {};        // archive id -> fetched full state (cached once per id)
const ladderArchiveInFlight = new Set();
function agoLabel(ms, nowMs) {
  const min = Math.floor((nowMs - ms) / 60000);
  if (!(ms > 0)) return "";
  if (min < 1) return "just now";
  if (min < 60) return `${min} min ago`;
  return min < 1440 ? `${Math.floor(min / 60)} h ago` : `${Math.floor(min / 1440)} d ago`;
}
const TILE_NAMES = { "uci-vijo-neo": "vijo-neo", "uci-vijo-op": "vijo-op", "uci_carlsen_mind": "carlsen mind",
  "uci_natural_theory": "natural", "ai_natural_neon": "neon", "Queen (pawn-8 4-bit)": "Queen 4-bit" };
const CUP = '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M7 2h10v2h4v3a5 5 0 0 1-5 5h-.1A5 5 0 0 1 13 14.9V19h4v3H7v-3h4v-4.1A5 5 0 0 1 8.1 12H8a5 5 0 0 1-5-5V4h4V2zm10 4v4a3 3 0 0 0 2-3V6h-2zM5 6v1a3 3 0 0 0 2 3V6H5z"/></svg>';
// Line 2 of an engine tile: what it has beaten and what comes next.
function climbRungText(r) {
  const nameOf = d => d === "unlimited" ? "full strength" : `depth ${d}`;
  const next = r.progress.next, beat = depthRankValue(r.beatenDepth) > 0;
  if (!beat) return next ? `Trying ${nameOf(next)}` : "";
  return `Beat ${nameOf(r.beatenDepth)}${next ? `, ${r.progress.climbing ? "trying" : "next is"} ${next === "unlimited" ? "full strength" : next}` : ""}`;
}
// Line 3: the try that is running or the last one. { live, text }
function climbNowText(r, nowMs) {
  const p = r.progress, ago = agoLabel(p.at, nowMs);
  const points = p.score === null ? ""
    : (p.need !== null ? `${p.score} of ${p.need} points`
      : (p.games > 0 ? `${p.score}/${p.games} pts (${Math.round((p.pct || 0) * 100)}%)` : `${p.score} pts`));
  const shortPts = p.score === null ? ""
    : (p.games > 0 ? `${p.score}/${p.games} pts (${Math.round((p.pct || 0) * 100)}%)`
      : (p.need !== null ? `${p.score}/${p.need} pts` : `${p.score} pts`));
  if (r.live && p.show) return { live: "LIVE", text: "friendly match" };
  const tryName = p.attempt ? `try ${p.attempt}` : "climb match";
  if (r.live) return { live: "LIVE", text: points ? `${tryName}: ${points}` : tryName };
  if (p.climbing) {
    const name = tryName[0].toUpperCase() + tryName.slice(1);
    return { live: "", text: p.result === "playing" ? `${name}: ${points || "waiting"}, ${ago}` : `${name}${p.result ? " " + p.result : ""}${shortPts ? `, ${shortPts}` : ""} ${ago}` };
  }
  if (p.show) return { live: "", text: `Paused, friendly ${agoLabel(r.at, nowMs)}` };
  return { live: "", text: `Paused${shortPts ? `, ${shortPts}` : ""}${ago ? " " + ago : ""}` };
}
// One tile per engine: the depth it has beaten, the next one, how the current try goes. Tap = its newest match.
function renderClimbs() {
  const el = document.getElementById("climbs");
  if (data && data.id && !data.archived && (!archiveId || (tourList && data.id === tourList.current))) climbLive = data;
  const nowMs = Date.now() + serverSkewMs;
  const rows = engineLeaderboardRows(tourList, climbLive, data && data.tournament_wins, ladderArchiveCache, nowMs).filter(r => r.id);
  const shown = (data && data.id) || archiveId;
  setHTML(el, '<span class="climb-head">Engine climbs vs Stockfish 19 (ordered by points)</span>' + rows.map(r => {
    const now = climbNowText(r, nowMs), p = r.progress;
    const bar = r.live && !p.show && p.score !== null && (p.need > 0 || p.games > 0)
      ? `<span class="et-bar"><i style="width:${p.need > 0 ? Math.min(100, Math.round(100 * p.score / p.need)) : Math.min(100, Math.round(100 * (p.pct || 0)))}%"></i></span>`
      : "";
    const note = p.show ? " A friendly match is for watching and does not count for the climb." : p.need ? ` ${p.need} points win this try.` : "";
    const wins = r.wins ? `<span class="et-wins" aria-label="${r.wins} tournament wins">${CUP}${r.wins}</span>` : "";
    return `<a class="${r.live ? "live" : ""}" href="?id=${encodeURIComponent(r.id)}" data-climb="${esc(r.id)}"${r.current ? " data-climb-current" : ""}${r.id === shown ? ` aria-current="page"` : ""} title="${esc(r.model)}: ${esc(r.depthTitle)}.${esc(note)} Open the newest match: ${esc(r.title)}">`
      + `<span class="et-name">${logo(r.model)}<span class="et-n">${esc(TILE_NAMES[r.model] || r.model)}</span>${wins}</span>`
      + `<span class="et-rung">${esc(climbRungText(r))}</span>${bar}`
      + `<span class="et-sub">${now.live ? `<span class="et-when">${now.live}</span> ` : ""}${esc(now.text)}</span></a>`;
  }).join(""));
  el.hidden = !rows.length;
}
function renderEngineLeaderboard() {
  const card = document.getElementById("engineLeaderboardCard");
  const el = document.getElementById("engineLeaderboard");
  if (!card || !el) return;
  const totals = data && data.tournament_wins;
  const rows = engineLeaderboardRows(tourList, climbLive || (data && data.id && !data.archived ? data : null), totals, ladderArchiveCache, Date.now() + serverSkewMs);
  card.hidden = !rows.length;
  if (!rows.length) { setHTML(el, ""); return; }
  const shown = (data && data.id) || archiveId;
  const body = rows.map(r => {
    const cls = r.live ? "live" : (r.status === "won" ? "won" : (r.status === "stopped" ? "stopped" : ""));
    const linkAttrs = r.id ? ` data-climb="${esc(r.id)}"${r.current ? " data-climb-current" : ""}${r.id === shown ? ` aria-current="page"` : ""} title="Open latest match: ${esc(r.title)}"` : "";
    const label = r.id
      ? `<a href="?id=${encodeURIComponent(r.id)}" class="elb-name">${logo(r.model)}<span>${esc(r.model)}</span></a>`
      : `<span class="elb-name">${logo(r.model)}<span>${esc(r.model)}</span></span>`;
    const depthCell = r.depthTitle ? `<td class="elb-depth" title="${esc(r.depthTitle)}">${esc(r.depthLabel)}</td>` : `<td class="elb-depth">${esc(r.depthLabel)}</td>`;
    return `<tr class="elb-row"${linkAttrs}><td class="num">${r.rank}</td><td class="elb-model">${label}</td><td class="num elb-pts">${esc(r.pointsLabel || "-")}</td>${depthCell}<td class="num"><b>${r.wins}</b></td><td class="num">${r.runners_up}</td><td><span class="elb-st ${cls}">${esc(r.status)}</span></td></tr>`;
  }).join("");
  setHTML(el, `<div class="elb-wrap"><table><thead><tr><th class="num">#</th><th>Model</th><th class="num">Pts</th><th class="num">SF19 Rung</th><th class="num">Wins</th><th class="num">2nd</th><th>Status</th></tr></thead><tbody>${body}</tbody></table></div>`);
}
// While an earlier match is on the page, the state of the current one is not loaded. Fetch it only when it is an engine climb.
async function pollClimbLive() {
  const cur = tourList && tourList.current;
  if (!archiveId || archiveId === cur || !cur || !CLIMB_ENGINES.some(e => e.prefixes.some(p => cur.startsWith(p)))) {
    if (archiveId && climbLive && climbLive.id !== cur) climbLive = null;
    return;
  }
  const since = climbLive && climbLive.id === cur && climbLive.updated_epoch_ms ? `?since=${encodeURIComponent(climbLive.updated_epoch_ms)}` : "";
  const res = await fetch(`${API_BASE}/api/tournament${since}`, { cache: "no-store" });
  const got = res.ok ? await res.json() : null;
  if (got && got.id) climbLive = got;
}
// Fetch the latest archive per engine lacking inline depth (deduped, cached on valid response only).
async function pollLadderArchives() {
  if (!tourList || !Array.isArray(tourList.tournaments)) return;
  const cur = tourList.current || "";
  const liveState = climbLive || (data && data.id && !data.archived ? data : null);
  const ids = ladderArchiveIdsToFetch(tourList, liveState, ladderArchiveCache);
  let changed = false;
  for (const id of ids) {
    if (Object.prototype.hasOwnProperty.call(ladderArchiveCache, id) || ladderArchiveInFlight.has(id)) continue;
    if (id === cur && liveState && liveState.id === id && liveState.ladder) {
      if (liveState.finished !== false) {
        ladderArchiveCache[id] = liveState;
        changed = true;
      }
      continue;
    }
    ladderArchiveInFlight.add(id);
    try {
      const res = await fetch(`${API_BASE}/api/tournament?id=${encodeURIComponent(id)}`, { cache: "no-store" });
      if (res.ok) {
        const got = await res.json();
        if (got && typeof got === "object" && got.id && !(id === cur && got.finished === false)) {
          ladderArchiveCache[id] = got;
          changed = true;
        }
      }
    } catch (e) {
      /* transient error: leave uncached so a later poll can retry */
    } finally {
      ladderArchiveInFlight.delete(id);
    }
  }
  if (changed) { renderClimbs(); renderEngineLeaderboard(); }
}
function tourLabel(t) {
  const n = t.number ? `#${t.number}` : (t.title || t.id);
  const d = t.updated_epoch_ms ? new Date(t.updated_epoch_ms) : null;
  const when = d && !isNaN(d) ? d.toLocaleDateString([], { day: "numeric", month: "short" }) : "";
  const res = t.champion ? `won by ${t.champion}` : (t.finished ? "finished" : "not finished");
  return `${n} - ${res}${when ? ` - ${when}` : ""}`;
}
function renderTourPick() {
  const box = document.getElementById("tourPick"), sel = document.getElementById("tourSelect");
  const cur = tourList ? tourList.current : null;
  const rows = tourList ? (tourList.tournaments || []).filter(t => t && t.id && t.id !== cur && (t.games || 0) > 0) : [];
  box.hidden = !rows.length && !archiveId;
  if (data && data.id && !data.archived && data.number) liveNumber = data.number;
  const sig = JSON.stringify([cur, liveNumber, archiveId, rows.map(t => [t.id, t.champion, t.finished, t.updated_epoch_ms])]);
  if (sel._sig === sig || document.activeElement === sel) return;   // never rebuilt while the list is open
  sel._sig = sig;
  const extra = archiveId && archiveId !== cur && !rows.some(t => t.id === archiveId) ? [{ id: archiveId, title: archiveId, finished: true }] : [];
  sel.innerHTML = `<option value="">Live now${liveNumber ? ` - #${esc(liveNumber)}` : ""}</option>`
    + extra.concat(rows).map(t => `<option value="${esc(t.id)}">${esc(tourLabel(t))}</option>`).join("");
  sel.value = archiveId && archiveId !== cur ? archiveId : "";
}
function renderArchiveBar() {
  const el = document.getElementById("archiveBar");
  let msg = "";
  if (archiveId && archiveMissing) msg = "That tournament is not in the archive.";
  else if (archiveId && (!data || data.id !== archiveId)) msg = "Loading the tournament...";
  else if (isArchive()) {
    const k = ko(), champ = (k && k.champion) || data.winner || "";
    const em = engineMatch();
    msg = `Earlier ${em ? "match" : "tournament"}: <b>${esc(data.title || data.id)}</b>${champ ? ` - ${em ? "winner" : "champion"} <b>${pn(champ)}</b>` : (data.finished ? "" : " - not finished")}`
      + ` - last move ${esc(lastUpdateText())}. Pick any game under Rounds to replay it.`;
  }
  if (!msg) { el.hidden = true; return; }
  setHTML(el, `<span>${msg}</span><button type="button" class="linkbtn small" data-live-now>Back to the live tournament</button>`);
  el.hidden = false;
}
// Show another tournament without a page reload: id null = the live one. push adds a history entry.
function setArchive(id, push) {
  id = id || null;
  if (id === archiveId) return;
  archiveId = id;
  archiveMissing = false;
  if (push) {
    const sp = new URLSearchParams(location.search);
    if (id) sp.set("id", id); else sp.delete("id");
    const qs = sp.toString();
    try { history.pushState(null, "", location.pathname + (qs ? `?${qs}` : "")); } catch (e) { /* ignore */ }
  }
  newTournament();   // game ids repeat in every tournament: drop the boards on screen
  commentaryQueue.length = 0;
  stopClip();
  for (const k of Object.keys(replayEval)) delete replayEval[k];
  for (const k of Object.keys(moveCounts)) delete moveCounts[k];
  data = null;
  const wait = document.createElement("div");
  wait.className = "empty card";
  wait.textContent = id ? "Loading the tournament..." : "Back to the live tournament...";
  document.getElementById("boards").replaceChildren(wait);
  document.body.classList.remove("archive", "no-think");
  render();
  renderBanner();
  window.scrollTo(0, 0);
  poll();
}
async function pollTournaments() {
  try {
    const res = await fetch(`${API_BASE}/api/tournaments`, { cache: "no-store" });
    if (!res.ok) return;
    const j = await res.json();
    if (j && Array.isArray(j.tournaments)) {
      tourList = j;
      renderTourPick();
      renderClimbs();
      renderEngineLeaderboard();
      await pollClimbLive();
      renderClimbs();
      renderEngineLeaderboard();
      await pollLadderArchives();
    }
  } catch (e) { /* the list is a bonus: keep the last one */ }
}
// MEMORY-MD-START
// A memory file is plain Markdown written by a model: headings, bullets and paragraphs only, all escaped.
function memoryHtml(text) {
  const safe = t => String(t).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const inline = t => safe(t).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
  let html = "", list = false;
  const close = () => { if (list) { html += "</ul>"; list = false; } };
  for (const raw of String(text || "").split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) { close(); continue; }
    const h = line.match(/^(#{1,6})\s+(.*)$/);
    const b = line.match(/^[-*]\s+(.*)$/);
    if (h) { close(); if (h[1].length > 1) html += `<h3>${inline(h[2])}</h3>`; }   // the "# Chess memory" title repeats the row
    else if (b) { if (!list) { html += "<ul>"; list = true; } html += `<li>${inline(b[1])}</li>`; }
    else { close(); html += `<p>${inline(line)}</p>`; }
  }
  close();
  return html;
}
// MEMORY-MD-END
let memoryData = null;        // /api/memory: {repo_url, players: [{name, folder, text, bytes, updated_epoch_ms, notes, games, url}]}
let memoryAt = 0;
function agoText(ms) {
  const s = Math.max(0, (Date.now() - ms) / 1000);
  if (s < 90) return "just now";
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 129600) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} days ago`;
}
function renderMemory() {
  const rows = memoryData && Array.isArray(memoryData.players) ? memoryData.players.filter(p => p && p.folder && p.text) : [];
  document.getElementById("extras").hidden = !rows.length;
  document.getElementById("learntBtn").hidden = !rows.length;
  if (!rows.length) return;
  const repo = memoryData.repo_url && /^https:\/\//.test(memoryData.repo_url) ? memoryData.repo_url : "";
  setHTML(document.getElementById("learntIntro"), "After every game each AI rewrites its own memory file, and it reads that file again before every move of the next game. "
    + "It can read the other AIs' files too, but it can only write its own."
    + (repo ? ` Every file, note and game review is public: <a href="${esc(repo)}" target="_blank" rel="noopener">open the memory repository</a>.` : ""));
  const list = document.getElementById("learntList");
  const seen = new Set();
  for (const p of rows) {
    seen.add(p.folder);
    let el = list.querySelector(`details[data-folder="${CSS.escape(p.folder)}"]`);
    if (!el) {
      el = document.createElement("details");
      el.className = "lm";
      el.dataset.folder = p.folder;
      el.innerHTML = `<summary></summary><div class="lm-body"></div>`;
      list.appendChild(el);
    }
    const bits = [`${(p.bytes / 1000).toFixed(1)} KB`, p.updated_epoch_ms ? `updated ${agoText(p.updated_epoch_ms)}` : "",
      p.games ? `${p.games} game review${p.games === 1 ? "" : "s"}` : "", p.notes ? `${p.notes} note${p.notes === 1 ? "" : "s"}` : "",
      p.playing === false ? "not in this tournament" : ""].filter(Boolean).join(" - ");
    setHTML(el.firstElementChild, `<span class="nm">${pn(p.name)}</span><span class="meta">${esc(bits)}</span>`);
    const url = p.url && /^https:\/\//.test(p.url) ? p.url : "";
    setHTML(el.lastElementChild, memoryHtml(p.text)
      + (url ? `<div class="lm-foot"><a href="${esc(url)}" target="_blank" rel="noopener">All of its notes and game reviews</a></div>` : ""));
  }
  list.querySelectorAll("details[data-folder]").forEach(el => { if (!seen.has(el.dataset.folder)) el.remove(); });
}
async function pollMemory() {
  try {
    const res = await fetch(`${API_BASE}/api/memory`, { cache: "no-store" });
    if (!res.ok) return;
    const j = await res.json();
    if (j && Array.isArray(j.players)) { memoryData = j; memoryAt = Date.now(); renderMemory(); }
  } catch (e) { /* keep what is shown */ }
}
if (!STREAM) {
  document.getElementById("tourSelect").addEventListener("change", ev => { const id = ev.target.value || null; ev.target.blur(); setArchive(id, true); });
  document.getElementById("learntBtn").addEventListener("click", () => {
    const box = document.getElementById("learnt");
    box.open = true;
    box.scrollIntoView({ behavior: "smooth", block: "start" });
  });
  document.addEventListener("click", ev => { if (ev.target.closest("[data-live-now]")) setArchive(null, true); });
  document.getElementById("climbs").addEventListener("click", ev => {
    const link = ev.target.closest("[data-climb]");
    if (!link || ev.ctrlKey || ev.metaKey || ev.shiftKey || ev.altKey) return;   // a new tab or window: the browser's own way
    ev.preventDefault();
    setArchive(link.hasAttribute("data-climb-current") ? null : link.dataset.climb, true);
  });
  document.getElementById("engineLeaderboard").addEventListener("click", ev => {
    const link = ev.target.closest("[data-climb]");
    if (!link || ev.ctrlKey || ev.metaKey || ev.shiftKey || ev.altKey) return;
    ev.preventDefault();
    setArchive(link.hasAttribute("data-climb-current") ? null : link.dataset.climb, true);
  });
  pollTournaments();
  setInterval(pollTournaments, 60000);
  pollMemory();
  setInterval(pollMemory, 120000);   // a file changes once per game
}
// Liveness beacon for the stream watchdog. Chrome can lose its network silently while the page's
// timers keep running: fetch() then throws, poll() keeps the last frame, and the encoder keeps
// sending that frozen frame. stream.sh reads these stamps over CDP and reloads or restarts the
// browser when no poll has reached the viewer for a while.
window.__aichessHealth = { startedAt: Date.now(), pollOkAt: 0, pollErrAt: 0, pollOk: 0, pollErr: 0, id: null };
function healthOk() {
  const h = window.__aichessHealth;
  h.pollOkAt = Date.now(); h.pollOk++;
  h.id = (data && data.id) || null;
}
function healthErr() {
  const h = window.__aichessHealth;
  h.pollErrAt = Date.now(); h.pollErr++;
}
async function poll() {
  const want = archiveId;
  if (want && isArchive()) return;   // an earlier tournament never changes: it is loaded once
  try {
    let q = want ? `?id=${encodeURIComponent(want)}` : "";
    // Hosted: ask only for a newer state; the answer is a tiny {"unchanged": true} when nothing moved.
    if (HOSTED && data && data.updated_epoch_ms) q += `${q ? "&" : "?"}since=${encodeURIComponent(data.updated_epoch_ms)}`;
    const res = await fetch(`${API_BASE}/api/tournament${q}`, { cache: "no-store" });
    healthOk();   // any HTTP answer proves the page can still reach the viewer
    const sentAt = Date.now();
    if (want !== archiveId) return;   // another tournament was picked while this answer was on its way
    if (want && res.status === 404) { archiveMissing = true; renderArchiveBar(); return; }
    if (HOSTED && !res.ok) { feedFailed = true; renderBanner(); return; }
    if (res.ok) {
      const got = await res.json();
      if (want !== archiveId) return;
      if (HOSTED && got && got.unchanged) {
        feedFailed = false;
        if (!data) return;
        // Same state: only its age fields move on.
        if (typeof got.state_age_s === "number") data.state_age_s = got.state_age_s;
        if (got.server_now_ms) data.server_now_ms = got.server_now_ms;
      } else {
        if (data && got && got.id && data.id && got.id !== data.id) newTournament();
        data = got;
      }
      stateAt = Date.now();
      feedFailed = false;
      if (data.server_now_ms) serverSkewMs = data.server_now_ms - Math.round((sentAt + Date.now()) / 2);
      polls++;
      if (isArchive()) {   // history: just the boards, the tables and the replays
        const k = ko();
        if (k && k.champion) champSeen = k.champion;
        render();
        renderBanner();
        return;
      }
      soundForNewMoves();
      render();
      autoTick();
      maybeIntro();
      maybeRoundCard();
      directorTick();
      checkChampion();
      renderBanner();
    }
  } catch (e) {
    healthErr();
    if (HOSTED) { feedFailed = true; renderBanner(); }
    /* keep the last frame */
  }
}
// A header that wraps onto more rows (narrow screens) takes height from the focused board, so the
// whole card still fits the screen; a one-row header changes nothing.
(function watchHeader() {
  const hdr = document.querySelector("header"), tick = document.getElementById("ticker");
  const ban = document.getElementById("hostedBanner");   // hosted page only
  const arch = document.getElementById("archiveBar");
  const top = document.getElementById("topBracket");      // the road to the final across the top
  const set = () => {
    const bars = (ban ? ban.offsetHeight : 0) + arch.offsetHeight + (top && !top.hidden ? top.offsetHeight : 0);
    document.documentElement.style.setProperty("--hdr-extra", Math.max(0, hdr.offsetHeight + tick.offsetHeight + bars - 60) + "px");
    document.documentElement.style.setProperty("--chrome-h", (hdr.offsetHeight + tick.offsetHeight + bars) + "px");
    syncGridCards();
  };
  const boards = document.getElementById("boards");
  try { const ro = new ResizeObserver(set); ro.observe(hdr); ro.observe(tick); ro.observe(arch); if (ban) ro.observe(ban); if (top) ro.observe(top); if (boards) ro.observe(boards); } catch (e) { window.addEventListener("resize", set); }
  window.addEventListener("resize", syncGridCards);
  set();
})();
function hasLiveHumanGame() {
  if (isArchive() || !data || !data.games) return false;
  return Object.values(data.games).some(g => g && isGameLive(g) && !gameOver(g) && (g.human_side === "white" || g.human_side === "black"));
}
async function pollLoop() {
  await poll();
  setTimeout(pollLoop, (!HOSTED || hasLiveHumanGame()) ? 1000 : 2000);
}
pollLoop();
setInterval(render, 500);   // clocks tick between polls; unchanged parts are not touched
setInterval(autoTick, 500);   // the dwell limits hold to half a second, also when a poll is slow
setInterval(renderBanner, 1000);   // the age and retry countdown tick between answers, also with no data at all
</script>
</body>
</html>
"""


# The maker logos: one hidden sprite at the top of <body>, and the tooltip names for the page script.
PAGE = PAGE.replace("<!--LOGO-SPRITE-->", aichess_logos.sprite()).replace("__MAKER_LABELS__", json.dumps(aichess_logos.LABELS))

DEFAULT_ENGINE = ROOT / "out" / "engines" / "stockfish-19" / "stockfish" / "stockfish-windows-x86-64-universal.exe"


class SharedEngine:
    """One Stockfish process for both the eval bar (Analyzer) and the move marks (Annotator), one search at a
    time (--one-engine, the VPS default: two processes with large hashes cost about 930 MB of RAM)."""

    def __init__(self, path: Path, threads: int = 1, hash_mb: int = 64) -> None:
        import chess.engine

        self.engine = chess.engine.SimpleEngine.popen_uci(str(path))
        self.engine.configure({"Threads": threads, "Hash": hash_mb})
        self.id = self.engine.id
        self.lock = threading.Lock()

    def analyse(self, *args, **kwargs):
        with self.lock:
            return self.engine.analyse(*args, **kwargs)

    def configure(self, options: dict) -> None:
        pass   # set once at start for both users


class Analyzer:
    """Viewer-only Stockfish analysis (never sent to the players).

    Live positions are searched in short slices, round robin, until they reach the target
    depth; Stockfish's hash makes every slice continue deeper. Replay positions asked for by
    the page join the queue behind the live ones.
    """

    def __init__(self, path: Path, slice_s: float = 0.8, target_depth: int = 26, threads: int = 4, hash_mb: int = 512,
                 shared: "SharedEngine | None" = None) -> None:
        import chess.engine

        if shared is not None:
            self.engine = shared
        else:
            # The engine can be slow to answer uci under load (a match using the same
            # binary): retry instead of leaving the page with no analysis at all.
            last: Exception | None = None
            for attempt in range(3):
                try:
                    self.engine = chess.engine.SimpleEngine.popen_uci(str(path))
                    self.engine.configure({"Threads": threads, "Hash": hash_mb})
                    break
                except Exception as exc:      # noqa: BLE001 - report the last failure below
                    last = exc
                    time.sleep(2 + 2 * attempt)
            else:
                raise RuntimeError(f"analysis engine did not start: {last}")
        self.name = self.engine.id.get("name", "Stockfish")
        self.slice_s = slice_s
        self.target_depth = target_depth
        self.cache: dict[str, dict] = {}
        self.live: list[str] = []
        self.extra: list[str] = []
        self.lock = threading.Lock()
        self.wake = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def want(self, live: list[str] | None = None, extra: str | None = None) -> None:
        with self.lock:
            if live is not None:
                self.live = list(dict.fromkeys(live))
            if extra and extra not in self.extra:
                self.extra = (self.extra + [extra])[-6:]
        self.wake.set()

    def get(self, fen: str) -> dict | None:
        with self.lock:
            return self.cache.get(fen)

    def _next(self) -> str | None:
        with self.lock:
            queue = self.live + [f for f in self.extra if f not in self.live]
            pending = [f for f in queue if self.cache.get(f, {}).get("depth", 0) < self.target_depth]
            if not pending:
                return None
            # Shallowest first, so every live board gets a quick number before any goes deep.
            return min(pending, key=lambda f: (self.cache.get(f, {}).get("depth", 0), queue.index(f)))

    def _loop(self) -> None:
        import chess
        import chess.engine

        while True:
            fen = self._next()
            if fen is None:
                self.wake.wait(1.0)
                self.wake.clear()
                continue
            board = chess.Board(fen)
            if board.is_game_over():
                with self.lock:
                    self.cache[fen] = {"fen": fen, "depth": 99, "over": True, "engine": self.name}
                continue
            try:
                info = self.engine.analyse(board, chess.engine.Limit(time=self.slice_s))
            except Exception as exc:  # engine crash: report and stop analysing
                with self.lock:
                    self.cache[fen] = {"fen": fen, "depth": 99, "error": str(exc), "engine": self.name}
                continue
            score = info.get("score")
            white = score.white() if score is not None else None
            pv = info.get("pv") or []
            result = {
                "fen": fen,
                "engine": self.name,
                "depth": int(info.get("depth") or 0),
                "cp": white.score() if white is not None and not white.is_mate() else None,
                "mate": white.mate() if white is not None and white.is_mate() else None,
                "best": board.san(pv[0]) if pv else "",
                "pv": board.variation_san(pv[:8]) if pv else "",
            }
            with self.lock:
                old = self.cache.get(fen)
                if old is None or result["depth"] >= old.get("depth", 0):
                    self.cache[fen] = result
                if len(self.cache) > 4000:
                    for key in list(self.cache)[:1000]:
                        self.cache.pop(key, None)


# ---- move annotations (NAG symbols) ---------------------------------------------------------
# Lichess method: a centipawn score becomes a win chance for the side to move, and a move is
# judged by how much win chance the mover gave away. Only ?? ? ?! and ! are produced; this
# viewer never invents !! (brilliant) or !? (interesting): those need a human judgement that a
# win-chance drop cannot measure.
NAG_DEPTH = 16
NAG_MULTIPV = 2
WIN_K = 0.00368208
MATE_CP = 10000
CP_CLAMP = 1000
BLUNDER_DROP = 30.0
MISTAKE_DROP = 20.0
INACCURACY_DROP = 10.0
GOOD_GAP = 10.0
DECIDED_LOW, DECIDED_HIGH = 10.0, 90.0


def win_percent(cp: float) -> float:
    """Win chance (0-100) for the side whose point of view `cp` is in."""
    cp = max(-CP_CLAMP, min(CP_CLAMP, float(cp)))
    return 50 + 50 * (2 / (1 + math.exp(-WIN_K * cp)) - 1)


def score_cp(cp: int | None, mate: int | None) -> int:
    """One number per score: mate in N for the side to move = +10000, being mated = -10000."""
    if mate is not None:
        return MATE_CP if mate > 0 else -MATE_CP
    return int(cp or 0)


def classify_move(best_cp: int, second_cp: int | None, best_uci: str | None, played_uci: str, after_cp: int) -> str:
    """NAG for one played move. Every score is from the mover's point of view.

    best_cp / second_cp: MultiPV 1 and 2 of the position before the move.
    after_cp: the position after the move (negated side-to-move score).
    """
    before = win_percent(best_cp)
    drop = before - win_percent(after_cp)
    if played_uci != best_uci:  # the engine's own first choice is never called a mistake
        if drop >= BLUNDER_DROP:
            return "??"
        if drop >= MISTAKE_DROP:
            return "?"
        if drop >= INACCURACY_DROP:
            return "?!"
        return ""
    if second_cp is None or not (DECIDED_LOW <= before <= DECIDED_HIGH):
        return ""
    if before - win_percent(second_cp) >= GOOD_GAP:
        return "!"
    return ""


def annotate_plies(moves_uci: list[str], records: list[dict | None]) -> dict[str, str]:
    """{ply: mark} for every move whose before and after positions are analysed.

    records[i] is the position after i plies: {"cp", "second", "best", "over"} with scores
    from the side to move's point of view.
    """
    out: dict[str, str] = {}
    for ply in range(1, len(moves_uci) + 1):
        before = records[ply - 1] if ply - 1 < len(records) else None
        after = records[ply] if ply < len(records) else None
        if not before or not after or before.get("over"):
            continue
        mark = classify_move(int(before["cp"]), before.get("second"), before.get("best"), moves_uci[ply - 1], -int(after["cp"]))
        if mark:
            out[str(ply)] = mark
    return out


def state_slug(state_path: Path) -> str:
    name = Path(state_path).name
    return name[: -len("-tournament.json")] if name.endswith("-tournament.json") else Path(state_path).stem


def annotations_path(state_path: Path) -> Path:
    return Path(state_path).parent / f"{state_slug(state_path)}-annotations.json"


class Annotator:
    """Marks every played move of every game in the background (viewer only).

    A separate Stockfish process from Analyzer, fixed depth with MultiPV 2. Position results
    live in memory and in <slug>-annotations.json next to the state file, so a restart only
    analyses positions it has not seen.
    """

    def __init__(self, path: Path, depth: int = NAG_DEPTH, threads: int = 2, hash_mb: int = 128,
                 shared: "SharedEngine | None" = None) -> None:
        self.shared = shared
        self.engine_path = Path(path)
        self.depth = depth
        self.threads = threads
        self.hash_mb = hash_mb
        self.name = "Stockfish"
        self.error = ""
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.positions: dict[Path, dict[str, dict]] = {}      # state path -> fen -> record
        self.games: dict[Path, dict[str, dict]] = {}          # state path -> game id -> {uci, fens, live, order}
        self.dirty: dict[Path, int] = {}
        self.started = False

    def start(self) -> "Annotator":
        if not self.started:
            self.started = True
            threading.Thread(target=self._loop, daemon=True).start()
        return self

    # -- sidecar ----------------------------------------------------------------------------
    def _load(self, state_path: Path) -> None:
        if state_path in self.positions:
            return
        known: dict[str, dict] = {}
        side = annotations_path(state_path)
        try:
            saved = json.loads(side.read_text(encoding="utf-8"))
            if int(saved.get("depth") or 0) >= self.depth:
                known = dict(saved.get("positions") or {})
        except (OSError, ValueError):
            pass
        self.positions[state_path] = known

    def save(self, state_path: Path) -> None:
        with self.lock:
            positions = dict(self.positions.get(state_path) or {})
            self.dirty[state_path] = 0
        side = annotations_path(state_path)
        try:  # merge with whatever another viewer instance wrote meanwhile
            saved = json.loads(side.read_text(encoding="utf-8"))
            if int(saved.get("depth") or 0) == self.depth:
                positions = {**(saved.get("positions") or {}), **positions}
        except (OSError, ValueError):
            pass
        payload = {"engine": self.name, "depth": self.depth, "multipv": NAG_MULTIPV, "updated_epoch_ms": int(time.time() * 1000), "positions": positions}
        tmp = side.with_name(f"{side.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, side)
        except OSError as exc:
            print(f"annotations: could not write {side}: {exc}", flush=True)

    # -- requests ---------------------------------------------------------------------------
    def watch(self, state_path: Path, state: dict) -> None:
        import chess

        state_path = Path(state_path)
        with self.lock:
            self._load(state_path)
            games = self.games.setdefault(state_path, {})
            for order, (gid, game) in enumerate((state.get("games") or {}).items()):
                ucis = [m.get("uci") for m in (game.get("moves") or []) if m.get("uci")]
                have = games.get(gid)
                if have is None or have["uci"] != ucis[: len(have["uci"])]:
                    board = chess.Board()   # new game, or the history changed: start over
                    have = {"uci": [], "fens": [board.fen()], "board": board}
                    games[gid] = have
                for uci in ucis[len(have["uci"]):]:   # only the new moves
                    try:
                        have["board"].push_uci(uci)
                    except ValueError:
                        break
                    have["uci"].append(uci)
                    have["fens"].append(have["board"].fen())
                have["live"] = game.get("status") == "live"
                have["order"] = order
        self.wake.set()

    def annotations(self, state_path: Path) -> dict[str, dict[str, str]]:
        with self.lock:
            known = self.positions.get(Path(state_path)) or {}
            games = self.games.get(Path(state_path)) or {}
            return {gid: annotate_plies(g["uci"], [known.get(f) for f in g["fens"]]) for gid, g in games.items()}

    def known(self, state_path: Path) -> dict:
        """Every analysed position so far: {fen: {"cp", "second", "best", "over"}} (a copy)."""
        with self.lock:
            return dict(self.positions.get(Path(state_path)) or {})

    def progress(self, state_path: Path) -> dict:
        with self.lock:
            known = self.positions.get(Path(state_path)) or {}
            fens = {f for g in (self.games.get(Path(state_path)) or {}).values() for f in g["fens"]}
            return {"done": sum(1 for f in fens if f in known), "total": len(fens), "depth": self.depth, "error": self.error}

    # -- worker -----------------------------------------------------------------------------
    def _next(self) -> tuple[Path, str] | None:
        with self.lock:
            for state_path, games in self.games.items():
                known = self.positions.get(state_path) or {}
                # Live games first (newest moves are what viewers look at), then the rest in order.
                for game in sorted(games.values(), key=lambda g: (not g.get("live"), g.get("order", 0))):
                    for fen in game["fens"]:
                        if fen not in known:
                            return state_path, fen
        return None

    def _flush(self, force: bool = False) -> None:
        for state_path, count in list(self.dirty.items()):
            if count and (force or count >= 20):
                self.save(state_path)

    def _loop(self) -> None:
        import chess
        import chess.engine

        try:
            if self.shared is not None:
                engine = self.shared
            else:
                engine = chess.engine.SimpleEngine.popen_uci(str(self.engine_path))
                engine.configure({"Threads": self.threads, "Hash": self.hash_mb})
            self.name = engine.id.get("name", "Stockfish")
        except Exception as exc:
            self.error = f"annotator engine failed: {exc}"
            print(self.error, flush=True)
            return
        while True:
            job = self._next()
            if job is None:
                self._flush(force=True)
                self.wake.wait(2.0)
                self.wake.clear()
                continue
            state_path, fen = job
            try:
                record = analyse_position(engine, chess.Board(fen), self.depth)
            except Exception as exc:  # engine crash: say so and stop marking moves
                self.error = f"annotator stopped: {exc}"
                print(self.error, flush=True)
                self._flush(force=True)
                return
            with self.lock:
                self.positions.setdefault(state_path, {})[fen] = record
                self.dirty[state_path] = self.dirty.get(state_path, 0) + 1
            self._flush()


def analyse_position(engine, board, depth: int = NAG_DEPTH) -> dict:
    """{"cp", "second", "best", "over"}: scores from the side to move's point of view."""
    import chess.engine

    if board.is_game_over(claim_draw=False):
        return {"cp": -MATE_CP if board.is_checkmate() else 0, "second": None, "best": None, "over": True}
    infos = engine.analyse(board, chess.engine.Limit(depth=depth), multipv=NAG_MULTIPV)
    if isinstance(infos, dict):
        infos = [infos]
    lines = []
    for info in infos:
        score = info.get("score")
        if score is None:
            continue
        rel = score.relative
        pv = info.get("pv") or []
        lines.append((score_cp(rel.score(), rel.mate()), pv[0].uci() if pv else None))
    if not lines:
        return {"cp": 0, "second": None, "best": None, "over": False}
    return {"cp": lines[0][0], "second": lines[1][0] if len(lines) > 1 else None, "best": lines[0][1], "over": False}


# ---- commentary (backend: tools/llm_commentary.py, written separately) -----------------------
AUDIO_TYPES = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".ogg": "audio/ogg"}


def start_commentator(state_path: Path | None, log=print, follow_dir: Path | None = None):
    """Commentator for the state file, or None when the module or the state is missing.

    follow_dir (the viewer runs without --state): the commentator follows the newest tournament file there,
    so a new tournament the runner starts gets its own commentary (memory reset and a fresh intro)."""
    if state_path is None:
        log("commentary off: no tournament state file to follow")
        return None
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    try:
        from llm_commentary import Commentator  # noqa: PLC0415 - optional, lazy
    except Exception as exc:
        log(f"commentary off: cannot import llm_commentary ({exc})")
        return None
    state_path = Path(state_path)
    try:
        commentator = Commentator(state_path=state_path, out_dir=state_path.parent / f"{state_slug(state_path)}-commentary",
                                  log=log, follow_dir=follow_dir)
        if commentator.start() is False:
            return None
    except Exception as exc:
        log(f"commentary off: Commentator failed to start ({exc})")
        return None
    log(f"commentary: on ({state_path.name})")
    return commentator


def safe_audio_name(name: str) -> bool:
    return bool(name) and "/" not in name and "\\" not in name and ".." not in name and ":" not in name and not name.startswith(".")


# ---- live thinking text (written by the runner next to the state file) ----------------------
THINK_CHUNK = 60_000
THINK_MAX_PLY = 1000
_SAFE_ID = re.compile(r"^[A-Za-z0-9-]{1,80}$")
_state_ids: dict[Path, str] = {}


def safe_id(text: str) -> bool:
    return bool(_SAFE_ID.match(text or ""))


def state_id(state_path: Path) -> str:
    """The state JSON's "id" (read once per file), falling back to its file name."""
    state_path = Path(state_path)
    if state_path not in _state_ids:
        try:
            sid = str(json.loads(state_path.read_bytes()).get("id") or "")
        except (OSError, ValueError):
            sid = ""
        if not safe_id(sid):
            return state_slug(state_path)   # unreadable mid-write: try again next time
        _state_ids[state_path] = sid
    return _state_ids[state_path]


def thinking_path(state_path: Path, game: str, ply: int) -> Path:
    return Path(state_path).parent / f"{state_id(state_path)}-{game}-ply{ply}.thinking.txt"


def read_thinking(path: Path, since: int = 0, limit: int = THINK_CHUNK) -> dict:
    """New text of a thinking file from byte offset `since`.

    Never more than `limit` bytes: the first read (since 0) and a reader that fell far
    behind get only the tail (truncated). "size" is the offset to pass as the next `since`;
    a multi-byte character cut by a live writer is left for the next read.
    """
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            start = max(0, min(since, size))
            if since > size:            # the file was replaced: start over
                start = 0
            truncated = size - start > limit
            if truncated:
                start = size - limit
            handle.seek(start)
            raw = handle.read(size - start)
    except FileNotFoundError:
        return {"exists": False, "size": 0, "text": "", "from": 0, "truncated": False}
    if truncated:                       # do not start inside a multi-byte character
        skip = 0
        while skip < min(3, len(raw)) and 0x80 <= raw[skip] <= 0xBF:
            skip += 1
        raw, start = raw[skip:], start + skip
    end = len(raw)
    for back in range(1, min(4, len(raw)) + 1):   # drop an unfinished trailing character
        byte = raw[-back]
        if byte < 0x80:
            break
        if byte >= 0xC0:
            need = 2 if byte < 0xE0 else 3 if byte < 0xF0 else 4
            if back < need:
                end = len(raw) - back
            break
    raw = raw[:end]
    return {"exists": True, "size": start + len(raw), "text": raw.decode("utf-8", errors="replace"), "from": start, "truncated": truncated}


def fen_after(game: dict, ply: int) -> str:
    import chess

    board = chess.Board()
    for move in (game.get("moves") or [])[:ply]:
        board.push_uci(move["uci"])
    return board.fen()


def newest_state(live_dir: Path) -> Path | None:
    files = sorted(live_dir.glob("*-tournament.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


PUBLIC_PAGE_URL = "https://marvijo.com/ai-chess"
PUBLISH_FIELDS = ("ok", "relay_up", "last_state_push_epoch_ms", "clips_pushed", "error")


def publish_status(live_dir: Path, state_path: Path, now: float | None = None) -> dict | None:
    """The laptop pusher's report (<slug>-publish-status.json) for the local page's "Published" chip.

    No file (nothing is being published) = None, so the page shows no chip. Only the known fields
    pass, plus push_age_s (seconds since the last state push) and the public page URL.
    """
    path = Path(live_dir) / f"{state_slug(state_path)}-publish-status.json"
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"ok": False, "relay_up": False, "error": "publish status file unreadable", "url": PUBLIC_PAGE_URL}
    if not isinstance(raw, dict):
        raw = {}
    out = {key: raw.get(key) for key in PUBLISH_FIELDS if key in raw}
    if out.get("error") is not None:
        out["error"] = str(out["error"])[:300]
    pushed = raw.get("last_state_push_epoch_ms")
    if isinstance(pushed, (int, float)) and pushed > 0:
        out["push_age_s"] = round((time.time() if now is None else now) - pushed / 1000, 1)
    out["url"] = PUBLIC_PAGE_URL
    return out


def pointer_state(pointer: Path, cache: dict | None = None) -> Path | None:
    """The state file a pointer JSON names (relative paths are relative to the pointer). Cached by mtime."""
    pointer = Path(pointer)
    try:
        mtime = pointer.stat().st_mtime_ns
    except OSError:
        return (cache or {}).get("path")
    if cache is not None and cache.get("mtime") == mtime:
        return cache.get("path")
    try:
        data = json.loads(pointer.read_text(encoding="utf-8"))
        path = Path(str(data["state_path"]))
    except (OSError, ValueError, KeyError, TypeError):
        return (cache or {}).get("path")   # mid-write: keep the last good answer
    if not path.is_absolute():
        path = pointer.parent / path
    if cache is not None:
        cache.update(mtime=mtime, path=path)
    return path


# ---- earlier tournaments (every <id>-tournament.json in the live dir) and what each AI has learnt ----
TOURNAMENT_LIST_TTL_S = 20
ARCHIVE_STALE_S = 600           # an ?id= state that is finished, or this old, is served as an archive (no engine work)
_summary_cache: dict[Path, tuple[int, dict]] = {}
_list_cache: dict = {"at": 0.0, "dir": None, "rows": []}
_archive_marks: dict = {}       # one entry: {"key": (state path, mtimes), "marks": {...}}
_memory_cache: dict = {"at": 0.0, "key": None, "payload": None}


def tournament_summary(state: dict) -> dict:
    """The small public row for the "Earlier tournaments" list."""
    ko = state.get("knockout") if isinstance(state.get("knockout"), dict) else {}
    champion = ko.get("champion") or state.get("champion") or state.get("winner") or ""
    champion_str = champion if isinstance(champion, str) else ""
    runner_up = ko.get("runner_up") if isinstance(ko.get("runner_up"), str) and ko.get("runner_up") else ""
    if not runner_up and isinstance(state.get("runner_up"), str) and state.get("runner_up"):
        runner_up = state.get("runner_up")
    if not runner_up and bool(state.get("finished")) and not bool(state.get("abandoned")):
        standings = state.get("standings")
        if isinstance(standings, list) and len(standings) >= 2 and isinstance(standings[1], dict):
            cand = standings[1].get("name")
            if isinstance(cand, str) and cand and cand != champion_str:
                runner_up = cand
    games = state.get("games") if isinstance(state.get("games"), dict) else {}
    return {
        "id": state.get("id"),
        "number": state.get("number"),
        "title": str(state.get("title") or ""),
        "finished": bool(state.get("finished")),
        "champion": champion_str,
        "runner_up": runner_up,
        "players": [p["name"] for p in state.get("players") or [] if isinstance(p, dict) and p.get("name")],
        "games": sum(1 for g in games.values() if isinstance(g, dict) and g.get("status") != "live" and g.get("moves")),
        "rounds": len(state.get("rounds") or []),
        "created_at": str(state.get("created_at") or ""),
        "updated_at": str(state.get("updated_at") or ""),
        "updated_epoch_ms": state.get("updated_epoch_ms"),
    }


def tournament_wins(rows: list[dict], players: list[dict]) -> dict:
    """Count recorded titles and runner-up finishes once per completed id."""
    counts = {p["name"]: 0 for p in players if isinstance(p, dict) and p.get("name")}
    runners = {}
    seen = set()
    for row in rows:
        tid, champion = row.get("id"), row.get("champion")
        for name in row.get("players") or []:
            counts.setdefault(name, 0)
        if not tid or tid in seen or not row.get("finished") or not champion:
            continue
        seen.add(tid)
        counts[champion] = counts.get(champion, 0) + 1
        runner = row.get("runner_up")
        if runner and runner != champion:
            counts.setdefault(runner, 0)
            runners[runner] = runners.get(runner, 0) + 1
    return {"completed": len(seen), "players": [{"name": name, "wins": wins, "runners_up": runners.get(name, 0)}
            for name, wins in sorted(counts.items(), key=lambda item: (-item[1], -runners.get(item[0], 0), item[0].casefold()))]}


def list_tournaments(live_dir: Path, now: float | None = None) -> list[dict]:
    """A summary of every tournament state file, newest first. Each file is parsed again only when it changed."""
    now = time.time() if now is None else now
    live_dir = Path(live_dir)
    if _list_cache["dir"] == live_dir and now - _list_cache["at"] < TOURNAMENT_LIST_TTL_S:
        return _list_cache["rows"]
    rows = []
    for path in live_dir.glob("*-tournament.json"):
        try:
            mtime = path.stat().st_mtime_ns
            hit = _summary_cache.get(path)
            if hit is None or hit[0] != mtime:
                state = json.loads(path.read_bytes())
                if not isinstance(state, dict) or not safe_id(str(state.get("id") or "")):
                    continue
                hit = (mtime, tournament_summary(state))
                _summary_cache[path] = hit
        except (OSError, ValueError):
            continue        # mid-write or unreadable: it is back on the next pass
        rows.append(hit[1])
    rows.sort(key=lambda r: (r["number"] if isinstance(r.get("number"), (int, float)) else -1, r.get("updated_epoch_ms") or 0),
              reverse=True)
    _list_cache.update(at=now, dir=live_dir, rows=rows)
    return rows


# ---- how long the page waits with no live game (the page's "up next" countdown) ----
# The next game starts when the AIs have written their notes on the last one, so the runner has no start
# time to publish. The page counts down the usual length of such a wait instead: the median over the
# newest tournaments in the live dir, measured from the saved start and end of every game.
WAIT_STATS_TTL_S = 60
WAIT_STATS_FILES = 12           # the newest tournaments only: the pace changes with the roster
WAIT_GAP_MAX_S = 3600           # a longer gap was an outage (provider down, restart), not a wait
_timing_cache: dict[Path, tuple[int, dict]] = {}
_wait_cache: dict = {"at": 0.0, "dir": None, "stats": {}}


def iso_epoch(text) -> float | None:
    try:
        return datetime.fromisoformat(str(text)).timestamp()
    except ValueError:
        return None


def tournament_timing(state: dict) -> dict:
    """The gaps with no live game inside one tournament, its first game start and (finished) its last save."""
    spans = []
    for game in (state.get("games") or {}).values():
        if not isinstance(game, dict):
            continue
        start = iso_epoch(game.get("start"))
        end = iso_epoch(game.get("end")) if game.get("status") == "finished" else math.inf
        if start is not None and end is not None and end >= start:
            spans.append((start, end))
    spans.sort()
    gaps, busy_until = [], None
    for start, end in spans:
        if busy_until is not None and busy_until < start:
            gaps.append(start - busy_until)
        busy_until = end if busy_until is None else max(busy_until, end)
    saved = state.get("updated_epoch_ms")
    return {"number": state.get("number") if isinstance(state.get("number"), int) else None,
            "gaps": [g for g in gaps if 0 < g <= WAIT_GAP_MAX_S],
            "first_start": spans[0][0] if spans else None,
            "finished_at": saved / 1000 if state.get("finished") and isinstance(saved, (int, float)) else None}


def wait_stats(live_dir: Path, now: float | None = None) -> dict:
    """{"game_typical_s", "game_samples", "tournament_typical_s", "tournament_samples"}; a key is absent with no sample."""
    now = time.time() if now is None else now
    live_dir = Path(live_dir)
    if _wait_cache["dir"] == live_dir and now - _wait_cache["at"] < WAIT_STATS_TTL_S:
        return _wait_cache["stats"]
    timings = []
    for path in sorted(live_dir.glob("*-tournament.json"), key=lambda p: p.name)[-WAIT_STATS_FILES:]:
        try:
            mtime = path.stat().st_mtime_ns
            hit = _timing_cache.get(path)
            if hit is None or hit[0] != mtime:
                state = json.loads(path.read_bytes())
                if not isinstance(state, dict):
                    continue
                hit = (mtime, tournament_timing(state))
                _timing_cache[path] = hit
        except (OSError, ValueError):
            continue        # mid-write or unreadable: it is back on the next pass
        timings.append(hit[1])
    for path in [p for p in _timing_cache if p.parent == live_dir and not p.exists()]:
        del _timing_cache[path]
    game_gaps = [gap for t in timings for gap in t["gaps"]]
    timings = sorted((t for t in timings if t["first_start"] is not None), key=lambda t: t["first_start"])
    between = []
    for before, after in zip(timings, timings[1:]):
        if before["finished_at"] is None:
            continue
        if before["number"] is not None and after["number"] is not None and after["number"] != before["number"] + 1:
            continue
        gap = after["first_start"] - before["finished_at"]
        if 0 < gap <= WAIT_GAP_MAX_S:
            between.append(gap)
    stats: dict = {}
    if game_gaps:
        stats.update(game_typical_s=round(statistics.median(game_gaps)), game_samples=len(game_gaps))
    if between:
        stats.update(tournament_typical_s=round(statistics.median(between)), tournament_samples=len(between))
    _wait_cache.update(at=now, dir=live_dir, stats=stats)
    return stats


def live_disk(state_path: Path, state: dict) -> dict:
    """Free space on the disk of the live folder, measured now, for the "disk low" chip of the notes card.
    The limits are the tournament's own (config diskWarnMb, diskRefuseMb). Measured here and not read from
    the state file: on a full disk the runner cannot write that file."""
    cfg = state.get("config") or {}
    return disk_guard.public_status(disk_guard.disk_status(Path(state_path).parent, cfg.get("diskWarnMb"), cfg.get("diskRefuseMb")))


def archived_annotations(state_path: Path, state: dict) -> dict[str, dict[str, str]]:
    """Move marks of an earlier tournament from its saved sidecar: no engine, nothing queued."""
    state_path = Path(state_path)
    side = annotations_path(state_path)
    try:
        key = (state_path, state_path.stat().st_mtime_ns, side.stat().st_mtime_ns)
        if _archive_marks.get("key") == key:
            return _archive_marks["marks"]
        known = json.loads(side.read_text(encoding="utf-8")).get("positions") or {}
        import chess
    except (OSError, ValueError, AttributeError, ImportError):
        return {}
    marks: dict[str, dict[str, str]] = {}
    for gid, game in (state.get("games") or {}).items():
        board = chess.Board()
        ucis, fens = [], [board.fen()]
        for move in game.get("moves") or []:
            uci = move.get("uci") if isinstance(move, dict) else None
            if not uci:
                continue
            try:
                board.push_uci(uci)
            except ValueError:
                break
            ucis.append(uci)
            fens.append(board.fen())
        marks[gid] = annotate_plies(ucis, [known.get(f) for f in fens])
    _archive_marks.clear()
    _archive_marks.update(key=key, marks=marks)
    return marks


def memory_repo_url(remote: str | None) -> str:
    """https://github.com/<owner>/<repo> from a GitHub remote (also an ssh alias like git@github-x:owner/repo.git)."""
    m = re.search(r"github[^:/]*[:/]+([\w.-]+/[\w.-]+?)(?:\.git)?/?$", remote or "")
    return f"https://github.com/{m.group(1)}" if m else ""


def memory_payload(repo: Path | None, state: dict | None, url: str = "", now: float | None = None) -> dict:
    """What each AI has learnt: its MEMORY.md from the agent memory repository (read only).

    {"repo_url", "players": [{"name", "folder", "text", "bytes", "updated_epoch_ms", "notes", "games", "url"}]}.
    The folder is the model family (player config memoryFolder, else the name slug); a folder with no player in
    this tournament is listed under its folder name. No repository = an empty list.
    """
    now = time.time() if now is None else now
    state = state if isinstance(state, dict) else {}
    forever = (state.get("config") or {}).get("forever") or {}
    repo = Path(repo) if repo else (Path(forever["memoryRepo"]) if forever.get("memoryRepo") else None)
    url = url or memory_repo_url(forever.get("memoryRemote"))
    agents = repo / "agents" if repo else None
    if agents is None or not agents.is_dir():
        return {"repo_url": url, "players": []}
    names: dict[str, list[str]] = {}
    for player in state.get("players") or []:
        if isinstance(player, dict) and player.get("name") and player.get("provider") != "uci":
            folder = re.sub(r"[^a-z0-9]+", "-", str(player.get("memoryFolder") or player["name"]).lower()).strip("-") or "player"
            names.setdefault(folder, []).append(player["name"])
    key = (str(agents), tuple(sorted((f, tuple(n)) for f, n in names.items())), url)
    if _memory_cache["key"] == key and now - _memory_cache["at"] < 15:
        return _memory_cache["payload"]
    players = []
    for folder in sorted(agents.iterdir(), key=lambda d: d.name):
        memory = folder / "MEMORY.md"
        if not folder.is_dir() or not safe_id(folder.name) or not memory.is_file():
            continue
        try:
            text = memory.read_text(encoding="utf-8", errors="replace")
            mtime = memory.stat().st_mtime
        except OSError:
            continue
        count = lambda sub: sum(1 for f in (folder / sub).glob("*.md")) if (folder / sub).is_dir() else 0   # noqa: E731
        players.append({
            "name": " / ".join(names.get(folder.name) or [folder.name]),
            "playing": folder.name in names,
            "folder": folder.name,
            "text": text[:20000],
            "bytes": len(text.encode("utf-8")),
            "updated_epoch_ms": int(mtime * 1000),
            "notes": count("notes"),
            "games": count("games"),
            "url": f"{url}/tree/main/agents/{folder.name}" if url else "",
        })
    players.sort(key=lambda row: (not row["playing"], row["name"].lower()))
    payload = {"repo_url": url, "players": players}
    _memory_cache.update(at=now, key=key, payload=payload)
    return payload


DEFAULT_LIVE_URL = "https://www.youtube.com/@EtymologyExplanations/live"   # the channel's always-current stream link
DEFAULT_BYLINE = "By Marvijo"   # owner 2026-10-08: write "- By Marvijo" after "Chess Tournament but with ..."


def with_byline(title: str, byline: str) -> str:
    """The tournament title with the byline after it, once (the state file itself is not changed)."""
    if not byline or not title or title.endswith(f" - {byline}"):
        return title
    return f"{title} - {byline}"


class Handler(BaseHTTPRequestHandler):
    state_path: Path | None = None
    follow: Path | None = None
    memory_repo: Path | None = None
    memory_url = ""
    live_url = DEFAULT_LIVE_URL
    stream_layout = False
    byline = DEFAULT_BYLINE
    _follow_cache: dict = {}
    live_dir: Path = LIVE_DIR
    analyzer: Analyzer | None = None
    annotator: Annotator | None = None
    commentator = None
    human_move_handler = None
    human_lock = threading.Lock()
    human_seats: dict = {}
    human_moves: dict = {}
    claimed_tokens: dict = {}
    human_controls: dict = {}
    human_control_seq: int = 0

    @classmethod
    def current_state(cls) -> Path | None:
        """The state to serve: the --follow pointer's target, else --state, else the newest state file."""
        if cls.follow is not None:
            return pointer_state(cls.follow, cls._follow_cache)
        return cls.state_path or newest_state(cls.live_dir)

    def log_message(self, fmt: str, *args) -> None:  # keep the console quiet
        pass

    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload, code: int = 200) -> None:
        self._send(code, json.dumps(payload).encode("utf-8"), "application/json")

    def do_POST(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if url.path == "/api/human-move":
            if length < 0:
                self._json({"error": "Content-Length required"}, 411)
                return
            if length > 4096:
                self._json({"error": "body too large"}, 413)
                return
            raw = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._json({"error": "invalid_json"}, 400)
                return
            if not isinstance(payload, dict):
                self._json({"error": "invalid_json"}, 400)
                return
            if self.human_move_handler is not None:
                code, resp = self.human_move_handler(payload)
                self._json(resp, code)
                return
            self._handle_local_human_move(payload)
            return
        if length > 0:
            self.rfile.read(min(length, 65536))
        if url.path == "/api/commentary/focus":
            self._commentary_focus(url)
        elif url.path == "/api/commentary/tour":
            on = (parse_qs(url.query).get("on") or ["0"])[0] in {"1", "true", "yes"}
            tour = getattr(self.commentator, "tour", None) if self.commentator is not None else None
            if tour is None:
                self._json({"enabled": False})
                return
            try:
                tour(on)
            except Exception as exc:
                self._json({"enabled": True, "error": str(exc)})
                return
            self._json({"enabled": True, "tour": on})
        else:
            self._send(404, b"not found", "text/plain")

    def _handle_local_human_move(self, rec: dict) -> None:
        import hmac as _hmac
        game_id = rec.get("game_id")
        token = rec.get("token")
        action = "move" if rec.get("action") is None else rec.get("action")
        uci = rec.get("uci")
        ply = rec.get("ply")
        with self.human_lock:
            seat = self.human_seats.get(game_id) if isinstance(game_id, str) else None
            if action == "new_game":
                tournament_id = str(rec.get("tournament_id") or "").strip()
                if not tournament_id and seat is not None:
                    tournament_id = str(seat.get("tournament_id") or "").strip()
                if not tournament_id:
                    st_path = self.current_state()
                    if st_path is not None:
                        try:
                            tournament_id = str(json.loads(st_path.read_text("utf-8")).get("id") or "").strip()
                        except (OSError, ValueError):
                            tournament_id = ""
                if not tournament_id or not safe_id(tournament_id):
                    self._json({"error": "invalid_tournament_id"}, 400)
                    return
                expected_tok = ""
                claim_mode = "auto"
                if seat is not None:
                    claim_mode = seat.get("claim_mode", "fixed")
                    expected_tok = seat.get("token", "") or ""
                if not expected_tok and tournament_id in self.claimed_tokens:
                    expected_tok = self.claimed_tokens[tournament_id]
                    if seat is None:
                        claim_mode = "auto"
                if expected_tok:
                    tok_ok = isinstance(token, str) and len(token) > 0 and _hmac.compare_digest(token, expected_tok)
                    if not tok_ok:
                        self._json({"error": "seat_claimed" if claim_mode == "auto" else "invalid_seat_token"}, 403)
                        return
                else:
                    if not isinstance(token, str) or not (8 <= len(token) <= 256):
                        self._json({"error": "invalid_seat_token"}, 403)
                        return
                    self.claimed_tokens[tournament_id] = token
                    while len(self.claimed_tokens) > 20:
                        self.claimed_tokens.pop(next(iter(self.claimed_tokens)))
                type(self).human_control_seq += 1
                seq = type(self).human_control_seq
                self.human_controls.pop(tournament_id, None)
                self.human_controls[tournament_id] = {
                    "seq": seq,
                    "action": "new_game",
                    "from_game_id": str(game_id or ""),
                    "received_ms": int(time.time() * 1000),
                }
                while len(self.human_controls) > 20:
                    self.human_controls.pop(next(iter(self.human_controls)))
                if isinstance(game_id, str) and game_id in self.human_seats:
                    self.human_seats.pop(game_id, None)
                    for key in [k for k in self.human_moves if k[0] == game_id]:
                        del self.human_moves[key]
                self._json({"ok": True, "action": "new_game", "seq": seq, "tournament_id": tournament_id}, 200)
                return
            if seat is None:
                self._json({"error": "invalid_seat_token"}, 403)
                return
            claim_mode = seat.get("claim_mode", "fixed")
            expected_tok = seat.get("token", "")
            is_claiming = claim_mode == "auto" and not expected_tok
            if is_claiming:
                if not isinstance(token, str) or not (8 <= len(token) <= 256):
                    self._json({"error": "invalid_seat_token"}, 403)
                    return
            else:
                tok_ok = isinstance(token, str) and len(token) > 0 and _hmac.compare_digest(token, expected_tok)
                if not tok_ok:
                    self._json({"error": "seat_claimed" if claim_mode == "auto" else "invalid_seat_token"}, 403)
                    return
            if action not in ("move", "resign"):
                self._json({"error": "invalid_action"}, 400)
                return
            if isinstance(ply, bool) or ply is None:
                self._json({"error": "invalid_ply"}, 400)
                return
            try:
                ply_int = int(ply)
            except (TypeError, ValueError):
                self._json({"error": "invalid_ply"}, 400)
                return
            if ply_int != int(seat["ply"]):
                self._json({"error": "stale_ply", "expected_ply": seat["ply"]}, 409)
                return
            if action == "move":
                if not isinstance(uci, str) or uci not in seat["legal_moves"]:
                    self._json({"error": "illegal_move"}, 400)
                    return
            else:
                uci = str(uci or "")
            existing = self.human_moves.get((game_id, ply_int))
            if existing is not None:
                if existing["action"] == action and (action == "resign" or existing["uci"] == uci):
                    self._json({"ok": True, "game_id": game_id, "ply": ply_int, "uci": uci, "action": action}, 200)
                    return
                self._json({"error": "already_moved"}, 409)
                return
            if is_claiming:
                seat["token"] = token
                tid = seat.get("tournament_id")
                if tid:
                    self.claimed_tokens[tid] = token
                    while len(self.claimed_tokens) > 20:
                        self.claimed_tokens.pop(next(iter(self.claimed_tokens)))
            self.human_moves[(game_id, ply_int)] = {"uci": uci, "action": action}
            resp = {"ok": True, "game_id": game_id, "ply": ply_int, "uci": uci, "action": action}
            if is_claiming:
                resp["claimed"] = True
            self._json(resp, 200)

    def _commentary_focus(self, url) -> None:
        game = (parse_qs(url.query).get("game") or [""])[0]
        if self.commentator is None:
            self._json({"enabled": False})
            return
        if game and not safe_id(game):
            self._json({"enabled": True, "error": "bad game id"}, 400)
            return
        try:
            # A game pins the commentary to that board; no game hands the choice back (auto).
            if game:
                self.commentator.focus(game, pinned=True)
            else:
                self.commentator.focus(None)
        except Exception as exc:
            self._json({"enabled": True, "game": game, "error": str(exc)})
            return
        self._json({"enabled": True, "game": game})

    def _thinking(self, query: dict) -> None:
        """?game=<id>&ply=<n>&since=<bytes>[&id=<tournament>]: the thinking text for one move."""
        game = (query.get("game") or [""])[0]
        wanted = (query.get("id") or [""])[0]
        try:
            ply = int((query.get("ply") or [""])[0])
            since = int((query.get("since") or ["0"])[0] or 0)
        except ValueError:
            self._json({"error": "ply and since must be whole numbers"}, 400)
            return
        if not safe_id(game) or (wanted and not safe_id(wanted)) or not 1 <= ply <= THINK_MAX_PLY or since < 0:
            self._json({"error": "bad game, id, ply or since"}, 400)
            return
        path = self.live_dir / f"{wanted}-tournament.json" if wanted else self.current_state()
        if not path or not path.exists():
            self._json({"error": "no tournament state yet"}, 404)
            return
        self._json(read_thinking(thinking_path(path, game, ply), since))

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        if url.path in {"/", "/index.html"}:
            page = PAGE.replace("<script>", "<script>window.AICHESS_STREAM = true;</script>\n<script>", 1) if self.stream_layout else PAGE
            self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
        elif url.path in {"/learning", "/learning/"}:
            import lichess_learning_export  # noqa: E402
            page = lichess_learning_export.build_page(tourney_href="/", data_base="/learning/data")
            self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
        elif url.path.startswith("/learning/data/"):
            name = unquote(url.path[len("/learning/data/"):])
            if not SAFE_LEARNING_FILE.match(name) or ".." in name or not name.lower().endswith(".json"):
                self._send(404, b"not found", "text/plain")
                return
            learning_root = LEARNING_DIR.resolve()
            target = (learning_root / name).resolve()
            if target.parent != learning_root or not target.is_file():
                self._send(404, b"not found", "text/plain")
                return
            self._send(200, target.read_bytes(), "application/json; charset=utf-8")
        elif url.path == "/api/tournament":
            wanted = (parse_qs(url.query).get("id") or [""])[0]
            if wanted and not safe_id(wanted):
                self._send(400, b'{"error":"bad tournament id"}', "application/json")
                return
            current = self.current_state()
            path = self.live_dir / f"{wanted}-tournament.json" if wanted else current
            if not path or not path.exists():
                self._send(404, b'{"error":"no tournament state yet"}', "application/json")
                return
            for _ in range(5):
                try:
                    body = path.read_bytes()
                    json.loads(body)
                    break
                except (OSError, ValueError):
                    time.sleep(0.05)
            else:
                self._send(503, b'{"error":"state file busy"}', "application/json")
                return
            state = json.loads(body)
            state["title"] = with_byline(state.get("title") or "", self.byline)
            now = time.time()
            state["state_age_s"] = round(now - (state.get("updated_epoch_ms") or 0) / 1000, 1)   # paused = old
            state["server_now_ms"] = int(now * 1000)
            if self.live_url:
                state["live_url"] = self.live_url
            # An earlier tournament picked by ?id=: served as it ended, with its saved move marks. No engine
            # work, no commentary and no publish chip, so watching history never slows the live games down.
            other = bool(wanted) and (current is None or Path(current).resolve() != path.resolve())
            if other and (state.get("finished") or state["state_age_s"] > ARCHIVE_STALE_S):
                state["archived"] = True
                state.pop("disk", None)   # the free space of back then says nothing now
                state["annotations"] = archived_annotations(path, state)
                if state["annotations"] and self.annotator is not None:
                    state["annotation_engine"] = self.annotator.name
                state["commentary"] = False
                self._json(state)
                return
            if self.analyzer is not None:
                live = {gid: g.get("fen") for gid, g in (state.get("games") or {}).items()
                        if g.get("status") == "live" and g.get("fen")}
                self.analyzer.want(live=list(live.values()))
                state["analysis_engine"] = self.analyzer.name
                state["analysis"] = {gid: self.analyzer.get(fen) for gid, fen in live.items()}
            if self.annotator is not None:
                self.annotator.watch(path, state)
                state["annotation_engine"] = self.annotator.name
                state["annotations"] = self.annotator.annotations(path)
                state["annotation_progress"] = self.annotator.progress(path)
            else:
                state["annotations"] = {}
            state["commentary"] = self.commentator is not None
            state["wait_stats"] = wait_stats(self.live_dir, now)
            state["tournament_wins"] = tournament_wins(list_tournaments(self.live_dir, now), state.get("players") or [])
            state["disk"] = live_disk(path, state)
            if self.follow is not None:
                state["viewer_follow"] = True
            publish = publish_status(self.live_dir, path, now)
            if publish is not None:
                state["publish"] = publish
            self._json(state)
        elif url.path == "/api/tournaments":
            current = self.current_state()
            self._json({"current": state_id(current) if current and Path(current).exists() else None,
                        "tournaments": list_tournaments(self.live_dir)})
        elif url.path == "/api/memory":
            current = self.current_state()
            try:
                state = json.loads(Path(current).read_bytes()) if current else {}
            except (OSError, ValueError):
                state = {}
            self._json(memory_payload(self.memory_repo, state, self.memory_url))
        elif url.path == "/api/analyze":
            # Replay position: ?game=<id>&ply=<n>. Answers from cache and queues deeper work.
            query = parse_qs(url.query)
            if self.analyzer is None:
                self._send(200, b'{"enabled":false}', "application/json")
                return
            wanted = (query.get("id") or [""])[0]   # a replay position of an earlier tournament
            path = self.live_dir / f"{wanted}-tournament.json" if safe_id(wanted) else self.current_state()
            try:
                state = json.loads(path.read_bytes()) if path else {}
                game = state["games"][query["game"][0]]
                fen = fen_after(game, int(query["ply"][0]))
            except Exception as exc:
                self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
                return
            self.analyzer.want(extra=fen)
            payload = self.analyzer.get(fen) or {"fen": fen, "pending": True, "engine": self.analyzer.name}
            self._send(200, json.dumps(payload).encode("utf-8"), "application/json")
        elif url.path == "/api/commentary":
            query = parse_qs(url.query)
            if self.commentator is None:
                self._json({"enabled": False, "clips": []})
                return
            game = (query.get("game") or [""])[0]
            try:
                after = int((query.get("after") or ["0"])[0])
            except ValueError:
                after = 0
            try:
                # No game: clips from every board in seq order (the commentator picks the board).
                clips = list((self.commentator.clips(game, after) if game else self.commentator.clips_all(after)) or [])
            except Exception as exc:
                self._json({"enabled": True, "clips": [], "error": str(exc)})
                return
            quiet = getattr(self.commentator, "quiet_s", None)
            held = getattr(self.commentator, "held", None)
            self._json({"enabled": True, "clips": clips, "quiet_s": quiet() if quiet else 0, "held": bool(held()) if held else False})
        elif url.path.startswith("/api/commentary/audio/"):
            name = unquote(url.path[len("/api/commentary/audio/"):])
            if self.commentator is None or not safe_audio_name(name):
                self._send(404, b"not found", "text/plain")
                return
            try:
                audio = self.commentator.audio_path(name)
            except Exception:
                audio = None
            audio = Path(audio) if audio else None
            kind = AUDIO_TYPES.get(audio.suffix.lower()) if audio else None
            if audio is None or kind is None or not audio.is_file():
                self._send(404, b"not found", "text/plain")
                return
            self._send(200, audio.read_bytes(), kind)
        elif url.path == "/api/commentary/focus":
            self._commentary_focus(url)
        elif url.path == "/api/thinking":
            self._thinking(parse_qs(url.query))
        elif url.path == "/api/viewer-version":
            self._send(200, json.dumps({"version": VIEWER_VERSION}).encode(), "application/json")
        else:
            self._send(404, b"not found", "text/plain")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--state", type=Path)
    parser.add_argument("--live-dir", type=Path, default=LIVE_DIR)
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE, help="UCI engine for viewer-only analysis")
    parser.add_argument("--no-analysis", action="store_true", help="no Stockfish eval bar and no move marks")
    parser.add_argument("--no-annotations", action="store_true", help="no ?? ? ?! ! move marks")
    parser.add_argument("--annotation-depth", type=int, default=NAG_DEPTH)
    # RAM on a small server (env defaults so a service file can set them): one shared Stockfish, small hash.
    parser.add_argument("--one-engine", action="store_true", default=os.environ.get("AICHESS_ONE_ENGINE", "") == "1",
                        help="one Stockfish process for the eval bar and the move marks (env AICHESS_ONE_ENGINE=1)")
    parser.add_argument("--engine-hash", type=int, default=int(os.environ.get("AICHESS_ENGINE_HASH_MB") or 0) or None,
                        help="Stockfish hash in MB for the viewer's analysis (env AICHESS_ENGINE_HASH_MB; default 512 eval + 128 marks)")
    parser.add_argument("--engine-threads", type=int, default=int(os.environ.get("AICHESS_ENGINE_THREADS") or 0) or None,
                        help="Stockfish threads for the viewer's analysis (env AICHESS_ENGINE_THREADS; default 4 eval + 2 marks)")
    parser.add_argument("--commentary", action="store_true", help="serve tools/llm_commentary.py clips")
    parser.add_argument("--follow", type=Path, help="pointer JSON {state_path, id, number}: always serve the tournament it names")
    parser.add_argument("--stream-layout", action="store_true", help="serve the 1920x1080 stream layout at / (same as ?stream=1)")
    parser.add_argument("--byline", default=os.environ.get("AICHESS_BYLINE", DEFAULT_BYLINE),
                        help=f'shown after the tournament title, e.g. "... #1 - {DEFAULT_BYLINE}" ("" = none; env AICHESS_BYLINE)')
    parser.add_argument("--live-url", default=os.environ.get("AICHESS_LIVE_URL", DEFAULT_LIVE_URL),
                        help='the "Watch the livestream" link on the page ("" = no link; env AICHESS_LIVE_URL)')
    parser.add_argument("--memory-repo", type=Path, default=os.environ.get("AICHESS_MEMORY_REPO") or None,
                        help="agent memory repository for the \"What each AI has learnt\" panel "
                             "(default: forever.memoryRepo in the tournament state; env AICHESS_MEMORY_REPO)")
    parser.add_argument("--memory-url", default=os.environ.get("AICHESS_MEMORY_URL", ""),
                        help="public web address of that repository (default: from forever.memoryRemote; env AICHESS_MEMORY_URL)")
    args = parser.parse_args(argv)
    Handler.byline = args.byline.strip()
    Handler.memory_repo = Path(args.memory_repo).resolve() if args.memory_repo else None
    Handler.memory_url = args.memory_url.strip().rstrip("/")
    Handler.live_url = args.live_url.strip()
    Handler.state_path = args.state.resolve() if args.state else None
    Handler.follow = args.follow.resolve() if args.follow else None
    Handler.stream_layout = bool(args.stream_layout)
    Handler.live_dir = args.live_dir.resolve()
    if Handler.follow is not None and "--live-dir" not in (argv if argv is not None else sys.argv[1:]):
        Handler.live_dir = Handler.follow.parent   # the pointer sits in the live dir next to the state files
    if not args.no_analysis:
        if args.engine.exists():
            shared = None
            if args.one_engine:
                shared = SharedEngine(args.engine, threads=args.engine_threads or 1, hash_mb=args.engine_hash or 64)
                print(f"analysis: one shared engine, Threads {args.engine_threads or 1}, Hash {args.engine_hash or 64} MB", flush=True)
            Handler.analyzer = Analyzer(args.engine, threads=args.engine_threads or 4, hash_mb=args.engine_hash or 512, shared=shared)
            print(f"analysis: {Handler.analyzer.name} ({args.engine})", flush=True)
            if not args.no_annotations:
                Handler.annotator = Annotator(args.engine, depth=args.annotation_depth, threads=args.engine_threads or 2,
                                              hash_mb=args.engine_hash or 128, shared=shared).start()
                print(f"move marks: depth {args.annotation_depth}, MultiPV {NAG_MULTIPV}", flush=True)
        else:
            print(f"analysis off: engine not found at {args.engine}", flush=True)
    if args.commentary:
        # One commentator for the life of the viewer. Without --state (and with --follow) it follows the newest
        # tournament file in the live dir: the runner writes the pointer's state every few seconds, so that is
        # the tournament the pointer names. It switches itself (memory reset, fresh intro) and keeps counting
        # clip numbers across tournaments, so the relay never sees a clip number twice.
        def attach_commentary() -> None:
            # The viewer can start before the runner wrote its first state (services start in any order):
            # wait for it instead of leaving the commentary off for good.
            start_path = Handler.current_state()
            while start_path is None or not Path(start_path).exists():
                time.sleep(5)
                start_path = Handler.current_state()
            Handler.commentator = start_commentator(start_path,
                                                    follow_dir=None if Handler.state_path else Handler.live_dir)
            if Handler.commentator is not None and Handler.annotator is not None:
                # The commentator's own state_path: it moves to the next tournament file when the runner starts one.
                Handler.commentator.marks_provider = lambda: Handler.annotator.annotations(Handler.commentator.state_path)
                Handler.commentator.positions_provider = lambda: Handler.annotator.known(Handler.commentator.state_path)

        first = Handler.current_state()
        if first is not None and Path(first).exists():
            attach_commentary()
        else:
            print("commentary: waiting for the first tournament state", flush=True)
            threading.Thread(target=attach_commentary, daemon=True).start()
    if Handler.follow is not None:
        print(f"follow: {Handler.follow} -> {Handler.current_state()}", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"tournament viewer on http://{args.host}:{args.port}/", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
