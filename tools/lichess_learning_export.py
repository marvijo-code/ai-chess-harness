"""Export the self-contained Lichess Learning interactive web application.

    python tools/lichess_learning_export.py --out out/lichess-learning/index.html \\
        [--default-user marvijochess] [--data-base .] [--tourney-href /ai-chess/] \\
        [--api-base ""]

Generates a single zero-CDN, zero-external-dependency HTML file that loads
<data-base>/<user>-analysis.json and <data-base>/<user>-games.json by default,
and also supports live in-browser fetching for any Lichess username.
The output is deterministic: identical inputs always produce identical bytes.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

DEFAULT_USER = "marvijochess"
DEFAULT_DATA_BASE = "."
DEFAULT_TOURNEY_HREF = "/ai-chess/"
DEFAULT_API_BASE = ""

CSS = r"""
:root, html[data-theme="salon"] {
  color-scheme: dark;
  --bg: #151210;
  --panel: #1a1613;
  --panel-2: #241f1a;
  --line: #2f2923;
  --line-strong: #52473c;
  --text: #f2eadf;
  --muted: #a89c8c;
  --accent: #c68b59;
  --on-accent: #1b1209;
  --ok: #83c38e;
  --warn: #e2b35c;
  --bad: #e5735f;
  --neutral: #7d7063;
  --sq-light: #e4cda3;
  --sq-dark: #91643a;
  --sq-hl: rgba(214, 133, 45, 0.48);
  --sq-sel: rgba(255, 224, 146, 0.58);
  --coord-on-dark: #ead7b4;
  --coord-on-light: #7a5130;
  --eval-bg: #2b241e;
  --eval-fill: #f3ebdf;
  --series-blue: #85abd9;
}
html[data-theme="ivory"] {
  color-scheme: light;
  --bg: #faf8f4;
  --panel: #f3f0e9;
  --panel-2: #e9e4da;
  --line: #e2dccf;
  --line-strong: #c3b9a6;
  --text: #1e1b17;
  --muted: #6d665a;
  --accent: #1f5e43;
  --on-accent: #ffffff;
  --ok: #1d7348;
  --warn: #8f5c06;
  --bad: #ae3527;
  --neutral: #a59c8c;
  --sq-light: #efe3ce;
  --sq-dark: #b18459;
  --sq-hl: rgba(226, 170, 40, 0.46);
  --sq-sel: rgba(31, 94, 67, 0.42);
  --coord-on-dark: #f6ecda;
  --coord-on-light: #8a6038;
  --eval-bg: #332e28;
  --eval-fill: #fffdf9;
  --series-blue: #2d5f9e;
}
:root {
  --mono: ui-monospace, "Cascadia Mono", SFMono-Regular, Menlo, Consolas, monospace;
  --serif: "Iowan Old Style", "Palatino Linotype", Palatino, "Book Antiqua", Georgia, serif;
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
html, body {
  margin: 0;
  padding: 0;
  background: var(--bg);
  color: var(--text);
  font: 14px/1.5 "Segoe UI Variable Text", system-ui, -apple-system, BlinkMacSystemFont, "Helvetica Neue", sans-serif;
  -webkit-font-smoothing: antialiased;
}
body { min-height: 100vh; overflow-x: hidden; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
button, input, select { font: inherit; color: inherit; }
button { cursor: pointer; }
.mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
.num { font-variant-numeric: tabular-nums; }
.muted { color: var(--muted); }
.ok { color: var(--ok); }
.warn { color: var(--warn); }
.bad { color: var(--bad); }
.sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; }

/* ---- Topbar ---- */
.topbar { border-bottom: 1px solid var(--line); padding: 12px 28px; }
.topbar-inner {
  max-width: 1360px;
  margin: 0 auto;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px 16px;
}
.brand { margin: 0; font: 500 26px/1.1 var(--serif); letter-spacing: -0.01em; white-space: nowrap; }
.top-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; min-width: 0; }
.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  min-height: 36px;
  padding: 7px 14px;
  border-radius: 9px;
  border: 1px solid var(--line);
  background: transparent;
  color: var(--text);
  font-size: 13px;
  font-weight: 500;
  line-height: 1.25;
  text-decoration: none;
  white-space: nowrap;
  transition: border-color 120ms ease, background-color 120ms ease, color 120ms ease;
}
.btn:hover { border-color: var(--line-strong); background: var(--panel-2); text-decoration: none; }
.btn:disabled { opacity: 0.4; cursor: not-allowed; }
.btn.primary { background: var(--accent); border-color: var(--accent); color: var(--on-accent); font-weight: 600; }
.btn.primary:hover { background: color-mix(in srgb, var(--accent) 86%, var(--text)); }
.btn.subtle { border-color: transparent; color: var(--muted); }
.btn.subtle:hover { color: var(--text); }
.btn.sm { min-height: 30px; padding: 4px 10px; font-size: 12.5px; }
.btn.icon { width: 36px; padding: 0; }
.btn.active { border-color: var(--accent); background: color-mix(in srgb, var(--accent) 14%, transparent); }
.btn:focus-visible, .select:focus-visible, .input:focus-visible, summary:focus-visible, .tab-btn:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.input, .select {
  min-height: 36px;
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: 9px;
  padding: 6px 10px;
  font-size: 13px;
  color: var(--text);
  min-width: 0;
  max-width: 100%;
  transition: border-color 120ms ease;
}
.input:hover, .select:hover { border-color: var(--line-strong); }
.menu { position: relative; }
.menu > summary { list-style: none; cursor: pointer; }
.menu > summary::-webkit-details-marker { display: none; }
.menu-pop {
  position: absolute;
  right: 0;
  top: calc(100% + 8px);
  z-index: 40;
  width: min(320px, calc(100vw - 32px));
  display: flex;
  flex-direction: column;
  gap: 12px;
  padding: 14px;
  background: var(--panel);
  border: 1px solid var(--line-strong);
  border-radius: 12px;
  box-shadow: 0 16px 40px rgba(0, 0, 0, 0.3);
}
.sync-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--neutral); flex: none; }
.sync-dot.on { background: var(--ok); }
.source-tag { font-size: 12px; color: var(--muted); }
.source-tag.live-api { color: var(--warn); }
.sync-chip { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 12px; color: var(--muted); }
.sync-chip[hidden] { display: none; }
.db-badge { color: var(--ok); font-weight: 600; white-space: nowrap; }
.sync-msg { font-size: 12px; }
.user-form { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 8px; border-top: 1px solid var(--line); padding-top: 12px; }
.user-form .user-in { grid-column: 1 / -1; }
.user-form #resetDefaultBtn { grid-column: 1 / -1; }

/* ---- Tabs ---- */
.tab-shell { border-bottom: 1px solid var(--line); padding: 0 28px; }
.tab-inner { max-width: 1360px; margin: 0 auto; display: flex; align-items: center; justify-content: space-between; gap: 16px; }
.tab-bar { display: flex; gap: 6px; overflow-x: auto; scrollbar-width: none; min-width: 0; }
.tab-bar::-webkit-scrollbar { display: none; }
.tab-btn {
  background: transparent;
  border: 0;
  border-bottom: 2px solid transparent;
  margin-bottom: -1px;
  padding: 12px 10px 11px;
  color: var(--muted);
  font-size: 13.5px;
  white-space: nowrap;
  flex: none;
}
.tab-btn:hover { color: var(--text); }
.tab-btn.active { color: var(--text); border-bottom-color: var(--accent); font-weight: 600; }
.slice-count { font-size: 12px; color: var(--muted); white-space: nowrap; }

/* ---- Main workspace ---- */
.main-wrap {
  max-width: 1416px;
  margin: 0 auto;
  padding: 18px 28px 32px;
}
.stack { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
.grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; align-items: start; }
.panel {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 18px 20px;
  min-width: 0;
}
.panel-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 12px;
  margin-bottom: 12px;
}
.panel-head h2 {
  margin: 0;
  font-family: var(--serif);
  font-size: 18px;
  font-weight: 600;
  color: var(--text);
}
.panel-sub {
  font-size: 12.5px;
  color: var(--muted);
}

/* ---- Stat strip (compact, high density) ---- */
.stat-strip {
  display: grid;
  grid-template-columns: repeat(7, minmax(0, 1fr));
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  overflow: hidden;
}
.stat-cell {
  padding: 9px 12px;
  border-right: 1px solid var(--line);
  min-width: 0;
}
.stat-cell:last-child { border-right: 0; }
.stat-k { font-size: 12px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.stat-v { font-size: 17px; font-weight: 700; line-height: 1.25; margin-top: 2px; font-variant-numeric: tabular-nums; }
.stat-d { font-size: 11.5px; color: var(--muted); margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* ---- Tables ---- */
.table-wrap {
  width: 100%;
  overflow-x: auto;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: var(--bg);
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
th, td {
  padding: 7px 10px;
  text-align: left;
  border-bottom: 1px solid var(--line);
  vertical-align: middle;
}
th {
  background: var(--panel-2);
  color: var(--muted);
  font-weight: 600;
  font-size: 12px;
  white-space: nowrap;
}
tr:last-child td { border-bottom: 0; }
tbody tr:hover { background: color-mix(in srgb, var(--text) 3%, transparent); }
tbody tr.clickable { cursor: pointer; }
tbody tr.selected { background: color-mix(in srgb, var(--accent) 12%, transparent); }
.r { text-align: right; }
.c { text-align: center; }

/* ---- Bars ---- */
.wdl-bar {
  display: flex;
  height: 8px;
  min-width: 72px;
  border-radius: 3px;
  overflow: hidden;
  background: var(--panel-2);
}
.wdl-w { background: var(--ok); }
.wdl-d { background: var(--neutral); }
.wdl-l { background: var(--bad); }
.hbar-track {
  height: 8px;
  width: 100%;
  background: var(--panel-2);
  border-radius: 3px;
  overflow: hidden;
}
.hbar-fill { height: 100%; background: var(--accent); border-radius: 3px; }
.hbar-fill.bad { background: var(--bad); }
.hbar-fill.warn { background: var(--warn); }
.hbar-fill.ok { background: var(--ok); }
.leak-row {
  display: grid;
  grid-template-columns: minmax(150px, 220px) minmax(0, 1fr) 78px 92px;
  gap: 8px 12px;
  align-items: center;
  padding: 8px 10px;
  border-bottom: 1px solid var(--line);
}
.leak-row:last-child { border-bottom: 0; }
.leak-row.clickable { cursor: pointer; }
.leak-row.clickable:hover { background: var(--panel-2); }

/* ---- Charts ---- */
.chart-box {
  position: relative;
  width: 100%;
  overflow: hidden;
}
.chart-svg {
  width: 100%;
  height: auto;
  display: block;
}
.chart-tooltip {
  position: absolute;
  pointer-events: none;
  z-index: 20;
  background: var(--panel-2);
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 6px 9px;
  font-size: 12px;
  color: var(--text);
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.28);
  white-space: nowrap;
}
.chart-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 14px;
  align-items: center;
  font-size: 12.5px;
}
.leg-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  cursor: pointer;
  user-select: none;
}
.leg-swatch { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }

/* ---- Pagination ---- */
.pager {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 12px;
  margin-top: 10px;
  font-size: 12.5px;
  color: var(--muted);
}
.pager-left, .pager-right {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}

/* ---- Filter bar ---- */
.filter-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 12px;
}
.filter-bar .input { flex: 1 1 180px; max-width: 300px; }

/* ---- Chessboard & Blunder Trainer ---- */
.trainer-layout {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(340px, 420px);
  gap: 32px;
  align-items: start;
}
.board-col { width: 100%; max-width: calc(max(340px, 100vh - 250px) + 30px); margin: 0 auto; min-width: 0; }
.board-head { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; }
.board-title { margin: 0; font: 500 20px/1.3 var(--serif); min-width: 0; }
.board-title span { color: var(--muted); }
.board-clock { font-family: var(--mono); font-size: 18px; white-space: nowrap; }
.board-meta { display: flex; flex-wrap: wrap; gap: 2px 12px; margin: 2px 0 10px; font-size: 12.5px; color: var(--muted); }
.board-actions { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; padding-left: 30px; }
.board-stage {
  display: grid;
  grid-template-columns: 22px minmax(0, 1fr);
  gap: 8px;
  align-items: stretch;
}
.side { display: flex; flex-direction: column; min-width: 0; border-left: 1px solid var(--line); padding-left: 28px; }
.side-block { padding: 16px 0; border-bottom: 1px solid var(--line); min-width: 0; }
.side-block:first-child { padding-top: 2px; }
.side-block:last-child { border-bottom: 0; }
.side-title { margin: 0 0 8px; display: flex; align-items: baseline; justify-content: space-between; gap: 8px; font: 500 18px/1.3 var(--serif); }
.elo-line { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px; color: var(--muted); }
.elo-line strong { font: 600 26px/1.15 var(--serif); color: var(--text); font-variant-numeric: lining-nums tabular-nums; margin-left: 2px; }
.elo-line strong.ok { color: var(--ok); }
.elo-sub { margin: 4px 0 10px; font-size: 12.5px; color: var(--muted); }
.disclosure > summary { cursor: pointer; font-size: 12.5px; color: var(--muted); width: fit-content; }
.disclosure > summary:hover { color: var(--text); }
.disclosure-body { display: flex; flex-direction: column; gap: 12px; padding-top: 12px; }
.focus-row { display: flex; gap: 8px; }
.focus-row .select { flex: 1 1 auto; }
.filter-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
.queue-list { display: flex; flex-direction: column; }
.eval-bar {
  position: relative;
  width: 22px;
  background: var(--eval-bg);
  border: 1px solid var(--line);
  border-radius: 4px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  justify-content: flex-end;
}
.eval-bar.flipped { justify-content: flex-start; }
.eval-fill {
  width: 100%;
  background: var(--eval-fill);
  transition: height 180ms ease;
}
.eval-num {
  position: absolute;
  left: 0;
  right: 0;
  text-align: center;
  font-size: 10px;
  font-weight: 700;
  font-family: var(--mono);
  padding: 2px 1px;
  pointer-events: none;
}
.eval-num.top { top: 2px; color: #eef1f5; }
.eval-num.bot { bottom: 2px; color: #111418; }
.chessboard-wrap {
  position: relative;
  width: 100%;
  aspect-ratio: 1 / 1;
  border-radius: 6px;
  overflow: hidden;
  user-select: none;
  box-shadow: 0 18px 40px -22px rgba(0, 0, 0, 0.55);
  background: var(--sq-dark);
}
.chessboard-svg {
  width: 100%;
  height: 100%;
  display: block;
}
.sq-hit { cursor: pointer; }
.promo-overlay {
  position: absolute;
  inset: 0;
  background: rgba(14, 16, 19, 0.84);
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 10px;
  z-index: 10;
}
.promo-row { display: flex; gap: 8px; }
.promo-btn {
  width: 56px;
  height: 56px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: var(--panel-2);
  padding: 4px;
  display: flex;
  align-items: center;
  justify-content: center;
}
.promo-btn:hover { border-color: var(--accent); }
.feedback-box {
  font-size: 14px;
  line-height: 1.6;
}
.pv-line {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 6px;
  padding: 6px 8px;
  border-top: 1px solid var(--line);
  font-size: 12.5px;
}
.pv-line:first-child { border-top: 0; }
.pv-score {
  font-family: var(--mono);
  font-weight: 700;
  min-width: 52px;
  color: var(--accent);
}
.pv-mv {
  background: transparent;
  border: 1px solid transparent;
  border-radius: 4px;
  padding: 1px 4px;
  font-family: var(--mono);
  font-size: 12.5px;
  color: var(--text);
}
.pv-mv:hover { border-color: var(--line); background: var(--panel-2); }
.pv-mv.active { border-color: var(--accent); background: color-mix(in srgb, var(--accent) 18%, transparent); }
.drill-item {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  gap: 2px 12px;
  padding: 9px 10px;
  margin: 0 -10px;
  border-radius: 9px;
  cursor: pointer;
  align-items: center;
}
.drill-item:hover { background: var(--panel-2); }
.drill-item.active { background: color-mix(in srgb, var(--accent) 16%, transparent); }
.drill-line { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.drill-sub { font-size: 12px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.drill-loss { text-align: right; font-size: 12.5px; color: var(--muted); }
.status-mark { font-family: var(--mono); font-size: 12px; font-weight: 700; text-align: center; }

/* ---- Next Elo Jump plan details ---- */
.jump-range { font-family: var(--mono); font-weight: 700; white-space: nowrap; }
.jump-stage-title { font-weight: 600; font-size: 13px; }
.jump-kpis { display: flex; flex-direction: column; gap: 3px; font-size: 12.5px; color: var(--muted); }
.jump-meter { height: 5px; border-radius: 3px; background: var(--panel-2); overflow: hidden; margin-bottom: 10px; }
.jump-meter-fill { height: 100%; background: var(--accent); }
.jump-session { font-size: 12px; color: var(--muted); }

/* ---- Current Elo vs Expected New Elo ---- */
.elo-kpis {
  display: flex;
  align-items: center;
  gap: 9px;
  flex-wrap: wrap;
}
.elo-kpi-box {
  display: flex;
  flex-direction: column;
  gap: 0;
  padding-right: 9px;
  border-right: 1px solid var(--line);
  min-width: 0;
}
.elo-kpi-box:last-child { border-right: 0; padding-right: 0; }
.elo-kpi-lbl { font-size: 10.5px; color: var(--muted); white-space: nowrap; }
.elo-kpi-val {
  display: inline-flex;
  align-items: baseline;
  gap: 5px;
  font-size: 15px;
  font-weight: 700;
  line-height: 1.15;
  font-family: var(--mono);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.elo-gain-pill {
  font-size: 10.5px;
  font-weight: 700;
  padding: 0 5px;
  border-radius: 4px;
  border: 1px solid color-mix(in srgb, var(--ok) 50%, transparent);
  background: color-mix(in srgb, var(--ok) 14%, transparent);
  color: var(--ok);
  white-space: nowrap;
}
.elo-gain-pill.flat {
  border-color: var(--line);
  background: var(--panel-2);
  color: var(--muted);
}
.elo-leak-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}
.elo-leak-pill {
  padding: 2px 7px;
  border-radius: 4px;
  border: 1px solid var(--line);
  background: var(--panel);
  color: var(--muted);
  font-size: 11px;
  font-family: var(--mono);
  white-space: nowrap;
  transition: border-color 120ms ease, color 120ms ease, background-color 120ms ease;
}
.elo-leak-pill:hover { border-color: var(--accent); color: var(--text); }
.elo-leak-pill.active {
  border-color: var(--accent);
  background: color-mix(in srgb, var(--accent) 16%, transparent);
  color: var(--text);
  font-weight: 600;
}
.elo-leak-pill .lk-earn { color: var(--ok); font-weight: 700; }
.elo-spark-wrap { display: flex; flex-direction: column; gap: 2px; }
.elo-spark-title { font-size: 12px; color: var(--muted); }
.elo-spark-svg { width: 100%; max-width: 260px; height: 48px; display: block; }
.elo-summary-strip {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 14px;
  padding: 10px 14px;
}
.elo-delta-callout {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 3px 8px;
  border-radius: 5px;
  border: 1px solid color-mix(in srgb, var(--ok) 45%, transparent);
  background: color-mix(in srgb, var(--ok) 12%, transparent);
  color: var(--ok);
  font-size: 12px;
  font-weight: 600;
}
.coach-card {
  padding: 14px;
  border: 1px solid var(--line);
  border-radius: 12px;
  background: var(--bg);
  font-size: 13px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.coach-card.ok { border-color: color-mix(in srgb, var(--ok) 60%, transparent); background: color-mix(in srgb, var(--ok) 8%, transparent); }
.coach-card.bad { border-color: color-mix(in srgb, var(--bad) 65%, transparent); background: color-mix(in srgb, var(--bad) 9%, transparent); }
.coach-card.warn { border-color: color-mix(in srgb, var(--warn) 60%, transparent); background: color-mix(in srgb, var(--warn) 8%, transparent); }
.coach-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 6px 10px;
}
.coach-title { font-weight: 700; font-size: 14px; }
.coach-row { line-height: 1.45; }
.coach-lbl { font-weight: 700; color: var(--text); margin-right: 4px; }
.coach-habit {
  padding: 6px 9px;
  border-left: 3px solid var(--accent);
  background: var(--panel);
  border-radius: 0 4px 4px 0;
  font-size: 12.5px;
}
.coach-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 2px;
}
.ref-strip {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px 6px;
  padding: 6px 8px;
  border: 1px solid var(--line);
  border-radius: 5px;
  background: var(--panel);
  font-size: 12.5px;
}
.leak-tag-row {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  margin-top: 3px;
}
.leak-tag {
  font-size: 10.5px;
  font-family: var(--mono);
  padding: 1px 5px;
  border-radius: 4px;
  border: 1px solid var(--line);
  color: var(--muted);
  background: var(--panel);
  white-space: nowrap;
}

/* ---- Opening tree + mini board ---- */
.tree-layout {
  display: grid;
  grid-template-columns: 240px minmax(0, 1fr);
  gap: 16px;
  align-items: start;
}
.crumbs {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px;
  font-size: 12.5px;
  margin-bottom: 10px;
}
.crumb-btn {
  background: var(--panel-2);
  border: 1px solid var(--line);
  border-radius: 4px;
  padding: 2px 7px;
  font-family: var(--mono);
  font-size: 12px;
}
.crumb-btn:hover { border-color: var(--accent); }

/* ---- Roadmap ---- */
.stage-tabs {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 8px;
  margin-bottom: 14px;
}
.stage-tab {
  text-align: left;
  padding: 9px 10px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: var(--bg);
  transition: border-color 120ms ease, background-color 120ms ease;
}
.stage-tab:hover { border-color: var(--line-strong); }
.stage-tab.active { border-color: var(--accent); background: color-mix(in srgb, var(--accent) 12%, transparent); }
.stage-tab-num { font-size: 11.5px; color: var(--muted); }
.stage-tab-range { font-size: 14px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
.stage-tab-name { font-size: 12px; color: var(--muted); margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.split-bar {
  display: flex;
  height: 14px;
  border-radius: 4px;
  overflow: hidden;
  border: 1px solid var(--line);
}
.habit-item {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  padding: 7px 0;
  border-bottom: 1px solid var(--line);
  cursor: pointer;
}
.habit-item:last-child { border-bottom: 0; }
.habit-item input { margin-top: 3px; accent-color: var(--accent); }
.habit-item.done span { color: var(--muted); text-decoration: line-through; }

/* ---- States ---- */
.state-box {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 20px;
  display: flex;
  flex-direction: column;
  gap: 10px;
  align-items: flex-start;
}
.progress-track {
  width: 100%;
  max-width: 420px;
  height: 6px;
  background: var(--panel-2);
  border-radius: 3px;
  overflow: hidden;
}
.progress-fill {
  height: 100%;
  background: var(--accent);
  transition: width 150ms ease;
}

/* ---- Responsive ---- */
@media (max-width: 1080px) {
  .stat-strip { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  .stat-cell { border-bottom: 1px solid var(--line); }
  .trainer-layout { grid-template-columns: minmax(0, 1fr); gap: 20px; }
  .board-col { max-width: 640px; }
  .side { border-left: 0; padding-left: 0; max-width: 640px; width: 100%; margin: 0 auto; }
  .side #coachBlock { order: -1; padding-top: 2px; }
  .slice-count { display: none; }
  .grid-2 { grid-template-columns: minmax(0, 1fr); }
  .stage-tabs { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 720px) {
  .topbar { padding: 10px 14px; }
  .brand { font-size: 22px; }
  .topbar-inner { position: relative; }
  .menu { position: static; }
  #themeToggleBtn { position: absolute; right: 0; top: -4px; }
  .top-actions { width: 100%; flex-wrap: nowrap; gap: 8px; }
  .top-actions #sliceSel { flex: 1 1 auto; }
  .wide-only { display: none; }
  .menu-pop { left: 0; right: auto; }
  .top-actions #tourneyLink { padding: 7px 8px; }
  .tab-shell { padding: 0 8px; }
  .main-wrap { padding: 14px; }
  .stat-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .tree-layout { grid-template-columns: minmax(0, 1fr); }
  .tree-layout .mini-board-col { max-width: 260px; margin: 0 auto; width: 100%; }
  .leak-row { grid-template-columns: minmax(0, 1fr) 68px 80px; }
  .leak-row .leak-bar-cell { grid-column: 1 / -1; }
  .board-stage { grid-template-columns: 16px minmax(0, 1fr); gap: 6px; }
  .eval-bar { width: 16px; }
  .eval-num { display: none; }
  .board-actions { padding-left: 22px; }
  .board-title { font-size: 17px; }
  .stage-tabs { grid-template-columns: minmax(0, 1fr); }
  .elo-kpis { gap: 6px 10px; }
  .elo-kpi-box { border-right: 0; padding-right: 4px; }
}
"""

PIECE_SPRITE_SVG = """<svg xmlns="http://www.w3.org/2000/svg" style="display:none" aria-hidden="true">
<defs>
  <g id="pc-wK" fill="#ffffff" stroke="#181b20" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
    <path d="M22.5 11.6V6M20 8h5" fill="none"/>
    <path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5"/>
    <path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z"/>
    <path d="M11.5 30c5.5-3 15.5-3 21 0M11.5 33.5c5.5-3 15.5-3 21 0M11.5 37c5.5-3 15.5-3 21 0" fill="none"/>
  </g>
  <g id="pc-wQ" fill="#ffffff" stroke="#181b20" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
    <circle cx="6" cy="12" r="2.5"/><circle cx="14" cy="9" r="2.5"/><circle cx="22.5" cy="8" r="2.5"/><circle cx="31" cy="9" r="2.5"/><circle cx="39" cy="12" r="2.5"/>
    <path d="M9 26c8.5-1.5 21-1.5 27 0l2.5-12.5L31 25l-.3-14.1-5.2 13.6-3-14.5-3 14.5-5.2-13.6L14 25 6.5 13.5 9 26z"/>
    <path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/>
    <path d="M11.5 30c3.5-1 18.5-1 22 0M12 33.5c6-1 15-1 21 0" fill="none"/>
  </g>
  <g id="pc-wR" fill="#ffffff" stroke="#181b20" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
    <path d="M9 39h27v-3H9v3zM12 36v-4h21v4H12zM11 14V9h4v2h5V9h5v2h5V9h4v5"/>
    <path d="M34 14l-3 3H14l-3-3"/>
    <path d="M31 17v12.5H14V17"/>
    <path d="M31 29.5l1.5 2.5h-20l1.5-2.5"/>
    <path d="M11 14h23" fill="none"/>
  </g>
  <g id="pc-wB" fill="#ffffff" stroke="#181b20" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
    <path d="M9 36c3.4-1 10.1.4 13.5-2 3.4 2.4 10.1 1 13.5 2 0 0 1.6.5 3 2-.7 1-1.6 1-3 .5-3.4-1-10.1.5-13.5-1-3.4 1.5-10.1 0-13.5 1-1.4.5-2.3.5-3-.5 1.4-1.5 3-2 3-2z"/>
    <path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/>
    <circle cx="22.5" cy="8" r="2.5"/>
    <path d="M17.5 26h10M15 30h15M22.5 15.5v5M20 18h5" fill="none"/>
  </g>
  <g id="pc-wN" fill="#ffffff" stroke="#181b20" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
    <path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21"/>
    <path d="M24 18c.4 2.9-5.6 7.4-8 9-3 2-2.8 4.3-5 4-1-.9 1.4-3 0-3-1 0 .2 1.2-1 2-1 0-4 1-4-4 0-2 6-12 6-12s1.9-1.9 2-3.5c-.7-1-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.8-2 2.5-3c1 0 1 3 1 3"/>
    <circle cx="15" cy="15.5" r="0.8" fill="#181b20"/>
    <path d="M9.5 25.5a0.5 0.5 0 1 1-1 0 0.5 0.5 0 1 1 1 0z" fill="#181b20"/>
  </g>
  <g id="pc-wP" fill="#ffffff" stroke="#181b20" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
    <path d="M22.5 9c-2.2 0-4 1.8-4 4 0 .9.3 1.7.8 2.4-2 .9-3.3 2.9-3.3 5.1 0 2 1 3.8 2.6 4.8-3 1.1-7.4 5.5-7.4 13.2h23.5c0-7.7-4.4-12.1-7.4-13.2 1.6-1 2.6-2.8 2.6-4.8 0-2.2-1.3-4.2-3.3-5.1.5-.7.8-1.5.8-2.4 0-2.2-1.8-4-4-4z"/>
  </g>
  <g id="pc-bK" fill="#1b1e24" stroke="#101216" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
    <path d="M22.5 11.6V6M20 8h5" fill="none" stroke="#101216"/>
    <path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5"/>
    <path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z"/>
    <path d="M11.5 30c5.5-3 15.5-3 21 0M11.5 33.5c5.5-3 15.5-3 21 0M11.5 37c5.5-3 15.5-3 21 0" fill="none" stroke="#dce1e8" stroke-width="1.2"/>
  </g>
  <g id="pc-bQ" fill="#1b1e24" stroke="#101216" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
    <circle cx="6" cy="12" r="2.5"/><circle cx="14" cy="9" r="2.5"/><circle cx="22.5" cy="8" r="2.5"/><circle cx="31" cy="9" r="2.5"/><circle cx="39" cy="12" r="2.5"/>
    <path d="M9 26c8.5-1.5 21-1.5 27 0l2.5-12.5L31 25l-.3-14.1-5.2 13.6-3-14.5-3 14.5-5.2-13.6L14 25 6.5 13.5 9 26z"/>
    <path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/>
    <path d="M11 29.5c3.5-1 19.5-1 23 0M11.5 33.5c6-1 16-1 22 0M11 37c6 1 17 1 23 0" fill="none" stroke="#dce1e8" stroke-width="1.2"/>
  </g>
  <g id="pc-bR" fill="#1b1e24" stroke="#101216" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
    <path d="M9 39h27v-3H9v3zM12.5 32l1.5-2.5h17l1.5 2.5h-20zM12 36v-4h21v4H12z"/>
    <path d="M14 29.5v-13h17v13H14zM14 16.5L11 14h23l-3 2.5H14zM11 14V9h4v2h5V9h5v2h5V9h4v5H11z"/>
    <path d="M12 35.5h21M13 31.5h19M14 29.5h17M14 16.5h17M11 14h23" fill="none" stroke="#dce1e8" stroke-width="1.1"/>
  </g>
  <g id="pc-bB" fill="#1b1e24" stroke="#101216" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
    <path d="M9 36c3.4-1 10.1.4 13.5-2 3.4 2.4 10.1 1 13.5 2 0 0 1.6.5 3 2-.7 1-1.6 1-3 .5-3.4-1-10.1.5-13.5-1-3.4 1.5-10.1 0-13.5 1-1.4.5-2.3.5-3-.5 1.4-1.5 3-2 3-2z"/>
    <path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/>
    <circle cx="22.5" cy="8" r="2.5"/>
    <path d="M17.5 26h10M15 30h15M22.5 15.5v5M20 18h5" fill="none" stroke="#dce1e8" stroke-width="1.3"/>
  </g>
  <g id="pc-bN" fill="#1b1e24" stroke="#101216" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
    <path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21"/>
    <path d="M24 18c.4 2.9-5.6 7.4-8 9-3 2-2.8 4.3-5 4-1-.9 1.4-3 0-3-1 0 .2 1.2-1 2-1 0-4 1-4-4 0-2 6-12 6-12s1.9-1.9 2-3.5c-.7-1-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.8-2 2.5-3c1 0 1 3 1 3"/>
    <circle cx="15" cy="15.5" r="0.9" fill="#dce1e8" stroke="none"/>
    <path d="M24.5 10.4c.5 2 10.5 6.8 11 26.6" fill="none" stroke="#dce1e8" stroke-width="1.2"/>
  </g>
  <g id="pc-bP" fill="#1b1e24" stroke="#101216" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
    <path d="M22.5 9c-2.2 0-4 1.8-4 4 0 .9.3 1.7.8 2.4-2 .9-3.3 2.9-3.3 5.1 0 2 1 3.8 2.6 4.8-3 1.1-7.4 5.5-7.4 13.2h23.5c0-7.7-4.4-12.1-7.4-13.2 1.6-1 2.6-2.8 2.6-4.8 0-2.2-1.3-4.2-3.3-5.1.5-.7.8-1.5.8-2.4 0-2.2-1.8-4-4-4z"/>
  </g>
</defs>
</svg>"""

APP_JS = r"""
(function () {
  "use strict";

  const CFG = window.LICHESS_LEARNING_CONFIG || {
    defaultUser: "marvijochess",
    dataBase: ".",
    tourneyHref: "/ai-chess/",
    apiBase: ""
  };
  const API_BASE = String(CFG.apiBase || "").trim().replace(/\/+$/, "");
  const AUTO_SYNC_COOLDOWN_MS = 6 * 60 * 60 * 1000;

  const TRAINABLE_LEAK_KEYS = [
    "winning_throws",
    "tactical_blindspots",
    "time_trouble",
    "endgame_leaks",
    "opening_leaks"
  ];

  const LEAK_ELO_PILL_LABELS = {
    winning_throws: "Winning",
    tactical_blindspots: "Tactics",
    time_trouble: "Time",
    endgame_leaks: "Endgame",
    opening_leaks: "Opening"
  };

  const SLICE_DEFS = [
    { key: "all", label: "All Games" },
    { key: "blitz", label: "Blitz" },
    { key: "bullet", label: "Bullet" },
    { key: "rapid", label: "Rapid" },
    { key: "recent_12m", label: "Last 12 Months" },
    { key: "recent_90d", label: "Last 90 Days" },
    { key: "white", label: "As White" },
    { key: "black", label: "As Black" }
  ];

  const TAB_DEFS = [
    { key: "trainer", label: "Next Elo Jump" },
    { key: "overview", label: "Overview & Elo Leaks" },
    { key: "openings", label: "Openings & Repertoire" },
    { key: "phases", label: "Phases, Tactics & Endgames" },
    { key: "clock", label: "Clock, Tilt & Psychology" },
    { key: "roadmap", label: "Road to GM" },
    { key: "games", label: "All Games" }
  ];

  const FOCUS_DEFS = [
    { key: "next_jump", label: "Next Jump Mix", leakKey: null },
    { key: "winning_throws", label: "Winning Throws", leakKey: "winning_throws" },
    { key: "tactical_blindspots", label: "Tactical Blindspots", leakKey: "tactical_blindspots" },
    { key: "time_trouble", label: "Time Trouble", leakKey: "time_trouble" },
    { key: "endgame_leaks", label: "Endgame Leaks", leakKey: "endgame_leaks" },
    { key: "opening_leaks", label: "Opening Leaks", leakKey: "opening_leaks" },
    { key: "all", label: "All Drills", leakKey: null }
  ];

  const LEAK_SHORT_LABELS = {
    winning_throws: "Win Throw",
    tactical_blindspots: "Tactic",
    time_trouble: "Clock",
    endgame_leaks: "Endgame",
    opening_leaks: "Opening"
  };

  const PAGE_SIZES = [10, 25, 50, 100];
  const FILES = "abcdefgh";
  const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

  // =========================================================================
  // Pure vanilla JS ChessCore (FEN, full legal movegen, UCI, SAN, checks)
  // =========================================================================
  const ChessCore = (function () {
    function sqToIdx(sq) {
      if (!sq || sq.length < 2) return -1;
      const c = FILES.indexOf(sq[0]);
      const r = 8 - parseInt(sq[1], 10);
      if (c < 0 || r < 0 || r > 7) return -1;
      return r * 8 + c;
    }

    function idxToSq(idx) {
      return FILES[idx & 7] + String(8 - (idx >> 3));
    }

    function parseFen(fen) {
      const parts = String(fen || START_FEN).trim().split(/\s+/);
      const board = new Array(64).fill("");
      const rows = (parts[0] || "").split("/");
      for (let r = 0; r < 8; r++) {
        let c = 0;
        const row = rows[r] || "";
        for (let i = 0; i < row.length; i++) {
          const ch = row[i];
          if (ch >= "1" && ch <= "8") {
            c += parseInt(ch, 10);
          } else if (c < 8) {
            board[r * 8 + c] = ch;
            c++;
          }
        }
      }
      return {
        board,
        turn: parts[1] === "b" ? "b" : "w",
        castling: parts[2] && parts[2] !== "-" ? parts[2] : "",
        ep: parts[3] && parts[3] !== "-" ? sqToIdx(parts[3]) : -1,
        halfmove: parseInt(parts[4] || "0", 10) || 0,
        fullmove: parseInt(parts[5] || "1", 10) || 1
      };
    }

    function toFen(st) {
      const rows = [];
      for (let r = 0; r < 8; r++) {
        let out = "";
        let empty = 0;
        for (let c = 0; c < 8; c++) {
          const p = st.board[r * 8 + c];
          if (!p) {
            empty++;
          } else {
            if (empty) { out += String(empty); empty = 0; }
            out += p;
          }
        }
        if (empty) out += String(empty);
        rows.push(out);
      }
      return [
        rows.join("/"),
        st.turn,
        st.castling || "-",
        st.ep >= 0 ? idxToSq(st.ep) : "-",
        String(st.halfmove),
        String(st.fullmove)
      ].join(" ");
    }

    function pieceColor(p) {
      if (!p) return "";
      return p === p.toUpperCase() ? "w" : "b";
    }

    function isSquareAttacked(board, sq, byColor) {
      const r = sq >> 3;
      const c = sq & 7;
      const pawn = byColor === "w" ? "P" : "p";
      const pr = byColor === "w" ? r + 1 : r - 1;
      if (pr >= 0 && pr < 8) {
        if (c > 0 && board[pr * 8 + c - 1] === pawn) return true;
        if (c < 7 && board[pr * 8 + c + 1] === pawn) return true;
      }
      const knight = byColor === "w" ? "N" : "n";
      const kn = [[-2,-1],[-2,1],[-1,-2],[-1,2],[1,-2],[1,2],[2,-1],[2,1]];
      for (let i = 0; i < kn.length; i++) {
        const nr = r + kn[i][0], nc = c + kn[i][1];
        if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && board[nr * 8 + nc] === knight) return true;
      }
      const king = byColor === "w" ? "K" : "k";
      for (let dr = -1; dr <= 1; dr++) {
        for (let dc = -1; dc <= 1; dc++) {
          if (!dr && !dc) continue;
          const nr = r + dr, nc = c + dc;
          if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && board[nr * 8 + nc] === king) return true;
        }
      }
      const rook = byColor === "w" ? "R" : "r";
      const queen = byColor === "w" ? "Q" : "q";
      const bishop = byColor === "w" ? "B" : "b";
      const orth = [[-1,0],[1,0],[0,-1],[0,1]];
      for (let i = 0; i < 4; i++) {
        let nr = r + orth[i][0], nc = c + orth[i][1];
        while (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
          const p = board[nr * 8 + nc];
          if (p) { if (p === rook || p === queen) return true; break; }
          nr += orth[i][0]; nc += orth[i][1];
        }
      }
      const diag = [[-1,-1],[-1,1],[1,-1],[1,1]];
      for (let i = 0; i < 4; i++) {
        let nr = r + diag[i][0], nc = c + diag[i][1];
        while (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
          const p = board[nr * 8 + nc];
          if (p) { if (p === bishop || p === queen) return true; break; }
          nr += diag[i][0]; nc += diag[i][1];
        }
      }
      return false;
    }

    function applyRawMove(st, mv) {
      const board = st.board.slice();
      const piece = board[mv.from];
      const captured = board[mv.to];
      const isWhite = st.turn === "w";
      let castling = st.castling;
      let ep = -1;
      board[mv.from] = "";

      if (mv.epCapture) {
        const capSq = isWhite ? mv.to + 8 : mv.to - 8;
        board[capSq] = "";
      }
      if (mv.castle === "K") { board[63] = ""; board[61] = "R"; }
      else if (mv.castle === "Q") { board[56] = ""; board[59] = "R"; }
      else if (mv.castle === "k") { board[7] = ""; board[5] = "r"; }
      else if (mv.castle === "q") { board[0] = ""; board[3] = "r"; }

      let placed = piece;
      if (mv.promo) placed = isWhite ? mv.promo.toUpperCase() : mv.promo.toLowerCase();
      board[mv.to] = placed;

      if (piece === "K") castling = castling.replace(/[KQ]/g, "");
      else if (piece === "k") castling = castling.replace(/[kq]/g, "");
      if (mv.from === 63 || mv.to === 63) castling = castling.replace("K", "");
      if (mv.from === 56 || mv.to === 56) castling = castling.replace("Q", "");
      if (mv.from === 7 || mv.to === 7) castling = castling.replace("k", "");
      if (mv.from === 0 || mv.to === 0) castling = castling.replace("q", "");

      if ((piece === "P" || piece === "p") && Math.abs(mv.to - mv.from) === 16) {
        ep = (mv.from + mv.to) >> 1;
      }

      const halfmove = (piece === "P" || piece === "p" || captured || mv.epCapture) ? 0 : st.halfmove + 1;
      const fullmove = isWhite ? st.fullmove : st.fullmove + 1;
      return { board, turn: isWhite ? "b" : "w", castling, ep, halfmove, fullmove };
    }

    function kingSq(board, color) {
      const k = color === "w" ? "K" : "k";
      for (let i = 0; i < 64; i++) if (board[i] === k) return i;
      return -1;
    }

    function legalMoves(st) {
      const out = [];
      const us = st.turn;
      const them = us === "w" ? "b" : "w";
      const b = st.board;

      function tryPush(mv) {
        const next = applyRawMove(st, mv);
        const k = kingSq(next.board, us);
        if (k >= 0 && !isSquareAttacked(next.board, k, them)) {
          mv.uci = idxToSq(mv.from) + idxToSq(mv.to) + (mv.promo || "");
          out.push(mv);
        }
      }

      for (let sq = 0; sq < 64; sq++) {
        const p = b[sq];
        if (!p || pieceColor(p) !== us) continue;
        const r = sq >> 3, c = sq & 7;
        const pt = p.toLowerCase();

        if (pt === "p") {
          const dir = us === "w" ? -1 : 1;
          const startRow = us === "w" ? 6 : 1;
          const promoRow = us === "w" ? 0 : 7;
          const r1 = r + dir;
          if (r1 >= 0 && r1 < 8) {
            const fwd = r1 * 8 + c;
            if (!b[fwd]) {
              if (r1 === promoRow) {
                ["q", "r", "b", "n"].forEach(pr => tryPush({ from: sq, to: fwd, promo: pr }));
              } else {
                tryPush({ from: sq, to: fwd });
                if (r === startRow) {
                  const fwd2 = (r + dir * 2) * 8 + c;
                  if (!b[fwd2]) tryPush({ from: sq, to: fwd2 });
                }
              }
            }
            for (let dc = -1; dc <= 1; dc += 2) {
              const nc = c + dc;
              if (nc < 0 || nc > 7) continue;
              const cap = r1 * 8 + nc;
              if (b[cap] && pieceColor(b[cap]) === them) {
                if (r1 === promoRow) {
                  ["q", "r", "b", "n"].forEach(pr => tryPush({ from: sq, to: cap, promo: pr, capture: true }));
                } else {
                  tryPush({ from: sq, to: cap, capture: true });
                }
              } else if (cap === st.ep) {
                tryPush({ from: sq, to: cap, capture: true, epCapture: true });
              }
            }
          }
        } else if (pt === "n") {
          const kn = [[-2,-1],[-2,1],[-1,-2],[-1,2],[1,-2],[1,2],[2,-1],[2,1]];
          for (let i = 0; i < kn.length; i++) {
            const nr = r + kn[i][0], nc = c + kn[i][1];
            if (nr < 0 || nr > 7 || nc < 0 || nc > 7) continue;
            const to = nr * 8 + nc;
            if (!b[to] || pieceColor(b[to]) === them) tryPush({ from: sq, to, capture: !!b[to] });
          }
        } else if (pt === "b" || pt === "r" || pt === "q") {
          const dirs = [];
          if (pt !== "r") dirs.push([-1,-1],[-1,1],[1,-1],[1,1]);
          if (pt !== "b") dirs.push([-1,0],[1,0],[0,-1],[0,1]);
          for (let i = 0; i < dirs.length; i++) {
            let nr = r + dirs[i][0], nc = c + dirs[i][1];
            while (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
              const to = nr * 8 + nc;
              if (!b[to]) {
                tryPush({ from: sq, to });
              } else {
                if (pieceColor(b[to]) === them) tryPush({ from: sq, to, capture: true });
                break;
              }
              nr += dirs[i][0]; nc += dirs[i][1];
            }
          }
        } else if (pt === "k") {
          for (let dr = -1; dr <= 1; dr++) {
            for (let dc = -1; dc <= 1; dc++) {
              if (!dr && !dc) continue;
              const nr = r + dr, nc = c + dc;
              if (nr < 0 || nr > 7 || nc < 0 || nc > 7) continue;
              const to = nr * 8 + nc;
              if (!b[to] || pieceColor(b[to]) === them) tryPush({ from: sq, to, capture: !!b[to] });
            }
          }
          if (us === "w" && sq === 60 && !isSquareAttacked(b, 60, "b")) {
            if (st.castling.includes("K") && !b[61] && !b[62] && b[63] === "R" &&
                !isSquareAttacked(b, 61, "b") && !isSquareAttacked(b, 62, "b")) {
              tryPush({ from: 60, to: 62, castle: "K" });
            }
            if (st.castling.includes("Q") && !b[59] && !b[58] && !b[57] && b[56] === "R" &&
                !isSquareAttacked(b, 59, "b") && !isSquareAttacked(b, 58, "b")) {
              tryPush({ from: 60, to: 58, castle: "Q" });
            }
          } else if (us === "b" && sq === 4 && !isSquareAttacked(b, 4, "w")) {
            if (st.castling.includes("k") && !b[5] && !b[6] && b[7] === "r" &&
                !isSquareAttacked(b, 5, "w") && !isSquareAttacked(b, 6, "w")) {
              tryPush({ from: 4, to: 6, castle: "k" });
            }
            if (st.castling.includes("q") && !b[3] && !b[2] && !b[1] && b[0] === "r" &&
                !isSquareAttacked(b, 3, "w") && !isSquareAttacked(b, 2, "w")) {
              tryPush({ from: 4, to: 2, castle: "q" });
            }
          }
        }
      }
      return out;
    }

    function applyUci(st, uci) {
      if (!uci || uci.length < 4) return null;
      const norm = uci.trim().toLowerCase();
      const moves = legalMoves(st);
      const hit = moves.find(m => m.uci === norm) ||
                  moves.find(m => m.uci === norm + "q");
      return hit ? { state: applyRawMove(st, hit), move: hit } : null;
    }

    function applySan(st, rawSan) {
      if (!rawSan) return null;
      const clean = String(rawSan).trim().replace(/[+#!?]+$/g, "").replace(/0/g, "O");
      const moves = legalMoves(st);
      if (clean === "O-O") {
        const hit = moves.find(m => m.castle === "K" || m.castle === "k");
        return hit ? { state: applyRawMove(st, hit), move: hit } : null;
      }
      if (clean === "O-O-O") {
        const hit = moves.find(m => m.castle === "Q" || m.castle === "q");
        return hit ? { state: applyRawMove(st, hit), move: hit } : null;
      }
      const m = /^([NBRQK])?([a-h])?([1-8])?x?([a-h][1-8])(?:=([NBRQ]))?$/.exec(clean);
      if (!m) return applyUci(st, rawSan);
      const pieceType = (m[1] || "P").toLowerCase();
      const fromFile = m[2] || "";
      const fromRank = m[3] || "";
      const toIdx = sqToIdx(m[4]);
      const promo = (m[5] || "").toLowerCase();
      const hit = moves.find(mv => {
        const p = st.board[mv.from];
        if (!p || p.toLowerCase() !== pieceType) return false;
        if (mv.to !== toIdx) return false;
        if ((mv.promo || "") !== promo) return false;
        const fromSq = idxToSq(mv.from);
        if (fromFile && fromSq[0] !== fromFile) return false;
        if (fromRank && fromSq[1] !== fromRank) return false;
        return true;
      });
      return hit ? { state: applyRawMove(st, hit), move: hit } : null;
    }

    function moveToSan(st, mv) {
      if (mv.castle === "K" || mv.castle === "k") return "O-O";
      if (mv.castle === "Q" || mv.castle === "q") return "O-O-O";
      const p = st.board[mv.from];
      const pt = p ? p.toUpperCase() : "P";
      const fromSq = idxToSq(mv.from);
      const toSq = idxToSq(mv.to);
      let s = "";
      if (pt === "P") {
        if (mv.capture) s += fromSq[0] + "x";
        s += toSq;
        if (mv.promo) s += "=" + mv.promo.toUpperCase();
      } else {
        s += pt;
        const peers = legalMoves(st).filter(o =>
          o.from !== mv.from && o.to === mv.to && st.board[o.from] === p
        );
        if (peers.length) {
          const sameFile = peers.some(o => idxToSq(o.from)[0] === fromSq[0]);
          const sameRank = peers.some(o => idxToSq(o.from)[1] === fromSq[1]);
          if (!sameFile) s += fromSq[0];
          else if (!sameRank) s += fromSq[1];
          else s += fromSq;
        }
        if (mv.capture) s += "x";
        s += toSq;
      }
      const next = applyRawMove(st, mv);
      const oppK = kingSq(next.board, next.turn);
      if (oppK >= 0 && isSquareAttacked(next.board, oppK, st.turn)) {
        s += legalMoves(next).length === 0 ? "#" : "+";
      }
      return s;
    }

    function classifyEndgame(board) {
      const counts = { Q: 0, R: 0, B: 0, N: 0, P: 0 };
      let totalPieces = 0;
      for (let i = 0; i < 64; i++) {
        const p = board[i];
        if (!p) continue;
        const u = p.toUpperCase();
        if (u !== "K") { counts[u]++; if (u !== "P") totalPieces++; }
      }
      if (totalPieces === 0) return "Pure Pawn";
      if (counts.Q > 0 && counts.R === 0 && counts.B === 0 && counts.N === 0) return "Queen + Pawns";
      if (counts.R > 0 && counts.Q === 0 && counts.B === 0 && counts.N === 0) return "Rook + Pawns";
      if (counts.Q === 0 && counts.R === 0 && (counts.B + counts.N) > 0) return "Minor Piece";
      if (counts.Q === 0 && counts.R > 0 && (counts.B + counts.N) > 0) return "Rook + Minor";
      return "Heavy Piece";
    }

    const PIECE_CP = { p: 100, n: 300, b: 320, r: 500, q: 900, k: 20000 };
    const PIECE_NAMES = { p: "pawn", n: "knight", b: "bishop", r: "rook", q: "queen", k: "king" };

    function pieceVal(p) {
      return p ? (PIECE_CP[p.toLowerCase()] || 0) : 0;
    }

    function pieceName(p) {
      return p ? (PIECE_NAMES[p.toLowerCase()] || "piece") : "piece";
    }

    function doesPieceAttackSq(board, fromSq, targetSq) {
      const p = board[fromSq];
      if (!p || fromSq === targetSq) return false;
      const pt = p.toLowerCase();
      const col = pieceColor(p);
      const fr = fromSq >> 3, fc = fromSq & 7;
      const tr = targetSq >> 3, tc = targetSq & 7;
      const dr = tr - fr, dc = tc - fc;
      if (pt === "p") {
        const dir = col === "w" ? -1 : 1;
        return dr === dir && Math.abs(dc) === 1;
      }
      if (pt === "n") {
        const ar = Math.abs(dr), ac = Math.abs(dc);
        return (ar === 2 && ac === 1) || (ar === 1 && ac === 2);
      }
      if (pt === "k") {
        return Math.abs(dr) <= 1 && Math.abs(dc) <= 1;
      }
      const isDiag = Math.abs(dr) === Math.abs(dc);
      const isOrth = dr === 0 || dc === 0;
      if ((pt === "b" && !isDiag) || (pt === "r" && !isOrth) || (pt === "q" && !isDiag && !isOrth)) {
        return false;
      }
      const sr = dr === 0 ? 0 : (dr > 0 ? 1 : -1);
      const sc = dc === 0 ? 0 : (dc > 0 ? 1 : -1);
      let r = fr + sr, c = fc + sc;
      while (r !== tr || c !== tc) {
        if (board[r * 8 + c]) return false;
        r += sr; c += sc;
      }
      return true;
    }

    function staticExchangeGain(st, mv) {
      if (!mv || !mv.capture) return 0;
      const target = mv.to;
      let capVal = mv.epCapture ? 100 : pieceVal(st.board[target]);
      if (!capVal) return 0;
      const mover = st.board[mv.from];
      if (!mover) return 0;
      let occVal = mv.promo ? (PIECE_CP[mv.promo] || 900) : pieceVal(mover);
      if (mv.promo) capVal += occVal - 100;
      let sim = applyRawMove(st, mv);
      const gains = [capVal];
      for (let ply = 0; ply < 10; ply++) {
        const moves = legalMoves(sim).filter(m => m.to === target);
        if (!moves.length) break;
        moves.sort((a, b) => pieceVal(sim.board[a.from]) - pieceVal(sim.board[b.from]));
        const best = moves[0];
        const attVal = best.promo ? (PIECE_CP[best.promo] || 900) : pieceVal(sim.board[best.from]);
        gains.push(occVal - gains[gains.length - 1]);
        if (Math.max(-gains[gains.length - 2], gains[gains.length - 1]) < 0) break;
        occVal = attVal;
        sim = applyRawMove(sim, best);
      }
      for (let i = gains.length - 2; i >= 0; i--) {
        gains[i] = -Math.max(-gains[i], gains[i + 1]);
      }
      return gains[0];
    }

    function detectForkTargets(stAfterOpp, oppMv, victimColor) {
      const mover = stAfterOpp.board[oppMv.to];
      if (!mover) return [];
      const moverVal = pieceVal(mover);
      const out = [];
      for (let sq = 0; sq < 64; sq++) {
        const p = stAfterOpp.board[sq];
        if (!p || pieceColor(p) !== victimColor) continue;
        if (!doesPieceAttackSq(stAfterOpp.board, oppMv.to, sq)) continue;
        const pv = pieceVal(p);
        const sqName = idxToSq(sq);
        if (p.toLowerCase() === "k") {
          out.push({ val: 20000, label: "king on " + sqName });
        } else {
          const defended = isSquareAttacked(stAfterOpp.board, sq, victimColor);
          if (pv > moverVal || (!defended && pv >= 300)) {
            out.push({ val: pv, label: pieceName(p) + " on " + sqName });
          }
        }
      }
      out.sort((a, b) => b.val - a.val);
      return out.map(x => x.label);
    }

    function fallbackWhyMissed(drill) {
      const clk = drill && drill.clockSec != null ? Number(drill.clockSec) : null;
      const ev = drill && drill.evalBeforeCp != null ? Number(drill.evalBeforeCp) : 0;
      let clkPart = "";
      if (clk != null && isFinite(clk)) {
        if (clk < 5) clkPart = "Only " + clk.toFixed(1) + "s left - panic time-scramble move without a blunder check.";
        else if (clk < 15) clkPart = "Severe time pressure (" + clk.toFixed(1) + "s left) rushed your calculation.";
        else if (clk < 30) clkPart = "Low clock (" + Math.round(clk) + "s left) cut your blunder scan short.";
        else if (clk >= 60) {
          const s = Math.round(clk), m = Math.floor(s / 60), r = s % 60;
          clkPart = "You had plenty of time (" + m + "m " + (r < 10 ? "0" : "") + r + "s left) - this was a scan/complacency miss, not clock panic.";
        } else {
          clkPart = "With " + Math.round(clk) + "s on the clock, you still had time for a 3-second safety check.";
        }
      }
      let posPart = "In a sharp balanced fight, you skipped the concrete tactical check.";
      if (ev >= 300) posPart = "You were already winning and relaxed instead of finishing with forcing moves.";
      else if (ev >= 100) posPart = "You had the edge and stopped scanning opponent threats.";
      else if (ev <= -150) posPart = "Under defensive pressure, you missed the sharpest counter-resource.";
      return clkPart ? (clkPart + " " + posPart) : posPart;
    }

    function fallbackHabitCue(drill) {
      const th = String((drill && drill.theme) || "").toLowerCase();
      if (th === "missed_mate") return "When ahead near the enemy king, calculate forcing checks to mate first.";
      if (th === "allowed_mate") return "Before any move, verify opponent checks and your king's escape squares first.";
      if (th === "hung_piece") return "Run a 3-second capture scan on your landing square and every loose piece before releasing a move.";
      if (th === "endgame_throw") return "In the endgame, stop opponent counterplay first and verify checks one move deeper.";
      if (th === "opening_trap") return "In sharp opening lines, check concrete captures and checks before automatic developing moves.";
      return "Check all forcing checks, captures, and threats for both sides before settling on a quiet move.";
    }

    function extractRefutationPv(drill, stAfterPlayed) {
      if (drill && Array.isArray(drill.refutationPvSan) && drill.refutationPvSan.length) {
        return drill.refutationPvSan.slice();
      }
      const note = String((drill && drill.coachingNote) || "");
      const m = /\ballowing\s+(.+)/.exec(note);
      if (m && stAfterPlayed) {
        let tail = m[1];
        const cut = tail.indexOf(". Best was ");
        if (cut >= 0) tail = tail.slice(0, cut);
        tail = tail.replace(/\.+$/, "").trim();
        const toks = tail.split(/\s+/).filter(t => t && !/^\d+\.+$/.test(t)).map(t => t.replace(/^\d+\.+/, ""));
        const out = [];
        let cur = stAfterPlayed;
        for (let i = 0; i < Math.min(toks.length, 6); i++) {
          const ap = applySan(cur, toks[i]);
          if (!ap) break;
          out.push(moveToSan(cur, ap.move));
          cur = ap.state;
        }
        if (out.length) return out;
      }
      return [];
    }

    function diagnoseUserMove(stBefore, mv, drill) {
      const san = moveToSan(stBefore, mv);
      const uci = String(mv.uci || "").toLowerCase();
      const topLines = (drill && Array.isArray(drill.topLines)) ? drill.topLines : [];
      const bestLine = topLines[0] || null;
      const bestUci = String((drill && drill.bestUci) || (bestLine && bestLine.uci) || "").toLowerCase();
      const bestSan = (drill && drill.bestSan) || (bestLine && bestLine.san) || bestUci;
      const playedUci = String((drill && drill.playedUci) || "").toLowerCase();
      const playedSan = (drill && drill.playedSan) || playedUci;
      const userColor = stBefore.turn;
      const oppColor = userColor === "w" ? "b" : "w";
      const oppSide = oppColor === "w" ? "White" : "Black";
      const stAfter = applyRawMove(stBefore, mv);

      const whyYouMissed = (drill && drill.whyYouMissed) || fallbackWhyMissed(drill);
      const habitCue = (drill && drill.habitCue) || fallbackHabitCue(drill);
      const whyBestWins = (drill && drill.whyBestWins) || (bestSan + " is Stockfish 19's top continuation.");

      const playedApplied = playedUci ? applyUci(stBefore, playedUci) : null;
      const refPvSan = extractRefutationPv(drill, playedApplied ? playedApplied.state : null);
      let refFirstUci = String((drill && drill.refutationFirstUci) || "").toLowerCase();
      if (!refFirstUci && refPvSan.length && playedApplied) {
        const refAp = applySan(playedApplied.state, refPvSan[0]);
        if (refAp) refFirstUci = refAp.move.uci.toLowerCase();
      }
      const whyBlunderFails = (drill && drill.whyBlunderFails) ||
        (playedSan + " drops " + Math.round(Number((drill && drill.cpLoss) || 0)) + " cp" +
          (refPvSan.length ? " and allows " + refPvSan.slice(0, 4).join(" ") : "") + ".");

      // 1. Exact best move
      if (uci === bestUci) {
        return {
          verdict: "gm",
          cls: "ok",
          uci,
          san,
          title: "GM Move! " + san,
          whyBestWins,
          whyBlunderFails,
          whyYouMissed,
          habitCue,
          refutationPvSan: refPvSan,
          refutationFirstUci: refFirstUci,
          arrowUci: bestUci,
          arrowColor: "var(--ok)"
        };
      }

      // 2. Strong alternative (within 40 cp of best, or within 1 move of fastest forced mate)
      const bestCp = bestLine && bestLine.cp != null ? Number(bestLine.cp) : (drill && drill.evalBeforeCp != null ? Number(drill.evalBeforeCp) : null);
      const bestMate = bestLine && bestLine.mate != null ? Number(bestLine.mate) : null;
      const matchTop = topLines.find(tl => String(tl.uci || "").toLowerCase() === uci);
      if (matchTop) {
        const mMateTop = matchTop.mate != null ? Number(matchTop.mate) : null;
        const mCpTop = matchTop.cp != null ? Number(matchTop.cp) : null;
        if (bestMate != null && bestMate > 0) {
          if (mMateTop != null && mMateTop > 0 && mMateTop <= bestMate + 1) {
            return {
              verdict: "strong",
              cls: "ok",
              uci,
              san,
              title: "Strong Move! " + san,
              detail: mMateTop === bestMate
                ? (san + " also forces checkmate in " + mMateTop + " alongside " + bestSan + ".")
                : (san + " forces checkmate in " + mMateTop + " (+M" + mMateTop + " vs +M" + bestMate + " with " + bestSan + ")."),
              whyBestWins,
              whyBlunderFails,
              whyYouMissed,
              habitCue,
              refutationPvSan: refPvSan,
              refutationFirstUci: refFirstUci,
              arrowUci: bestUci,
              arrowColor: "var(--ok)"
            };
          }
        } else if (bestCp != null && mCpTop != null && !(mMateTop != null && mMateTop < 0)) {
          if (Math.abs(bestCp - mCpTop) <= 40) {
            return {
              verdict: "strong",
              cls: "ok",
              uci,
              san,
              title: "Strong Move! " + san,
              detail: san + " stays within 40 cp of Stockfish 19's #1 choice (" + bestSan + ").",
              whyBestWins,
              whyBlunderFails,
              whyYouMissed,
              habitCue,
              refutationPvSan: refPvSan,
              refutationFirstUci: refFirstUci,
              arrowUci: bestUci,
              arrowColor: "var(--ok)"
            };
          }
        }
      }

      // 3. Repeated game blunder
      if (uci === playedUci) {
        return {
          verdict: "blunder",
          cls: "bad",
          uci,
          san,
          title: "Repeated Your Game Blunder: " + playedSan,
          whyMoveFails: whyBlunderFails,
          whyBestWins,
          whyYouMissed,
          habitCue,
          refutationPvSan: refPvSan,
          refutationFirstUci: refFirstUci,
          arrowUci: refFirstUci,
          arrowColor: "var(--bad)"
        };
      }

      // 4. Other suboptimal move: check MultiPV match first
      if (matchTop) {
        const mvPv = Array.isArray(matchTop.pvSan) ? matchTop.pvSan : [];
        let oppReplySan = mvPv.length >= 2 ? mvPv[1] : "";
        let oppReplyUci = "";
        if (oppReplySan) {
          const oppAp = applySan(stAfter, oppReplySan);
          if (oppAp) {
            oppReplySan = moveToSan(stAfter, oppAp.move);
            oppReplyUci = oppAp.move.uci.toLowerCase();
          }
        }
        const bLabel = bestMate != null && bestMate !== 0 ? ((bestMate > 0 ? "+M" : "-M") + Math.abs(bestMate)) : (bestCp != null ? ((bestCp > 0 ? "+" : "") + (bestCp / 100).toFixed(2)) : "");
        const mMate = matchTop.mate != null ? Number(matchTop.mate) : null;
        const mCp = matchTop.cp != null ? Number(matchTop.cp) : null;
        const mLabel = mMate != null && mMate !== 0 ? ((mMate > 0 ? "+M" : "-M") + Math.abs(mMate)) : (mCp != null ? ((mCp > 0 ? "+" : "") + (mCp / 100).toFixed(2)) : "");
        const cpDrop = (bestCp != null && mCp != null) ? Math.max(0, Math.round(bestCp - mCp)) : 0;
        const walksIntoMate = mMate != null && mMate < 0;
        const isSlowerMate = bestMate != null && bestMate > 0 && mMate != null && mMate > bestMate;
        let lossTxt = "";
        if (bestMate != null && bestMate > 0 && walksIntoMate) {
          lossTxt = "gives up a forced mate in " + bestMate + " and walks into forced mate in " + Math.abs(mMate) + " (" + bLabel + " -> " + mLabel + ")";
        } else if (walksIntoMate) {
          lossTxt = "walks into forced mate in " + Math.abs(mMate) + (bLabel ? " (" + bLabel + " -> " + mLabel + ")" : "");
        } else if (isSlowerMate) {
          lossTxt = "is a slower mate (+M" + mMate + " vs +M" + bestMate + ")";
        } else if (bestMate != null && bestMate > 0 && !(mMate != null && mMate > 0)) {
          lossTxt = "gives up a forced mate in " + bestMate + " (" + bLabel + " -> " + mLabel + ")";
        } else {
          lossTxt = "loses " + cpDrop + " cp (" + bLabel + " -> " + mLabel + ")";
        }
        const replyPart = oppReplySan ? (" and allows " + oppReplySan + " (line: " + mvPv.slice(0, 5).join(" ") + ").") : ".";
        return {
          verdict: "suboptimal",
          cls: (walksIntoMate || cpDrop >= 300 || (bestMate != null && bestMate > 0 && !isSlowerMate)) ? "bad" : "warn",
          uci,
          san,
          title: isSlowerMate ? ("Slower mate (+M" + mMate + " vs +M" + bestMate + "): " + san) : ("Why " + san + " Missed the Best Move"),
          whyMoveFails: san + " " + lossTxt + replyPart,
          whyBestWins,
          whyYouMissed,
          habitCue,
          refutationPvSan: refPvSan,
          refutationFirstUci: refFirstUci,
          arrowUci: oppReplyUci,
          arrowColor: "var(--bad)"
        };
      }

      // 5. Not in topLines: live 2-ply tactical refutation scan on stAfter
      const oppMoves = legalMoves(stAfter);
      let mateMove = null;
      let bestCap = null;
      let bestCapGain = 0;
      let bestFork = null;
      let bestForkTargets = [];

      for (let i = 0; i < oppMoves.length; i++) {
        const omv = oppMoves[i];
        const afterOpp = applyRawMove(stAfter, omv);
        const myK = kingSq(afterOpp.board, userColor);
        const givesChk = myK >= 0 && isSquareAttacked(afterOpp.board, myK, oppColor);
        if (givesChk && legalMoves(afterOpp).length === 0) {
          mateMove = omv;
          break;
        }
        if (omv.capture) {
          const gain = staticExchangeGain(stAfter, omv);
          const bonus = (omv.to === mv.to ? 15 : 0);
          if (gain >= 100 && (gain + bonus) > bestCapGain) {
            bestCapGain = gain + bonus;
            bestCap = { mv: omv, gain };
          }
        }
        if (!bestFork) {
          const ft = detectForkTargets(afterOpp, omv, userColor);
          if (ft.length >= 2 && (givesChk || !isSquareAttacked(afterOpp.board, omv.to, userColor))) {
            bestFork = omv;
            bestForkTargets = ft;
          }
        }
      }

      if (mateMove) {
        const mSan = moveToSan(stAfter, mateMove);
        return {
          verdict: "suboptimal",
          cls: "bad",
          uci,
          san,
          title: "Why " + san + " Missed the Best Move",
          whyMoveFails: san + " walks straight into checkmate in 1 via " + mSan + ".",
          whyBestWins,
          whyYouMissed,
          habitCue,
          refutationPvSan: refPvSan,
          refutationFirstUci: refFirstUci,
          arrowUci: mateMove.uci.toLowerCase(),
          arrowColor: "var(--bad)"
        };
      }

      if (bestCap && bestCap.gain >= 100) {
        const cmv = bestCap.mv;
        const cSan = moveToSan(stAfter, cmv);
        const movedName = pieceName(stBefore.board[mv.from]);
        const landedName = mv.promo ? ("promoted " + pieceName(mv.promo)) : movedName;
        const vSq = idxToSq(cmv.to);
        const vName = cmv.epCapture ? "pawn" : pieceName(stAfter.board[cmv.to]);
        const pawnsTxt = (bestCap.gain / 100).toFixed(1).replace(/\.0$/, "");
        const pawnsUnit = pawnsTxt === "1" ? "pawn" : "pawns";
        let reason = "";
        if (cmv.to === mv.to) {
          reason = san + " puts your " + landedName + " on " + vSq + " where " + oppSide + " captures " + cSan + " (winning ~" + pawnsTxt + " " + pawnsUnit + " of material).";
        } else if (doesPieceAttackSq(stBefore.board, mv.from, cmv.to)) {
          reason = san + " moves your " + movedName + " away from defending your " + vName + " on " + vSq + ", allowing " + oppSide + " to play " + cSan + " (winning ~" + pawnsTxt + " " + pawnsUnit + ").";
        } else if (isSquareAttacked(stBefore.board, cmv.to, oppColor)) {
          reason = san + " leaves your " + vName + " on " + vSq + " hanging to " + cSan + " (losing ~" + pawnsTxt + " " + pawnsUnit + ").";
        } else {
          reason = san + " opens the line against your " + vName + " on " + vSq + ", letting " + oppSide + " capture " + cSan + " (winning ~" + pawnsTxt + " " + pawnsUnit + ").";
        }
        return {
          verdict: "suboptimal",
          cls: bestCap.gain >= 250 ? "bad" : "warn",
          uci,
          san,
          title: "Why " + san + " Missed the Best Move",
          whyMoveFails: reason,
          whyBestWins,
          whyYouMissed,
          habitCue,
          refutationPvSan: refPvSan,
          refutationFirstUci: refFirstUci,
          arrowUci: cmv.uci.toLowerCase(),
          arrowColor: "var(--bad)"
        };
      }

      if (bestFork) {
        const fSan = moveToSan(stAfter, bestFork);
        return {
          verdict: "suboptimal",
          cls: "bad",
          uci,
          san,
          title: "Why " + san + " Missed the Best Move",
          whyMoveFails: san + " allows " + oppSide + " to play " + fSan + ", forking your " + bestForkTargets.slice(0, 2).join(" and ") + ".",
          whyBestWins,
          whyYouMissed,
          habitCue,
          refutationPvSan: refPvSan,
          refutationFirstUci: refFirstUci,
          arrowUci: bestFork.uci.toLowerCase(),
          arrowColor: "var(--bad)"
        };
      }

      // 6. Concrete positional / tactical gap fallback
      const bestAp = bestUci ? applyUci(stBefore, bestUci) : null;
      const bestGivesChk = bestSan.includes("+") || bestSan.includes("#");
      const bestIsCap = !!(bestAp && bestAp.move.capture);
      const isQuiet = !mv.capture && !san.includes("+") && !san.includes("#");
      const th = String((drill && drill.theme) || "").toLowerCase();
      const ph = String((drill && drill.phase) || "").toLowerCase();
      const evB = Number((drill && drill.evalBeforeCp) || 0);
      let gapMsg = "";
      if ((bestMate != null && bestMate > 0) || th === "missed_mate") {
        gapMsg = san + " is too slow - it misses a forced checkmate sequence and gives " + oppSide + " a lifeline.";
      } else if (th === "allowed_mate") {
        gapMsg = san + " fails to neutralize " + oppSide + "'s mating threat against your king - scan forcing checks and king defense first.";
      } else if (isQuiet && (bestGivesChk || bestIsCap)) {
        gapMsg = san + " is a quiet move that hands " + oppSide + " a free tempo when a sharper forcing check or capture is on the board.";
      } else if (ph === "endgame" || th === "endgame_throw") {
        gapMsg = san + " allows " + oppSide + " unnecessary endgame counterplay instead of locking down the winning conversion.";
      } else if (evB >= 200) {
        gapMsg = san + " lets your winning advantage slip and gives " + oppSide + " room to fight back.";
      } else {
        gapMsg = san + " misses the sharpest concrete resource in this position and gives " + oppSide + " breathing room.";
      }

      return {
        verdict: "suboptimal",
        cls: "warn",
        uci,
        san,
        title: "Why " + san + " Missed the Best Move",
        whyMoveFails: gapMsg,
        whyBestWins,
        whyYouMissed,
        habitCue,
        refutationPvSan: refPvSan,
        refutationFirstUci: refFirstUci,
        arrowUci: "",
        arrowColor: ""
      };
    }

    return {
      sqToIdx, idxToSq, parseFen, toFen, legalMoves, applyRawMove, applyUci, applySan,
      moveToSan, classifyEndgame, isSquareAttacked, staticExchangeGain, diagnoseUserMove
    };
  })();

  window.__ChessCore = ChessCore;

  // =========================================================================
  // Helpers & Formatting
  // =========================================================================
  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtInt(n) {
    if (n == null || !isFinite(n)) return "-";
    return Math.round(Number(n)).toLocaleString("en-US");
  }

  function fmtNum(n, digits) {
    if (n == null || !isFinite(n)) return "-";
    return Number(n).toFixed(digits == null ? 1 : digits);
  }

  function fmtPct(n, digits) {
    if (n == null || !isFinite(n)) return "-";
    return Number(n).toFixed(digits == null ? 1 : digits) + "%";
  }

  function fmtSigned(n, digits) {
    if (n == null || !isFinite(n)) return "-";
    const v = Number(n);
    const s = v.toFixed(digits == null ? 1 : digits);
    return (v > 0 ? "+" : "") + s;
  }

  function fmtEvalCp(cp, mate) {
    if (mate != null && mate !== 0) return (mate > 0 ? "+M" : "-M") + Math.abs(mate);
    if (cp == null || !isFinite(cp)) return "-";
    const v = Number(cp) / 100;
    return (v > 0 ? "+" : "") + v.toFixed(2);
  }

  function fmtClock(sec) {
    if (sec == null || !isFinite(sec)) return "-";
    const s = Math.max(0, Math.round(Number(sec)));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return m + ":" + (r < 10 ? "0" : "") + r;
  }

  function fmtSastDateTime(ts) {
    if (!ts) return "-";
    const ms = typeof ts === "number" ? (ts > 1e12 ? ts : ts * 1000) : Date.parse(ts);
    if (!isFinite(ms)) return String(ts);
    const d = new Date(ms + 2 * 3600 * 1000);
    const pad = x => (x < 10 ? "0" : "") + x;
    return d.getUTCFullYear() + "-" + pad(d.getUTCMonth() + 1) + "-" + pad(d.getUTCDate()) +
      " " + pad(d.getUTCHours()) + ":" + pad(d.getUTCMinutes());
  }

  function parseTimeMs(val) {
    if (val == null || val === "") return 0;
    if (typeof val === "number") return isFinite(val) ? (val > 1e12 ? val : val * 1000) : 0;
    const ms = Date.parse(String(val));
    return isFinite(ms) ? ms : 0;
  }

  function fmtRelativeTime(ts) {
    const ms = parseTimeMs(ts);
    if (!ms) return "never";
    const diffSec = Math.max(0, Math.round((Date.now() - ms) / 1000));
    if (diffSec < 60) return "just now";
    const diffMin = Math.floor(diffSec / 60);
    if (diffMin < 60) return diffMin + "m ago";
    const diffHr = Math.floor(diffMin / 60);
    if (diffHr < 24) return diffHr + "h ago";
    return Math.floor(diffHr / 24) + "d ago";
  }

  function resolvePlayedMate(drill) {
    if (!drill) return null;
    if (drill.mateAfter != null && Number(drill.mateAfter) !== 0) return Number(drill.mateAfter);
    const note = String(drill.coachingNote || "");
    const m = /->\s*([+-])M(\d+)/.exec(note);
    if (m) {
      const n = parseInt(m[2], 10);
      if (isFinite(n) && n > 0) return m[1] === "-" ? -n : n;
    }
    return null;
  }

  function computeExpectedElo(analysis, drillProgress, liveProfile) {
    const roadmap = (analysis && analysis.gmRoadmap) || {};
    const stage0 = Array.isArray(roadmap.stages) && roadmap.stages.length ? roadmap.stages[0] : null;
    const profBlitz = analysis && analysis.profile && analysis.profile.perfs && analysis.profile.perfs.blitz
      ? Number(analysis.profile.perfs.blitz.rating) : 0;
    const liveBlitz = liveProfile && Number(liveProfile.blitzRating) > 0 ? Number(liveProfile.blitzRating) : 0;
    const stageFrom = stage0 && Number(stage0.fromRating) > 0 ? Number(stage0.fromRating) : 0;
    const currentElo = Math.round(liveBlitz || profBlitz || stageFrom || 1500);
    const stageTo = stage0 && Number(stage0.toRating) > 0 ? Number(stage0.toRating) : (currentElo + 200);
    const targetElo = Math.max(currentElo, Math.round(stageTo));

    const allDrills = (analysis && Array.isArray(analysis.drills)) ? analysis.drills : [];
    const allLeaks = (analysis && analysis.slices && analysis.slices.all && Array.isArray(analysis.slices.all.eloLeaks))
      ? analysis.slices.all.eloLeaks : [];
    const leakByKey = {};
    allLeaks.forEach(lk => { if (lk && lk.key) leakByKey[lk.key] = lk; });

    const prog = drillProgress || {};
    const buckets = TRAINABLE_LEAK_KEYS.map(k => {
      const lk = leakByKey[k] || {};
      const cost = Math.max(0, Number(lk.estimatedEloCost) || 0);
      const bucketDrills = allDrills.filter(d => drillJumpLeaks(d).includes(k));
      let weightedSum = 0;
      let solvedInBucket = 0;
      let masteredInBucket = 0;
      for (let i = 0; i < bucketDrills.length; i++) {
        const p = prog[bucketDrills[i].id];
        if (p && p.status === "solved") {
          solvedInBucket += 1;
          const stNum = Number(p.streak) || 0;
          if (stNum >= 2) {
            weightedSum += 1.0;
            masteredInBucket += 1;
          } else {
            weightedSum += 0.75;
          }
        }
      }
      const earnedRaw = bucketDrills.length ? (cost * (weightedSum / bucketDrills.length)) : 0;
      return {
        key: k,
        label: LEAK_ELO_PILL_LABELS[k] || lk.label || k,
        fullLabel: lk.label || LEAK_ELO_PILL_LABELS[k] || k,
        cost,
        earnedRaw,
        earned: earnedRaw,
        maxScaled: cost,
        drillsTotal: bucketDrills.length,
        solvedCount: solvedInBucket,
        masteredCount: masteredInBucket,
        masteryPct: bucketDrills.length ? Math.round((weightedSum / bucketDrills.length) * 100) : 0
      };
    });

    const totalPool = buckets.reduce((acc, b) => acc + b.cost, 0);
    const rawGain = buckets.reduce((acc, b) => acc + b.earnedRaw, 0);
    const maxGain = Math.max(0, targetElo - currentElo);
    const scale = (totalPool > maxGain && totalPool > 0) ? (maxGain / totalPool) : 1;
    buckets.forEach(b => {
      b.earned = b.earnedRaw * scale;
      b.maxScaled = b.cost * scale;
    });

    const gainedExact = Math.max(0, Math.min(maxGain, rawGain * scale));
    const gainedElo = Math.round(gainedExact);
    const expectedExact = currentElo + gainedExact;
    const expectedElo = Math.round(expectedExact);
    const progressPct = maxGain > 0 ? Math.max(0, Math.min(100, (gainedExact / maxGain) * 100)) : 0;

    let solvedCount = 0;
    for (let i = 0; i < allDrills.length; i++) {
      const p = prog[allDrills[i].id];
      if (p && p.status === "solved") solvedCount += 1;
    }

    return {
      currentElo,
      targetElo,
      maxGain,
      totalPool,
      rawGain,
      gainedExact,
      gainedElo,
      expectedExact,
      expectedElo,
      progressPct,
      solvedCount,
      totalDrills: allDrills.length,
      buckets
    };
  }

  window.__computeExpectedElo = computeExpectedElo;

  function renderExpectedEloSparkline(snapshots, currentElo, targetElo) {
    if (!Array.isArray(snapshots) || snapshots.length < 2) return "";
    const pts = snapshots.slice(-30);
    const W = 168, H = 42, padL = 4, padR = 4, padT = 5, padB = 5;
    const vals = pts.map(s => Number(s.expectedExact != null ? s.expectedExact : s.expectedElo) || currentElo);
    const baseVals = pts.map(s => Number(s.currentElo) || currentElo);
    let minV = Math.min(currentElo, ...vals, ...baseVals);
    let maxV = Math.max(currentElo + 5, ...vals, ...baseVals);
    if (maxV - minV < 10) maxV = minV + 10;
    const span = maxV - minV;
    const xOf = i => padL + (i / Math.max(1, pts.length - 1)) * (W - padL - padR);
    const yOf = v => padT + (1 - (v - minV) / span) * (H - padT - padB);

    const baseY = yOf(currentElo);
    const linePts = vals.map((v, i) => xOf(i).toFixed(1) + "," + yOf(v).toFixed(1)).join(" ");
    const lastX = xOf(vals.length - 1);
    const lastY = yOf(vals[vals.length - 1]);
    return '<div class="elo-spark-wrap" title="Training Elo trajectory (dashed: current Lichess Elo, green: expected new Elo)">' +
      '<span class="elo-spark-title">Training Elo Trajectory (' + pts.length + " pts)</span>" +
      '<svg class="elo-spark-svg" id="eloSparklineSvg" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Training Elo trajectory sparkline">' +
        '<line x1="' + padL + '" y1="' + baseY.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + baseY.toFixed(1) + '" stroke="var(--neutral)" stroke-width="1.2" stroke-dasharray="3,2"/>' +
        '<polyline fill="none" stroke="var(--ok)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="' + linePts + '"/>' +
        '<circle cx="' + lastX.toFixed(1) + '" cy="' + lastY.toFixed(1) + '" r="3" fill="var(--ok)" stroke="var(--panel)" stroke-width="1"/>' +
      "</svg></div>";
  }

  function renderExpectedEloSummaryStrip(proj) {
    if (!proj) return "";
    const gainTxt = proj.gainedExact >= 0.05 ? ("+" + fmtNum(proj.gainedExact, 1) + " Elo") : "+0 Elo";
    return '<section class="panel elo-summary-strip">' +
      '<div class="elo-kpis">' +
        '<div class="elo-kpi-box"><span class="elo-kpi-lbl">Current Lichess Elo</span><span class="elo-kpi-val">' + fmtInt(proj.currentElo) + "</span></div>" +
        '<div class="elo-kpi-box"><span class="elo-kpi-lbl">Expected New Elo (training)</span><span class="elo-kpi-val ok">' + fmtInt(proj.expectedElo) +
          ' <span class="elo-gain-pill' + (proj.gainedExact < 0.05 ? " flat" : "") + '">' + esc(gainTxt) + "</span></span></div>" +
        '<div class="elo-kpi-box"><span class="elo-kpi-lbl">Next Jump Target</span><span class="elo-kpi-val">' + fmtInt(proj.targetElo) + "</span></div>" +
      "</div>" +
      '<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">' +
        '<span class="muted mono" style="font-size:12px;">' + fmtInt(proj.solvedCount) + "/" + fmtInt(proj.totalDrills) + " drills solved (" + fmtPct(proj.progressPct, 0) + " of jump)</span>" +
        '<button type="button" class="btn sm primary" data-jump-tab="trainer">Train Next Elo Jump &rarr;</button>' +
      "</div>" +
    "</section>";
  }

  function cpToWinPct(cp) {
    const c = Math.max(-1200, Math.min(1200, Number(cp) || 0));
    return 50 + 50 * (2 / (1 + Math.exp(-0.00368208 * c)) - 1);
  }

  function wdlBarHtml(w, d, l) {
    const t = Math.max(1, (w || 0) + (d || 0) + (l || 0));
    const wp = ((w || 0) / t) * 100;
    const dp = ((d || 0) / t) * 100;
    const lp = ((l || 0) / t) * 100;
    return '<div class="wdl-bar" title="W ' + (w || 0) + ' / D ' + (d || 0) + ' / L ' + (l || 0) + '">' +
      '<div class="wdl-w" style="width:' + wp.toFixed(1) + '%"></div>' +
      '<div class="wdl-d" style="width:' + dp.toFixed(1) + '%"></div>' +
      '<div class="wdl-l" style="width:' + lp.toFixed(1) + '%"></div>' +
      "</div>";
  }

  function readStorage(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch (e) {
      return fallback;
    }
  }

  function writeStorage(key, val) {
    try { localStorage.setItem(key, JSON.stringify(val)); } catch (e) { /* ignore */ }
  }

  // =========================================================================
  // Application State & URL Sync
  // =========================================================================
  function parseQuery() {
    const q = new URLSearchParams(location.search);
    const tab = TAB_DEFS.some(t => t.key === q.get("tab")) ? q.get("tab") : "trainer";
    const slice = SLICE_DEFS.some(s => s.key === q.get("slice")) ? q.get("slice") : "all";
    const focusRaw = q.get("focus") || "next_jump";
    const focus = FOCUS_DEFS.some(f => f.key === focusRaw) ? focusRaw : "next_jump";
    const psRaw = parseInt(q.get("pageSize") || q.get("size") || "10", 10);
    const pageSize = PAGE_SIZES.includes(psRaw) ? psRaw : 10;
    const page = Math.max(1, parseInt(q.get("page") || "1", 10) || 1);
    return {
      user: (q.get("user") || CFG.defaultUser || "marvijochess").trim(),
      liveMode: q.get("mode") === "live",
      tab,
      slice,
      focus,
      page,
      pageSize,
      theme: q.get("theme") || "all",
      openSide: q.get("openSide") === "black" ? "black" : "white"
    };
  }

  const initQ = parseQuery();
  const state = {
    user: initQ.user,
    mode: initQ.liveMode ? "live" : "static",
    openPanels: { elo: false, filters: false },
    loading: true,
    initialized: false,
    progressText: "",
    progressPct: 0,
    error: null,
    analysis: null,
    gamesData: null,
    gamesObjects: [],
    slice: initQ.slice,
    tab: initQ.tab,
    ratingSeries: { Blitz: true, Bullet: true, Rapid: true },
    // Next Elo Jump trainer
    drillFocus: initQ.focus,
    drillFilters: { theme: initQ.theme, color: "both", phase: "all", status: "all" },
    drillPage: initQ.tab === "trainer" ? initQ.page : 1,
    drillPageSize: initQ.tab === "trainer" ? initQ.pageSize : 10,
    activeDrillId: null,
    drillFlipped: false,
    drillSelectedSq: -1,
    drillPendingPromo: null,
    drillAttempt: null,
    drillMissCount: 0,
    drillRevealed: false,
    drillHint: false,
    drillPvView: null, // { kind: 'pv'|'refutation', lineIdx, stepIdx, fen, lastFrom, lastTo }
    // Openings
    openSide: initQ.openSide,
    openSearch: "",
    openSort: "games",
    openPage: initQ.tab === "openings" ? initQ.page : 1,
    openPageSize: initQ.tab === "openings" ? initQ.pageSize : 10,
    treePath: [], // array of SAN/move strings
    // Roadmap
    roadmapStage: 0,
    // All games
    gameFilters: { search: "", res: "all", perf: "all", color: "all", term: "all", sort: "newest" },
    gamesPage: initQ.tab === "games" ? initQ.page : 1,
    gamesPageSize: initQ.tab === "games" ? initQ.pageSize : 10,
    // Backend DB & polite periodic Lichess sync
    liveProfile: null,
    dbSynced: false,
    syncInFlight: false,
    syncStatusMsg: "",
    syncStatusTone: "",
    lastSyncedAt: null,
    syncCooldownUntilMs: 0
  };

  let activeAbort = null;

  function syncUrl() {
    const q = new URLSearchParams();
    if (state.user && state.user.toLowerCase() !== (CFG.defaultUser || "marvijochess").toLowerCase()) {
      q.set("user", state.user);
    }
    if (state.mode === "live") q.set("mode", "live");
    if (state.tab !== "trainer") q.set("tab", state.tab);
    if (state.slice !== "all") q.set("slice", state.slice);
    let page = 1, pageSize = 10;
    if (state.tab === "trainer") {
      page = state.drillPage; pageSize = state.drillPageSize;
      if (state.drillFocus !== "next_jump") q.set("focus", state.drillFocus);
      if (state.drillFilters.theme !== "all") q.set("theme", state.drillFilters.theme);
    } else if (state.tab === "openings") {
      page = state.openPage; pageSize = state.openPageSize;
      if (state.openSide !== "white") q.set("openSide", state.openSide);
    } else if (state.tab === "games") {
      page = state.gamesPage; pageSize = state.gamesPageSize;
    }
    if (page > 1) q.set("page", String(page));
    if (pageSize !== 10) q.set("pageSize", String(pageSize));
    const qs = q.toString();
    const target = location.pathname + (qs ? "?" + qs : "");
    try { history.replaceState(null, "", target); } catch (e) { /* ignore */ }
  }

  function drillStoreKey() {
    return "lichessLearningDrills:" + (state.user || "default").toLowerCase();
  }
  function sessionStoreKey() {
    return "lichessLearningSession:" + (state.user || "default").toLowerCase();
  }
  function habitStoreKey() {
    return "lichessLearningHabits:" + (state.user || "default").toLowerCase();
  }
  function snapshotStoreKey() {
    return "lichessLearningEloSnapshots:" + (state.user || "default").toLowerCase();
  }
  function syncMetaStoreKey() {
    return "lichessLearningSyncMeta:" + (state.user || "default").toLowerCase();
  }
  function getDrillProgress() { return readStorage(drillStoreKey(), {}); }
  function saveDrillProgress(map) { writeStorage(drillStoreKey(), map); }
  function getEloSnapshots() {
    const raw = readStorage(snapshotStoreKey(), []);
    return Array.isArray(raw) ? raw : [];
  }
  function saveEloSnapshots(arr) {
    const clean = Array.isArray(arr) ? arr.slice(-120) : [];
    writeStorage(snapshotStoreKey(), clean);
  }
  function recordEloSnapshot(proj, force) {
    if (!proj) return;
    const list = getEloSnapshots();
    const now = Date.now();
    const expExact = Math.round(proj.expectedExact * 10) / 10;
    const gainExact = Math.round(proj.gainedExact * 10) / 10;
    const last = list.length ? list[list.length - 1] : null;
    if (!force && last &&
        Number(last.expectedExact) === expExact &&
        Number(last.currentElo) === proj.currentElo &&
        Number(last.solvedCount) === proj.solvedCount &&
        (now - parseTimeMs(last.ts)) < 5 * 60 * 1000) {
      return;
    }
    list.push({
      ts: now,
      currentElo: proj.currentElo,
      expectedElo: proj.expectedElo,
      expectedExact: expExact,
      eloGain: gainExact,
      solvedCount: proj.solvedCount
    });
    saveEloSnapshots(list);
  }
  function mergeEloSnapshots(localArr, remoteArr) {
    const all = [].concat(Array.isArray(localArr) ? localArr : [], Array.isArray(remoteArr) ? remoteArr : []);
    const seen = new Map();
    for (let i = 0; i < all.length; i++) {
      const s = all[i];
      if (!s) continue;
      const tsMs = parseTimeMs(s.ts || s.createdAt || s.recordedAt);
      if (!tsMs) continue;
      const key = Math.floor(tsMs / 1000) + ":" + Math.round(Number(s.expectedElo) || 0) + ":" + (Number(s.solvedCount) || 0);
      if (!seen.has(key)) {
        seen.set(key, {
          ts: tsMs,
          currentElo: Number(s.currentElo) || 0,
          expectedElo: Number(s.expectedElo) || 0,
          expectedExact: s.expectedExact != null ? Number(s.expectedExact) : (Number(s.expectedElo) || 0),
          eloGain: s.eloGain != null ? Number(s.eloGain) : 0,
          solvedCount: Number(s.solvedCount) || 0
        });
      }
    }
    return Array.from(seen.values()).sort((a, b) => a.ts - b.ts).slice(-120);
  }
  function getSyncMeta() { return readStorage(syncMetaStoreKey(), {}); }
  function saveSyncMeta(meta) { writeStorage(syncMetaStoreKey(), meta || {}); }
  function hydrateLocalSyncMeta() {
    const m = getSyncMeta();
    state.liveProfile = m && m.liveProfile ? m.liveProfile : null;
    state.lastSyncedAt = (m && m.lastSyncedAt) || null;
    state.syncCooldownUntilMs = (m && Number(m.cooldownUntilMs)) || 0;
  }
  function seedInitialEloSnapshot() {
    if (!state.analysis) return;
    const list = getEloSnapshots();
    if (!list.length) {
      const proj = computeExpectedElo(state.analysis, getDrillProgress(), state.liveProfile);
      recordEloSnapshot(proj, true);
    }
  }
  function getSessionStats() {
    const raw = readStorage(sessionStoreKey(), null);
    return {
      solved: raw && isFinite(raw.solved) ? Number(raw.solved) : 0,
      missedBest: raw && isFinite(raw.missedBest) ? Number(raw.missedBest) : 0,
      repeatedBlunders: raw && isFinite(raw.repeatedBlunders) ? Number(raw.repeatedBlunders) : 0
    };
  }
  function saveSessionStats(s) { writeStorage(sessionStoreKey(), s); }
  function recordSessionEvent(verdict) {
    const s = getSessionStats();
    if (verdict === "gm" || verdict === "strong") s.solved += 1;
    else if (verdict === "blunder") s.repeatedBlunders += 1;
    else if (verdict === "suboptimal") s.missedBest += 1;
    saveSessionStats(s);
  }
  function getHabitProgress() { return readStorage(habitStoreKey(), {}); }
  function saveHabitProgress(map) { writeStorage(habitStoreKey(), map); }

  function recordDrillResult(drillId, solved) {
    const map = getDrillProgress();
    const cur = map[drillId] || { attempts: 0, streak: 0 };
    cur.attempts += 1;
    cur.lastAttemptAt = Date.now();
    if (solved) {
      cur.status = "solved";
      cur.streak = (cur.streak || 0) + 1;
      const days = Math.min(30, Math.pow(2, cur.streak - 1));
      cur.nextReviewAt = Date.now() + days * 86400 * 1000;
    } else {
      cur.status = "review";
      cur.streak = 0;
      cur.nextReviewAt = Date.now();
    }
    map[drillId] = cur;
    saveDrillProgress(map);
    return cur;
  }

  // =========================================================================
  // Backend DB Sync & Polite Periodic Lichess Sync (only when API_BASE set)
  // =========================================================================
  async function fetchWithTimeout(url, opts, timeoutMs) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs || 8000);
    try {
      const merged = Object.assign({}, opts || {}, { signal: ctrl.signal });
      return await fetch(url, merged);
    } finally {
      clearTimeout(timer);
    }
  }

  function mergeDrillProgressMaps(localMap, remoteRaw) {
    const merged = Object.assign({}, localMap || {});
    const entries = [];
    if (Array.isArray(remoteRaw)) {
      remoteRaw.forEach(item => { if (item && item.drillId) entries.push([item.drillId, item]); });
    } else if (remoteRaw && typeof remoteRaw === "object") {
      Object.keys(remoteRaw).forEach(k => { if (remoteRaw[k]) entries.push([k, remoteRaw[k]]); });
    }
    for (let i = 0; i < entries.length; i++) {
      const id = entries[i][0];
      const rem = entries[i][1];
      const loc = merged[id];
      const remTs = parseTimeMs(rem.lastAttemptAt);
      const locTs = loc ? parseTimeMs(loc.lastAttemptAt) : 0;
      if (!loc || remTs >= locTs) {
        merged[id] = {
          status: rem.status || (loc && loc.status) || "review",
          attempts: Number(rem.attempts) || (loc && loc.attempts) || 1,
          streak: Number(rem.streak) || 0,
          lastAttemptAt: remTs || locTs || Date.now(),
          nextReviewAt: parseTimeMs(rem.nextReviewAt) || (loc && loc.nextReviewAt) || Date.now()
        };
      }
    }
    return merged;
  }

  async function loadBackendState(username) {
    if (!API_BASE || !username) return;
    const reqUser = username;
    try {
      const url = API_BASE + "/state?user=" + encodeURIComponent(reqUser);
      const res = await fetchWithTimeout(url, { method: "GET", headers: { Accept: "application/json" } }, 8000);
      if (!res.ok) return;
      const data = await res.json();
      if (!data || state.user.toLowerCase() !== reqUser.toLowerCase()) return;

      if (data.drillProgress) {
        const merged = mergeDrillProgressMaps(getDrillProgress(), data.drillProgress);
        saveDrillProgress(merged);
      }
      if (Array.isArray(data.eloSnapshots) && data.eloSnapshots.length) {
        saveEloSnapshots(mergeEloSnapshots(getEloSnapshots(), data.eloSnapshots));
      }
      const meta = getSyncMeta();
      if (data.profile && typeof data.profile === "object") {
        state.liveProfile = Object.assign({}, state.liveProfile || {}, data.profile);
        meta.liveProfile = state.liveProfile;
      }
      const syncedTs = (data.profile && data.profile.lastSyncedAt) || data.lastSyncedAt || null;
      if (syncedTs) {
        state.lastSyncedAt = syncedTs;
        meta.lastSyncedAt = syncedTs;
      }
      const serverCooldown = Math.max(
        parseTimeMs(data.nextAllowedAt),
        parseTimeMs(data.cooldownUntilMs),
        parseTimeMs(data.profile && data.profile.cooldownUntilMs),
        parseTimeMs(data.profile && data.profile.nextAllowedAutoMs)
      );
      if (serverCooldown > Date.now()) {
        state.syncCooldownUntilMs = serverCooldown;
        meta.cooldownUntilMs = serverCooldown;
      }
      saveSyncMeta(meta);
      if (data.dbEnabled === false) {
        state.dbSynced = false;
      } else if (data.ok !== false && data.dbEnabled !== false) {
        state.dbSynced = true;
      }
      seedInitialEloSnapshot();
      renderAll();
      if (data.dbEnabled !== false) {
        maybeTriggerAutoSync();
      }
    } catch (e) {
      // Offline or backend unavailable: gracefully keep localStorage state
    }
  }

  function postDrillAttemptToBackend(drill, mv, diag, curProg, proj) {
    if (!API_BASE || !drill || !mv || !diag) return;
    const payload = {
      user: state.user,
      drillId: drill.id,
      playedUci: mv.uci,
      playedSan: diag.san,
      verdict: diag.verdict,
      missReason: (diag.verdict === "gm" || diag.verdict === "strong") ? "" : (diag.whyMoveFails || ""),
      status: curProg ? curProg.status : "review",
      attempts: curProg ? curProg.attempts : 1,
      streak: curProg ? curProg.streak : 0,
      nextReviewAt: curProg ? curProg.nextReviewAt : Date.now(),
      currentElo: proj ? proj.currentElo : 0,
      expectedElo: proj ? proj.expectedElo : 0,
      eloGain: proj ? Math.round(proj.gainedExact * 10) / 10 : 0,
      solvedCount: proj ? proj.solvedCount : 0,
      totalDrills: proj ? proj.totalDrills : 0,
      leakBreakdown: proj ? proj.buckets.map(b => ({
        key: b.key,
        earned: Math.round(b.earned * 10) / 10,
        cost: b.cost,
        solved: b.solvedCount,
        total: b.drillsTotal
      })) : []
    };
    fetchWithTimeout(API_BASE + "/attempt", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(payload)
    }, 8000).then(async res => {
      if (!res || !res.ok) return;
      let data = null;
      try { data = await res.json(); } catch (e) { data = null; }
      if (data && data.dbEnabled === false) {
        if (state.dbSynced) {
          state.dbSynced = false;
          renderChrome();
        }
      } else if (data && data.ok !== false && data.dbEnabled !== false && !state.dbSynced) {
        state.dbSynced = true;
        renderChrome();
      }
    }).catch(() => { /* silent offline fallback */ });
  }

  function maybeTriggerAutoSync() {
    if (!API_BASE || state.syncInFlight || document.hidden) return;
    const now = Date.now();
    const meta = getSyncMeta();
    const cd = Math.max(Number(meta.cooldownUntilMs) || 0, state.syncCooldownUntilMs || 0);
    if (cd > now) return;
    const lastCheck = Math.max(
      parseTimeMs(meta.lastAutoSyncAt),
      parseTimeMs(meta.lastSyncedAt),
      parseTimeMs(state.lastSyncedAt)
    );
    if (lastCheck > 0 && (now - lastCheck) < AUTO_SYNC_COOLDOWN_MS) return;
    triggerLichessSync(true);
  }

  async function triggerLichessSync(isAuto) {
    if (!API_BASE || state.syncInFlight) return;
    const reqUser = state.user;
    state.syncInFlight = true;
    if (!isAuto) {
      state.syncStatusMsg = "Checking Lichess...";
      state.syncStatusTone = "muted";
      renderChrome();
    }
    try {
      const res = await fetchWithTimeout(API_BASE + "/sync", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ user: reqUser, auto: !!isAuto, source: isAuto ? "auto" : "manual" })
      }, 15000);
      let data = null;
      try { data = await res.json(); } catch (e) { data = null; }
      if (state.user.toLowerCase() !== reqUser.toLowerCase()) return;

      const meta = getSyncMeta();
      const nowMs = Date.now();
      if (data && data.dbEnabled === false) {
        state.dbSynced = false;
        if (!isAuto) {
          state.syncStatusMsg = "Local mode (DB sync unavailable)";
          state.syncStatusTone = "muted";
        }
      } else if (data && data.skipped) {
        const rawNext = parseTimeMs(data.nextAllowedAt != null ? data.nextAllowedAt : data.cooldownUntilMs);
        if (rawNext > nowMs) {
          state.syncCooldownUntilMs = rawNext;
          meta.cooldownUntilMs = rawNext;
        }
        if (data.profile && typeof data.profile === "object") {
          state.liveProfile = Object.assign({}, state.liveProfile || {}, data.profile);
          meta.liveProfile = state.liveProfile;
          if (data.profile.lastSyncedAt) {
            state.lastSyncedAt = data.profile.lastSyncedAt;
            meta.lastSyncedAt = data.profile.lastSyncedAt;
          }
        }
        if (isAuto) meta.lastAutoSyncAt = nowMs;
        saveSyncMeta(meta);
        state.dbSynced = data.dbEnabled !== false;
        if (!isAuto) {
          const isRateLimit = data.reason === "rate_limited" || data.reason === "rate_limit_backoff";
          const mins = rawNext > nowMs ? Math.max(1, Math.ceil((rawNext - nowMs) / 60000)) : null;
          if (isRateLimit) {
            state.syncStatusMsg = mins != null
              ? ("Lichess rate limit active - next check in " + mins + "m")
              : "Lichess rate limit active - retry shortly";
            state.syncStatusTone = "warn";
          } else {
            state.syncStatusMsg = mins != null
              ? ("Already synced recently - next check in " + mins + "m")
              : "Already synced recently";
            state.syncStatusTone = "muted";
          }
        }
        if (data.profile && typeof data.profile === "object") renderAll();
      } else if (!res.ok || !data || !data.ok) {
        if (!isAuto) {
          state.syncStatusMsg = "Lichess sync temporarily unavailable - retry later";
          state.syncStatusTone = "warn";
        }
      } else {
        state.dbSynced = true;
        const syncedAt = (data.profile && data.profile.lastSyncedAt) || data.lastSyncedAt || new Date().toISOString();
        state.lastSyncedAt = syncedAt;
        meta.lastSyncedAt = nowMs;
        meta.cooldownUntilMs = 0;
        state.syncCooldownUntilMs = 0;
        if (isAuto) meta.lastAutoSyncAt = nowMs;
        if (data.profile && typeof data.profile === "object") {
          state.liveProfile = Object.assign({}, state.liveProfile || {}, data.profile);
          meta.liveProfile = state.liveProfile;
        }
        saveSyncMeta(meta);
        if (!isAuto) {
          const newGames = Number(data.newGamesCount != null ? data.newGamesCount : (data.newGames || 0));
          const added = isFinite(newGames) && newGames > 0 ? newGames : 0;
          state.syncStatusMsg = added > 0 ? ("Synced " + added + " new game" + (added === 1 ? "" : "s")) : "Up to date with Lichess";
          state.syncStatusTone = "ok";
        }
        renderAll();
      }
    } catch (e) {
      if (!isAuto) {
        state.syncStatusMsg = "Lichess sync temporarily unavailable - retry later";
        state.syncStatusTone = "warn";
      }
    } finally {
      state.syncInFlight = false;
      renderChrome();
    }
  }

  // =========================================================================
  // Games Normalization
  // =========================================================================
  function hydrateGames(gamesData) {
    if (!gamesData || !Array.isArray(gamesData.rows)) return [];
    const cols = Array.isArray(gamesData.columns)
      ? gamesData.columns
      : ["id","ts","perf","color","res","term","myR","oppR","opp","eco","opening","plies","acc","acpl","bl","mi","in","maxAdv","minAdv","evalM12"];
    const idx = {};
    cols.forEach((c, i) => { idx[c] = i; });
    return gamesData.rows.map(r => {
      const rawRes = String(r[idx.res] || "").toLowerCase();
      const normRes = (rawRes === "w" || rawRes === "win") ? "win" : (rawRes === "l" || rawRes === "loss") ? "loss" : "draw";
      return {
        id: r[idx.id],
        ts: r[idx.ts],
        perf: String(r[idx.perf] || "").toLowerCase(),
        color: String(r[idx.color] || "").toLowerCase(),
        res: normRes,
        term: String(r[idx.term] || "").toLowerCase(),
        myR: r[idx.myR],
        oppR: r[idx.oppR],
        opp: r[idx.opp] || "Unknown",
        eco: r[idx.eco] || "",
        opening: r[idx.opening] || "Unknown",
        plies: r[idx.plies] || 0,
        acc: r[idx.acc],
        acpl: r[idx.acpl],
        bl: r[idx.bl] || 0,
        mi: r[idx.mi] || 0,
        inacc: r[idx["in"]] || 0,
        maxAdv: r[idx.maxAdv],
        minAdv: r[idx.minAdv],
        evalM12: r[idx.evalM12]
      };
    });
  }

  // =========================================================================
  // Data Loading: Pre-Analyzed Static JSON
  // =========================================================================
  async function loadStaticUser(username) {
    if (activeAbort) activeAbort.abort();
    activeAbort = new AbortController();
    const sig = activeAbort.signal;
    state.user = username;
    state.mode = "static";
    state.loading = true;
    state.error = null;
    state.progressText = "Loading Stockfish 19 career analysis for " + username + "...";
    state.progressPct = 20;
    syncUrl();
    renderAll();

    const base = (CFG.dataBase || ".").replace(/\/+$/, "");
    const u = encodeURIComponent(username.toLowerCase());
    const aUrl = base + "/" + u + "-analysis.json";
    const gUrl = base + "/" + u + "-games.json";

    try {
      const [aRes, gRes] = await Promise.all([
        fetch(aUrl, { signal: sig }),
        fetch(gUrl, { signal: sig }).catch(() => null)
      ]);
      if (!aRes.ok) {
        throw new Error("Pre-analyzed dataset not found at " + aUrl + " (HTTP " + aRes.status + ").");
      }
      state.progressPct = 70;
      const analysis = await aRes.json();
      let gamesData = { columns: [], rows: [] };
      if (gRes && gRes.ok) {
        try { gamesData = await gRes.json(); } catch (e) { /* optional */ }
      }
      state.analysis = analysis;
      state.gamesData = gamesData;
      state.gamesObjects = hydrateGames(gamesData);
      state.activeDrillId = null;
      state.drillAttempt = null;
      state.drillMissCount = 0;
      state.drillRevealed = false;
      state.drillPvView = null;
      state.treePath = [];
      state.dbSynced = false;
      state.syncStatusMsg = "";
      hydrateLocalSyncMeta();
      seedInitialEloSnapshot();
      state.loading = false;
      state.initialized = true;
      state.progressPct = 100;
      renderAll();
      if (API_BASE) loadBackendState(state.user);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      state.loading = false;
      state.initialized = true;
      state.analysis = null;
      state.gamesData = null;
      state.gamesObjects = [];
      state.error = String(err && err.message ? err.message : err);
      renderAll();
    }
  }

  // =========================================================================
  // Live Any-User Mode (Direct Lichess API + In-Browser Analytics)
  // =========================================================================
  async function loadLiveLichessUser(username, maxGames) {
    if (!username) return;
    if (activeAbort) activeAbort.abort();
    activeAbort = new AbortController();
    const sig = activeAbort.signal;

    state.user = username;
    state.mode = "live";
    state.loading = true;
    state.error = null;
    state.progressText = "Fetching Lichess profile for " + username + "...";
    state.progressPct = 8;
    syncUrl();
    renderAll();

    try {
      const uEnc = encodeURIComponent(username);
      const profRes = await fetch("https://lichess.org/api/user/" + uEnc, { signal: sig });
      if (profRes.status === 404) throw new Error('Lichess user "' + username + '" was not found.');
      if (profRes.status === 429) throw new Error("Lichess API rate limit reached (HTTP 429). Wait 60 seconds and retry.");
      if (!profRes.ok) throw new Error("Lichess profile fetch failed (HTTP " + profRes.status + ").");
      const profileRaw = await profRes.json();

      state.progressText = "Fetching rating history for " + profileRaw.username + "...";
      state.progressPct = 18;
      renderMainOnly();

      const rhRes = await fetch("https://lichess.org/api/user/" + uEnc + "/rating-history", { signal: sig });
      const rhRaw = rhRes.ok ? await rhRes.json() : [];

      const capNum = parseInt(maxGames, 10) || 0;
      const gParams = "clocks=true&evals=true&opening=true&moves=true&perfType=blitz,bullet,rapid" + (capNum > 0 ? "&max=" + capNum : "");
      state.progressText = "Streaming games from Lichess API" + (capNum ? " (up to " + capNum + ")" : "") + "...";
      state.progressPct = 28;
      renderMainOnly();

      const gRes = await fetch("https://lichess.org/api/games/user/" + uEnc + "?" + gParams, {
        headers: { Accept: "application/x-ndjson" },
        signal: sig
      });
      if (gRes.status === 429) throw new Error("Lichess games stream rate limited (HTTP 429). Wait 60 seconds and retry.");
      if (!gRes.ok) throw new Error("Lichess games fetch failed (HTTP " + gRes.status + ").");

      const games = [];
      const reader = gRes.body && gRes.body.getReader ? gRes.body.getReader() : null;
      if (reader) {
        const dec = new TextDecoder();
        let buf = "";
        let lastTick = 0;
        while (true) {
          const chunk = await reader.read();
          if (chunk.done) break;
          buf += dec.decode(chunk.value, { stream: true });
          const lines = buf.split("\n");
          buf = lines.pop() || "";
          for (let i = 0; i < lines.length; i++) {
            const line = lines[i].trim();
            if (!line) continue;
            try { games.push(JSON.parse(line)); } catch (e) { /* skip malformed line */ }
          }
          const now = Date.now();
          if (now - lastTick > 180) {
            lastTick = now;
            state.progressText = "Fetched " + games.length + " games from Lichess API...";
            state.progressPct = capNum > 0 ? Math.min(88, 28 + Math.round((games.length / capNum) * 60)) : Math.min(88, 28 + Math.min(60, Math.round(games.length / 25)));
            renderMainOnly();
          }
        }
        if (buf.trim()) {
          try { games.push(JSON.parse(buf.trim())); } catch (e) { /* ignore */ }
        }
      } else {
        const text = await gRes.text();
        text.split("\n").forEach(line => {
          if (line.trim()) { try { games.push(JSON.parse(line.trim())); } catch (e) { /* ignore */ } }
        });
      }

      if (!games.length) {
        throw new Error('No rated/casual blitz, bullet, or rapid games found for "' + profileRaw.username + '".');
      }

      state.progressText = "Computing analytics across " + games.length + " live games...";
      state.progressPct = 92;
      renderMainOnly();

      const built = buildLiveAnalytics(profileRaw, rhRaw, games);
      state.user = profileRaw.username || username;
      state.analysis = built.analysis;
      state.gamesData = built.gamesData;
      state.gamesObjects = hydrateGames(built.gamesData);
      state.activeDrillId = null;
      state.drillAttempt = null;
      state.drillMissCount = 0;
      state.drillRevealed = false;
      state.drillPvView = null;
      state.treePath = [];
      state.dbSynced = false;
      state.syncStatusMsg = "";
      hydrateLocalSyncMeta();
      seedInitialEloSnapshot();
      state.loading = false;
      state.initialized = true;
      state.progressPct = 100;
      syncUrl();
      renderAll();
      if (API_BASE) loadBackendState(state.user);
    } catch (err) {
      if (err && err.name === "AbortError") return;
      state.loading = false;
      state.initialized = true;
      state.error = String(err && err.message ? err.message : err);
      renderAll();
    }
  }

  function buildLiveAnalytics(profileRaw, rhRaw, rawGames) {
    const uname = (profileRaw.username || "").toLowerCase();
    const ratingHistory = { Blitz: [], Bullet: [], Rapid: [] };
    if (Array.isArray(rhRaw)) {
      rhRaw.forEach(entry => {
        if (entry && ratingHistory[entry.name] && Array.isArray(entry.points)) {
          ratingHistory[entry.name] = entry.points.map(pt => {
            const y = pt[0], m = pt[1] + 1, d = pt[2], r = pt[3];
            return [y + "-" + (m < 10 ? "0" : "") + m + "-" + (d < 10 ? "0" : "") + d, r];
          });
        }
      });
    }

    const parsed = [];
    const drills = [];
    let evalGamesCount = 0;
    let positionsEvaluated = 0;

    // Sort oldest -> newest for streaks/sessions
    const sorted = rawGames.slice().sort((a, b) => (a.createdAt || 0) - (b.createdAt || 0));
    let sessionGameNum = 0;
    let prevEndTs = 0;
    let lossStreak = 0;
    let prevOpp = "";

    for (let gi = 0; gi < sorted.length; gi++) {
      const g = sorted[gi];
      const wName = (g.players && g.players.white && g.players.white.user && g.players.white.user.name) || "";
      const bName = (g.players && g.players.black && g.players.black.user && g.players.black.user.name) || "";
      const isWhite = wName.toLowerCase() === uname;
      const color = isWhite ? "white" : "black";
      const me = isWhite ? (g.players && g.players.white) || {} : (g.players && g.players.black) || {};
      const oppObj = isWhite ? (g.players && g.players.black) || {} : (g.players && g.players.white) || {};
      const oppName = (oppObj.user && oppObj.user.name) || "Anonymous";
      const myR = me.rating || null;
      const oppR = oppObj.rating || null;
      const perf = (g.perf || g.speed || "blitz").toLowerCase();
      let res = "draw";
      if (g.winner) res = g.winner === color ? "win" : "loss";
      const status = String(g.status || "").toLowerCase();
      let term = "other";
      if (status === "mate") term = "mate";
      else if (status === "resign") term = "resign";
      else if (status === "outoftime" || status === "timeout") term = "timeout";
      else if (status === "draw" || status === "stalemate" || status === "insufficientmaterialclaim") term = "draw";

      const ts = g.createdAt || Date.now();
      if (prevEndTs && ts - prevEndTs <= 30 * 60 * 1000) sessionGameNum += 1;
      else sessionGameNum = 1;
      const isRematch = prevOpp && prevOpp.toLowerCase() === oppName.toLowerCase() && prevEndTs && (ts - prevEndTs <= 20 * 60 * 1000);
      const streakBefore = lossStreak;

      const movesArr = (g.moves || "").trim() ? g.moves.trim().split(/\s+/) : [];
      const clocks = Array.isArray(g.clocks) ? g.clocks : [];
      const analysis = Array.isArray(g.analysis) ? g.analysis : [];
      const hasEval = analysis.length > 0;
      if (hasEval) evalGamesCount++;

      let cpLossSum = 0, cpLossCount = 0;
      let winLossSum = 0;
      let bl = 0, mi = 0, inacc = 0;
      let maxAdv = null, minAdv = null, evalM12 = null;
      let lastEvalForMe = null;
      let opBlunder = false;
      const phaseMoves = { opening: [], early_mid: [], late_mid: [], endgame: [] };
      const clockEntries = [];
      const motifsHit = [];
      let endgameType = null;

      // Replay with ChessCore only if needed for drills or endgame
      let st = ChessCore.parseFen(START_FEN);
      let prevUci = "";
      let prevScorePov = 20; // slight white edge start

      for (let ply = 0; ply < movesArr.length; ply++) {
        const san = movesArr[ply];
        const moveNum = Math.floor(ply / 2) + 1;
        const moverIsMe = (ply % 2 === 0) === isWhite;
        const fenBefore = hasEval ? ChessCore.toFen(st) : "";
        const applied = ChessCore.applySan(st, san);
        const curUci = applied ? applied.move.uci : "";
        if (applied) st = applied.state;

        if (moveNum === 41 && !endgameType) {
          endgameType = ChessCore.classifyEndgame(st.board);
        }

        let evalAfterWhiteCp = null;
        let evalAfterMate = null;
        if (hasEval && ply < analysis.length) {
          positionsEvaluated++;
          const an = analysis[ply] || {};
          if (typeof an.eval === "number") evalAfterWhiteCp = an.eval;
          else if (typeof an.mate === "number") {
            evalAfterMate = an.mate;
            evalAfterWhiteCp = an.mate > 0 ? 1000 : -1000;
          }
        }

        if (evalAfterWhiteCp != null) {
          const myEval = isWhite ? evalAfterWhiteCp : -evalAfterWhiteCp;
          if (maxAdv == null || myEval > maxAdv) maxAdv = myEval;
          if (minAdv == null || myEval < minAdv) minAdv = myEval;
          if (moveNum === 12 && evalM12 == null) evalM12 = myEval;
          lastEvalForMe = myEval;
        }

        if (moverIsMe && evalAfterWhiteCp != null) {
          const beforeMy = isWhite ? prevScorePov : -prevScorePov;
          const afterMy = isWhite ? evalAfterWhiteCp : -evalAfterWhiteCp;
          const cpLoss = Math.max(0, Math.min(1000, beforeMy - afterMy));
          const wpBefore = cpToWinPct(beforeMy);
          const wpAfter = cpToWinPct(afterMy);
          const wpDrop = Math.max(0, wpBefore - wpAfter);
          cpLossSum += cpLoss;
          winLossSum += wpDrop;
          cpLossCount++;

          const an = analysis[ply] || {};
          const jName = an.judgment && an.judgment.name ? an.judgment.name.toLowerCase() : "";
          const isBl = jName === "blunder" || wpDrop >= 20 || cpLoss >= 250;
          const isMi = !isBl && (jName === "mistake" || wpDrop >= 10 || cpLoss >= 120);
          const isIn = !isBl && !isMi && (jName === "inaccuracy" || wpDrop >= 5 || cpLoss >= 60);
          if (isBl) bl++;
          else if (isMi) mi++;
          else if (isIn) inacc++;
          if (isBl && moveNum <= 12) opBlunder = true;

          const pKey = moveNum <= 12 ? "opening" : moveNum <= 25 ? "early_mid" : moveNum <= 40 ? "late_mid" : "endgame";
          phaseMoves[pKey].push({ cpLoss, wpDrop, isBl, isMi, isIn });

          const clkCs = clocks[ply];
          if (typeof clkCs === "number") {
            const clkSec = clkCs / 100;
            const prevClkCs = ply >= 2 ? clocks[ply - 2] : clkCs;
            const thinkSec = typeof prevClkCs === "number" ? Math.max(0, (prevClkCs - clkCs) / 100) : 0;
            clockEntries.push({ clkSec, thinkSec, cpLoss, isBl });
          }

          if (isBl && fenBefore && an.best && drills.length < 180) {
            let theme = "missed_tactic", themeLabel = "Missed Tactic";
            if (evalAfterMate != null && ((isWhite && evalAfterMate < 0) || (!isWhite && evalAfterMate > 0))) {
              theme = "allowed_mate"; themeLabel = "Allowed Mate";
            } else if (moveNum <= 12) {
              theme = "opening_trap"; themeLabel = "Opening Trap";
            } else if (moveNum >= 41) {
              theme = "endgame_throw"; themeLabel = "Endgame Throw";
            } else if (cpLoss >= 350) {
              theme = "hung_piece"; themeLabel = "Hung Piece";
            }
            motifsHit.push(theme);
            const stBefore = ChessCore.parseFen(fenBefore);
            const bestApplied = ChessCore.applyUci(stBefore, an.best);
            const bestSan = bestApplied ? ChessCore.moveToSan(stBefore, bestApplied.move) : an.best;
            const pvSan = an.variation ? String(an.variation).trim().split(/\s+/).slice(0, 8) : [bestSan];
            drills.push({
              id: g.id + "_" + (ply + 1),
              gameId: g.id,
              url: "https://lichess.org/" + g.id + "#" + (ply + 1),
              date: fmtSastDateTime(ts).slice(0, 10),
              perf,
              color,
              myRating: myR || 0,
              oppName,
              oppRating: oppR || 0,
              opening: (g.opening && g.opening.name) || "Unknown",
              eco: (g.opening && g.opening.eco) || "",
              ply: ply + 1,
              moveNumber: moveNum,
              phase: pKey,
              fen: fenBefore,
              prevUci,
              playedUci: curUci,
              playedSan: san,
              bestUci: an.best,
              bestSan,
              evalBeforeCp: Math.round(beforeMy),
              evalAfterCp: Math.round(afterMy),
              cpLoss: Math.round(cpLoss),
              winPctDrop: Math.round(wpDrop * 10) / 10,
              clockSec: typeof clocks[ply] === "number" ? Math.round(clocks[ply] / 100) : null,
              theme,
              themeLabel,
              severity: cpLoss >= 400 ? "critical" : "major",
              coachingNote: (an.judgment && an.judgment.comment) || ("Played " + san + " instead of " + bestSan + " (lost " + Math.round(cpLoss) + " cp)."),
              topLines: [{ uci: an.best, san: bestSan, cp: Math.round(beforeMy), mate: null, pvSan }]
            });
          }
        }

        if (evalAfterWhiteCp != null) prevScorePov = evalAfterWhiteCp;
        prevUci = curUci;
      }

      if (!endgameType && movesArr.length >= 30) {
        let nonPawns = 0;
        for (let i = 0; i < 64; i++) {
          const p = st.board[i];
          if (p && p.toUpperCase() !== "K" && p.toUpperCase() !== "P") nonPawns++;
        }
        if (nonPawns <= 6) endgameType = ChessCore.classifyEndgame(st.board);
      }

      const acpl = cpLossCount ? Math.round((cpLossSum / cpLossCount) * 10) / 10 : null;
      const acc = cpLossCount ? Math.max(0, Math.min(100, Math.round((103.1668 * Math.exp(-0.04354 * (winLossSum / cpLossCount)) - 3.1669) * 10) / 10)) : null;

      parsed.push({
        id: g.id,
        ts,
        perf,
        color,
        res,
        term,
        myR,
        oppR,
        opp: oppName,
        eco: (g.opening && g.opening.eco) || "",
        opening: (g.opening && g.opening.name) || "Unknown",
        plies: movesArr.length,
        movesArr: movesArr.slice(0, 12),
        acc,
        acpl,
        bl,
        mi,
        inacc,
        maxAdv,
        minAdv,
        evalM12,
        lastEvalForMe,
        opBlunder,
        phaseMoves,
        clockEntries,
        motifsHit,
        endgameType,
        sessionGameNum,
        streakBefore,
        isRematch,
        ratingDiff: typeof me.ratingDiff === "number" ? me.ratingDiff : 0
      });

      prevEndTs = g.lastMoveAt || ts;
      prevOpp = oppName;
      lossStreak = res === "loss" ? lossStreak + 1 : 0;
    }

    const nowMs = Date.now();
    const slicePredicates = {
      all: () => true,
      blitz: g => g.perf === "blitz",
      bullet: g => g.perf === "bullet",
      rapid: g => g.perf === "rapid",
      recent_12m: g => nowMs - g.ts <= 365 * 86400 * 1000,
      recent_90d: g => nowMs - g.ts <= 90 * 86400 * 1000,
      white: g => g.color === "white",
      black: g => g.color === "black"
    };

    const slices = {};
    Object.keys(slicePredicates).forEach(sk => {
      slices[sk] = computeLiveSlice(parsed.filter(slicePredicates[sk]));
    });

    const perfs = {};
    ["blitz", "bullet", "rapid", "puzzle"].forEach(k => {
      const p = (profileRaw.perfs && profileRaw.perfs[k]) || {};
      perfs[k] = { games: p.games || 0, rating: p.rating || 0, rd: p.rd || 0, prog: p.prog || 0 };
    });

    const blitzR = perfs.blitz.rating || 1500;
    const rapidR = perfs.rapid.rating || blitzR;
    const allSlice = slices.all;
    const topLeaks = (allSlice.eloLeaks || []).slice(0, 5).map(lk => ({
      key: lk.key,
      label: lk.label,
      gamesAffected: lk.games,
      estimatedEloGain: lk.estimatedEloCost,
      metricNow: fmtPct(lk.pctOfGames, 1) + " of games",
      metricTarget: "Cut by 50%",
      action: "Review " + lk.label.toLowerCase() + " patterns and drill concrete fixes daily."
    }));

    const worstW = (allSlice.openingsWhite || []).filter(o => o.games >= 3).sort((a, b) => a.scorePct - b.scorePct).slice(0, 2);
    const worstB = (allSlice.openingsBlack || []).filter(o => o.games >= 3).sort((a, b) => a.scorePct - b.scorePct).slice(0, 2);
    const repActions = worstW.map(o => ({
      color: "White", opening: o.eco + " " + o.name,
      issue: fmtPct(o.scorePct, 0) + " score across " + o.games + " games",
      fix: "Build a forced 10-move baseline and eliminate early tactical drops."
    })).concat(worstB.map(o => ({
      color: "Black", opening: o.eco + " " + o.name,
      issue: fmtPct(o.scorePct, 0) + " score across " + o.games + " games",
      fix: "Simplify into a reliable structure and review typical move 6-12 plans."
    })));

    const gmRoadmap = {
      currentSnapshot: {
        primaryPerf: "blitz",
        blitzRating: blitzR,
        rapidRating: rapidR,
        bulletRating: perfs.bullet.rating || 0,
        puzzleRating: perfs.puzzle.rating || 0,
        estimatedFideEquivalent: Math.max(1000, Math.round(blitzR - 180)),
        rapidBlitzGap: rapidR - blitzR,
        diagnosisHeadline: "Live analysis of " + parsed.length + " games (" + evalGamesCount + " with Lichess server evals). Focus on eliminating one-move blunders and flagging losses first.",
        topLeaksRanked: topLeaks
      },
      stages: [
        {
          stage: 1, title: "Blunder Elimination & Practical Speed", fromRating: blitzR, toRating: Math.max(blitzR + 150, 2050),
          timelineMonths: "3-6", weeklyHours: 8,
          focusSplit: [{ area: "Tactics & Drills", pct: 40 }, { area: "Game Review", pct: 25 }, { area: "Endgames", pct: 15 }, { area: "Openings", pct: 10 }, { area: "Rapid Games", pct: 10 }],
          kpiGates: [
            { metric: "Blunders per 100 moves", current: fmtNum(allSlice.blundersPer100, 1), target: "< 2.5" },
            { metric: "Overall Accuracy", current: fmtPct(allSlice.accuracy, 1), target: "> 84%" },
            { metric: "Timeouts while winning", current: String(allSlice.flaggingStats.flaggedWhileWinning), target: "0" }
          ],
          repertoireActions: repActions,
          dailyHabits: [
            "Solve 15 blunder drills from your own games before playing rated games.",
            "Stop any blitz session immediately after 2 consecutive losses.",
            "Annotate 1 rapid game per day without an engine first, then check key swings."
          ]
        },
        {
          stage: 2, title: "Candidate Master / FM Foundation", fromRating: 2050, toRating: 2200,
          timelineMonths: "6-12", weeklyHours: 12,
          focusSplit: [{ area: "Calculation", pct: 35 }, { area: "Endgames", pct: 25 }, { area: "Openings", pct: 20 }, { area: "Classical Play", pct: 20 }],
          kpiGates: [
            { metric: "Average ACPL", current: fmtNum(allSlice.acpl, 1), target: "< 35" },
            { metric: "Conversion when +2.0", current: "-", target: "> 85%" }
          ],
          repertoireActions: repActions,
          dailyHabits: [
            "Calculate 5 multi-move candidate trees daily without moving pieces.",
            "Master theoretical Lucena, Philidor, and opposite-colored bishop endgames."
          ]
        },
        {
          stage: 3, title: "FIDE Master Execution", fromRating: 2200, toRating: 2300,
          timelineMonths: "12-18", weeklyHours: 16,
          focusSplit: [{ area: "Deep Calculation", pct: 30 }, { area: "Strategical Structures", pct: 25 }, { area: "Repertoire", pct: 25 }, { area: "OTB Classical", pct: 20 }],
          kpiGates: [{ metric: "FIDE Classical", current: "~" + Math.max(1000, Math.round(blitzR - 180)), target: "2300" }],
          repertoireActions: [],
          dailyHabits: ["Play regular OTB 90+30 classical tournaments and archive full post-mortems."]
        },
        {
          stage: 4, title: "International Master & 3 Norms", fromRating: 2300, toRating: 2400,
          timelineMonths: "18-24", weeklyHours: 22,
          focusSplit: [{ area: "Opening Prep", pct: 30 }, { area: "Endgame Technique", pct: 25 }, { area: "Calculation", pct: 25 }, { area: "OTB Norms", pct: 20 }],
          kpiGates: [{ metric: "FIDE Classical + IM Norms", current: "0 norms", target: "2400 + 3 norms" }],
          repertoireActions: [],
          dailyHabits: ["Maintain opponent-specific preparation and deep endgame studies."]
        },
        {
          stage: 5, title: "FIDE Grandmaster & 3 Norms", fromRating: 2400, toRating: 2500,
          timelineMonths: "24-36", weeklyHours: 30,
          focusSplit: [{ area: "Novelty & Opening Files", pct: 35 }, { area: "High-level Endgame", pct: 25 }, { area: "Calculation", pct: 20 }, { area: "GM Round-Robins", pct: 20 }],
          kpiGates: [{ metric: "FIDE Classical + GM Norms", current: "0 norms", target: "2500 + 3 norms" }],
          repertoireActions: [],
          dailyHabits: ["Compete in 2600+ average-rating norm events with structured recovery cycles."]
        }
      ]
    };

    const columns = ["id","ts","perf","color","res","term","myR","oppR","opp","eco","opening","plies","acc","acpl","bl","mi","in","maxAdv","minAdv","evalM12"];
    const rows = parsed.slice().reverse().map(g => [
      g.id, g.ts, g.perf, g.color, g.res, g.term, g.myR, g.oppR, g.opp, g.eco, g.opening,
      g.plies, g.acc, g.acpl, g.bl, g.mi, g.inacc, g.maxAdv, g.minAdv, g.evalM12
    ]);

    return {
      analysis: {
        schemaVersion: "live-1",
        generatedAt: new Date().toISOString(),
        username: profileRaw.username,
        engine: {
          name: "Lichess Server Evals (Live Browser Mode)",
          pass1Nodes: 0,
          pass2Depth: 0,
          pass2Multipv: 1,
          gamesAnalyzed: evalGamesCount,
          positionsEvaluated
        },
        profile: {
          username: profileRaw.username,
          url: profileRaw.url || ("https://lichess.org/@/" + profileRaw.username),
          createdAt: profileRaw.createdAt || null,
          seenAt: profileRaw.seenAt || null,
          playTimeSeconds: (profileRaw.playTime && profileRaw.playTime.total) || 0,
          perfs
        },
        ratingHistory,
        slices,
        drills,
        gmRoadmap
      },
      gamesData: { columns, rows }
    };
  }

  function computeLiveSlice(games) {
    const n = games.length;
    let wins = 0, draws = 0, losses = 0;
    let myRSum = 0, myRCnt = 0, oppRSum = 0, oppRCnt = 0, pliesSum = 0;
    let accSum = 0, accCnt = 0, acplSum = 0, acplCnt = 0;
    let blSum = 0, miSum = 0, inSum = 0, moveCountEval = 0;
    const termMap = {};
    const opWhite = {}, opBlack = {};
    const treeW = {}, treeB = {};
    const phaseAgg = {
      opening: { key: "opening", label: "Opening (1-12)", moves: 0, cp: 0, wp: 0, bl: 0, mi: 0, inacc: 0 },
      early_mid: { key: "early_mid", label: "Early Middlegame (13-25)", moves: 0, cp: 0, wp: 0, bl: 0, mi: 0, inacc: 0 },
      late_mid: { key: "late_mid", label: "Late Middlegame (26-40)", moves: 0, cp: 0, wp: 0, bl: 0, mi: 0, inacc: 0 },
      endgame: { key: "endgame", label: "Endgame (41+)", moves: 0, cp: 0, wp: 0, bl: 0, mi: 0, inacc: 0 }
    };
    const motifCounts = {};
    const egAgg = {};
    const clkDef = [
      { key: ">120s", min: 120, max: 1e9 },
      { key: "60-120s", min: 60, max: 120 },
      { key: "30-60s", min: 30, max: 60 },
      { key: "15-30s", min: 15, max: 30 },
      { key: "5-15s", min: 5, max: 15 },
      { key: "<5s", min: -1, max: 5 }
    ];
    const clkAgg = clkDef.map(d => ({ bucket: d.key, moves: 0, cp: 0, bl: 0, think: 0 }));
    const flag = { flaggedTotal: 0, flaggedWhileWinning: 0, flaggedWhileEqual: 0, flaggedWhileLosing: 0, oppFlaggedTotal: 0 };
    const streakAgg = { 0: { g: 0, w: 0, d: 0, bl: 0, mv: 0 }, 1: { g: 0, w: 0, d: 0, bl: 0, mv: 0 }, 2: { g: 0, w: 0, d: 0, bl: 0, mv: 0 }, "3+": { g: 0, w: 0, d: 0, bl: 0, mv: 0 } };
    const sessDef = [
      { key: "Game 1", ok: x => x === 1 },
      { key: "2-3", ok: x => x >= 2 && x <= 3 },
      { key: "4-6", ok: x => x >= 4 && x <= 6 },
      { key: "7-10", ok: x => x >= 7 && x <= 10 },
      { key: "11+", ok: x => x >= 11 }
    ];
    const sessAgg = sessDef.map(s => ({ gameNum: s.key, games: 0, w: 0, bl: 0, mv: 0 }));
    let freshG = 0, freshW = 0, remG = 0, remW = 0;
    const hours = Array.from({ length: 24 }, (_, h) => ({ hour: h, games: 0, w: 0, acplSum: 0, acplCnt: 0 }));
    const dayNames = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
    const days = dayNames.map(d => ({ day: d, games: 0, w: 0, acplSum: 0, acplCnt: 0 }));
    const yearMap = {};
    const brDefs = [
      { label: "<1600", ok: r => r < 1600 },
      { label: "1600-1799", ok: r => r >= 1600 && r < 1800 },
      { label: "1800-1999", ok: r => r >= 1800 && r < 2000 },
      { label: "2000-2199", ok: r => r >= 2000 && r < 2200 },
      { label: "2200+", ok: r => r >= 2200 }
    ];
    const brAgg = brDefs.map(b => ({ bracket: b.label, games: 0, wins: 0, draws: 0, losses: 0 }));

    let leakBlunderG = 0, leakBlunderL = 0;
    let leakThrowG = 0, leakThrowL = 0;
    let leakFlagG = 0, leakFlagL = 0;
    let leakOpenG = 0, leakOpenL = 0;
    let leakEndG = 0, leakEndL = 0;
    let leakTiltG = 0, leakTiltL = 0;

    function addTree(root, moves, res, evalM12) {
      let cur = root;
      const lim = Math.min(8, moves.length);
      for (let i = 0; i < lim; i++) {
        const mv = moves[i];
        if (!cur[mv]) cur[mv] = { move: mv, games: 0, wins: 0, draws: 0, losses: 0, evalSum: 0, evalCnt: 0, children: {} };
        const node = cur[mv];
        node.games++;
        if (res === "win") node.wins++;
        else if (res === "draw") node.draws++;
        else node.losses++;
        if (evalM12 != null) { node.evalSum += evalM12; node.evalCnt++; }
        cur = node.children;
      }
    }

    function treeToArray(obj) {
      return Object.values(obj)
        .sort((a, b) => b.games - a.games)
        .slice(0, 15)
        .map(n => ({
          move: n.move,
          games: n.games,
          wins: n.wins,
          draws: n.draws,
          losses: n.losses,
          avgEvalM12: n.evalCnt ? Math.round((n.evalSum / n.evalCnt)) : null,
          children: treeToArray(n.children)
        }));
    }

    for (let i = 0; i < n; i++) {
      const g = games[i];
      if (g.res === "win") wins++; else if (g.res === "draw") draws++; else losses++;
      if (g.myR) { myRSum += g.myR; myRCnt++; }
      if (g.oppR) { oppRSum += g.oppR; oppRCnt++; }
      pliesSum += g.plies || 0;
      if (g.acc != null) { accSum += g.acc; accCnt++; }
      if (g.acpl != null) { acplSum += g.acpl; acplCnt++; }
      blSum += g.bl; miSum += g.mi; inSum += g.inacc;
      const myMoves = Math.max(1, Math.ceil((g.plies || 0) / 2));
      if (g.acpl != null) moveCountEval += myMoves;

      if (!termMap[g.term]) termMap[g.term] = { key: g.term, label: g.term[0].toUpperCase() + g.term.slice(1), wins: 0, losses: 0, draws: 0 };
      if (g.res === "win") termMap[g.term].wins++;
      else if (g.res === "loss") termMap[g.term].losses++;
      else termMap[g.term].draws++;

      const opBag = g.color === "white" ? opWhite : opBlack;
      const opKey = (g.eco || "---") + "|" + g.opening;
      if (!opBag[opKey]) {
        opBag[opKey] = {
          eco: g.eco || "-", name: g.opening, games: 0, wins: 0, draws: 0, losses: 0,
          oppSum: 0, oppCnt: 0, evalSum: 0, evalCnt: 0, opBl: 0, netElo: 0, sampleGameId: g.id
        };
      }
      const op = opBag[opKey];
      op.games++;
      if (g.res === "win") op.wins++; else if (g.res === "draw") op.draws++; else op.losses++;
      if (g.oppR) { op.oppSum += g.oppR; op.oppCnt++; }
      if (g.evalM12 != null) { op.evalSum += g.evalM12; op.evalCnt++; }
      if (g.opBlunder) op.opBl++;
      op.netElo += g.ratingDiff || 0;

      addTree(g.color === "white" ? treeW : treeB, g.movesArr, g.res, g.evalM12);

      Object.keys(phaseAgg).forEach(pk => {
        const arr = g.phaseMoves[pk] || [];
        const target = phaseAgg[pk];
        for (let j = 0; j < arr.length; j++) {
          target.moves++;
          target.cp += arr[j].cpLoss;
          target.wp += arr[j].wpDrop;
          if (arr[j].isBl) target.bl++;
          if (arr[j].isMi) target.mi++;
          if (arr[j].isIn) target.inacc++;
        }
      });

      g.motifsHit.forEach(mk => { motifCounts[mk] = (motifCounts[mk] || 0) + 1; });

      if (g.endgameType) {
        if (!egAgg[g.endgameType]) egAgg[g.endgameType] = { type: g.endgameType, games: 0, wins: 0, draws: 0, losses: 0, aheadG: 0, aheadW: 0, behindG: 0, behindS: 0 };
        const eg = egAgg[g.endgameType];
        eg.games++;
        if (g.res === "win") eg.wins++; else if (g.res === "draw") eg.draws++; else eg.losses++;
        if (g.maxAdv != null && g.maxAdv >= 200) { eg.aheadG++; if (g.res === "win") eg.aheadW++; }
        if (g.minAdv != null && g.minAdv <= -200) { eg.behindG++; if (g.res !== "loss") eg.behindS++; }
      }

      for (let j = 0; j < g.clockEntries.length; j++) {
        const ce = g.clockEntries[j];
        for (let k = 0; k < clkDef.length; k++) {
          if (ce.clkSec > clkDef[k].min && ce.clkSec <= clkDef[k].max) {
            clkAgg[k].moves++;
            clkAgg[k].cp += ce.cpLoss;
            if (ce.isBl) clkAgg[k].bl++;
            clkAgg[k].think += ce.thinkSec;
            break;
          }
        }
      }

      if (g.term === "timeout") {
        if (g.res === "loss") {
          flag.flaggedTotal++;
          if (g.lastEvalForMe != null && g.lastEvalForMe >= 200) flag.flaggedWhileWinning++;
          else if (g.lastEvalForMe != null && g.lastEvalForMe <= -200) flag.flaggedWhileLosing++;
          else flag.flaggedWhileEqual++;
        } else if (g.res === "win") {
          flag.oppFlaggedTotal++;
        }
      }

      const sk = g.streakBefore >= 3 ? "3+" : String(g.streakBefore);
      streakAgg[sk].g++;
      if (g.res === "win") streakAgg[sk].w++; else if (g.res === "draw") streakAgg[sk].d++;
      streakAgg[sk].bl += g.bl; streakAgg[sk].mv += myMoves;

      for (let k = 0; k < sessDef.length; k++) {
        if (sessDef[k].ok(g.sessionGameNum)) {
          sessAgg[k].games++;
          if (g.res === "win") sessAgg[k].w++;
          sessAgg[k].bl += g.bl;
          sessAgg[k].mv += myMoves;
          break;
        }
      }

      if (g.isRematch) { remG++; if (g.res === "win") remW++; }
      else { freshG++; if (g.res === "win") freshW++; }

      const sast = new Date(g.ts + 2 * 3600 * 1000);
      const hr = sast.getUTCHours();
      hours[hr].games++;
      if (g.res === "win") hours[hr].w++;
      if (g.acpl != null) { hours[hr].acplSum += g.acpl; hours[hr].acplCnt++; }
      const dow = (sast.getUTCDay() + 6) % 7;
      days[dow].games++;
      if (g.res === "win") days[dow].w++;
      if (g.acpl != null) { days[dow].acplSum += g.acpl; days[dow].acplCnt++; }

      const yr = String(sast.getUTCFullYear());
      if (!yearMap[yr]) yearMap[yr] = { year: Number(yr), games: 0, wins: 0, draws: 0, losses: 0, rSum: 0, rCnt: 0, peak: 0, acplSum: 0, acplCnt: 0 };
      const ym = yearMap[yr];
      ym.games++;
      if (g.res === "win") ym.wins++; else if (g.res === "draw") ym.draws++; else ym.losses++;
      if (g.myR) { ym.rSum += g.myR; ym.rCnt++; if (g.myR > ym.peak) ym.peak = g.myR; }
      if (g.acpl != null) { ym.acplSum += g.acpl; ym.acplCnt++; }

      if (g.oppR) {
        for (let k = 0; k < brDefs.length; k++) {
          if (brDefs[k].ok(g.oppR)) {
            brAgg[k].games++;
            if (g.res === "win") brAgg[k].wins++; else if (g.res === "draw") brAgg[k].draws++; else brAgg[k].losses++;
            break;
          }
        }
      }

      if (g.bl > 0) { leakBlunderG++; if (g.res === "loss") leakBlunderL++; }
      if (g.maxAdv != null && g.maxAdv >= 300 && g.res !== "win") { leakThrowG++; if (g.res === "loss") leakThrowL++; }
      if (g.term === "timeout" && g.res === "loss") { leakFlagG++; leakFlagL++; }
      if (g.opBlunder || (g.evalM12 != null && g.evalM12 <= -150)) { leakOpenG++; if (g.res === "loss") leakOpenL++; }
      if (g.endgameType && g.res === "loss") { leakEndG++; leakEndL++; }
      if (g.streakBefore >= 2 || g.sessionGameNum >= 7) { leakTiltG++; if (g.res === "loss") leakTiltL++; }
    }

    function finalizeOpenings(bag) {
      return Object.values(bag).map(o => {
        const avgOpp = o.oppCnt ? Math.round(o.oppSum / o.oppCnt) : 0;
        const score = o.games ? (o.wins + 0.5 * o.draws) / o.games : 0;
        const perf = avgOpp ? Math.round(avgOpp + 400 * (2 * score - 1)) : 0;
        return {
          eco: o.eco, name: o.name, games: o.games, wins: o.wins, draws: o.draws, losses: o.losses,
          winPct: o.games ? Math.round((o.wins / o.games) * 1000) / 10 : 0,
          scorePct: Math.round(score * 1000) / 10,
          avgOpp, perf,
          avgEvalM12: o.evalCnt ? Math.round(o.evalSum / o.evalCnt) : null,
          openingBlunderPct: o.games ? Math.round((o.opBl / o.games) * 1000) / 10 : 0,
          netElo: o.netElo,
          sampleGameId: o.sampleGameId
        };
      });
    }

    const scorePct = n ? ((wins + 0.5 * draws) / n) * 100 : 0;
    const avgOpp = oppRCnt ? Math.round(oppRSum / oppRCnt) : 0;
    const perfR = avgOpp ? Math.round(avgOpp + 400 * (2 * (scorePct / 100) - 1)) : 0;

    const motifLabels = {
      hung_piece: "Hung Piece",
      missed_tactic: "Missed Tactic",
      missed_mate: "Missed Mate",
      allowed_mate: "Allowed Mate",
      king_safety: "King Safety",
      endgame_throw: "Endgame Throw",
      opening_trap: "Opening Trap"
    };
    const totalMotifs = Object.values(motifCounts).reduce((a, b) => a + b, 0) || 1;
    const motifs = Object.keys(motifCounts).sort((a, b) => motifCounts[b] - motifCounts[a]).map(k => ({
      key: k,
      label: motifLabels[k] || k,
      count: motifCounts[k],
      pct: Math.round((motifCounts[k] / totalMotifs) * 1000) / 10
    }));

    const mkLeak = (key, label, lg, ll) => ({
      key, label, games: lg,
      pctOfGames: n ? Math.round((lg / n) * 1000) / 10 : 0,
      lossRate: lg ? Math.round((ll / lg) * 1000) / 10 : 0,
      estimatedEloCost: n ? Math.round((ll / n) * 400) : 0
    });

    return {
      games: n, wins, draws, losses,
      winPct: n ? Math.round((wins / n) * 1000) / 10 : 0,
      scorePct: Math.round(scorePct * 10) / 10,
      avgRating: myRCnt ? Math.round(myRSum / myRCnt) : 0,
      avgOppRating: avgOpp,
      performanceRating: perfR,
      avgMoves: n ? Math.round((pliesSum / n / 2) * 10) / 10 : 0,
      accuracy: accCnt ? Math.round((accSum / accCnt) * 10) / 10 : null,
      acpl: acplCnt ? Math.round((acplSum / acplCnt) * 10) / 10 : null,
      blundersPerGame: n ? Math.round((blSum / n) * 100) / 100 : 0,
      blundersPer100: moveCountEval ? Math.round((blSum / moveCountEval) * 1000) / 10 : 0,
      mistakesPer100: moveCountEval ? Math.round((miSum / moveCountEval) * 1000) / 10 : 0,
      inaccuraciesPer100: moveCountEval ? Math.round((inSum / moveCountEval) * 1000) / 10 : 0,
      terminations: Object.values(termMap).sort((a, b) => (b.wins + b.losses + b.draws) - (a.wins + a.losses + a.draws)),
      eloLeaks: [
        mkLeak("tactical_blindspots", "1-Move Tactical Blindspots", leakBlunderG, leakBlunderL),
        mkLeak("winning_throws", "Winning-Position Throws", leakThrowG, leakThrowL),
        mkLeak("time_trouble", "Time-Trouble Collapses", leakFlagG, leakFlagL),
        mkLeak("opening_leaks", "Opening Leaks", leakOpenG, leakOpenL),
        mkLeak("endgame_leaks", "Endgame Conversion Leaks", leakEndG, leakEndL),
        mkLeak("tilt_fatigue", "Tilt & Session Fatigue", leakTiltG, leakTiltL)
      ].sort((a, b) => b.estimatedEloCost - a.estimatedEloCost),
      phases: Object.values(phaseAgg).map(p => ({
        key: p.key, label: p.label, moves: p.moves,
        acpl: p.moves ? Math.round((p.cp / p.moves) * 10) / 10 : null,
        accuracy: p.moves ? Math.max(0, Math.min(100, Math.round((103.1668 * Math.exp(-0.04354 * (p.wp / p.moves)) - 3.1669) * 10) / 10)) : null,
        blundersPer100: p.moves ? Math.round((p.bl / p.moves) * 1000) / 10 : 0,
        mistakesPer100: p.moves ? Math.round((p.mi / p.moves) * 1000) / 10 : 0,
        inaccuraciesPer100: p.moves ? Math.round((p.inacc / p.moves) * 1000) / 10 : 0
      })),
      motifs,
      endgames: Object.values(egAgg).sort((a, b) => b.games - a.games).map(e => ({
        type: e.type, games: e.games, wins: e.wins, draws: e.draws, losses: e.losses,
        winPct: e.games ? Math.round((e.wins / e.games) * 1000) / 10 : 0,
        conversionWhenAheadPct: e.aheadG ? Math.round((e.aheadW / e.aheadG) * 1000) / 10 : null,
        saveWhenBehindPct: e.behindG ? Math.round((e.behindS / e.behindG) * 1000) / 10 : null
      })),
      openingsWhite: finalizeOpenings(opWhite),
      openingsBlack: finalizeOpenings(opBlack),
      openingTreeWhite: treeToArray(treeW),
      openingTreeBlack: treeToArray(treeB),
      clockBuckets: clkAgg.map(c => ({
        bucket: c.bucket, moves: c.moves,
        acpl: c.moves ? Math.round((c.cp / c.moves) * 10) / 10 : 0,
        blunderPct: c.moves ? Math.round((c.bl / c.moves) * 1000) / 10 : 0,
        avgThinkSec: c.moves ? Math.round((c.think / c.moves) * 10) / 10 : 0
      })),
      flaggingStats: flag,
      tiltByStreak: ["0", "1", "2", "3+"].map(k => {
        const s = streakAgg[k];
        return {
          streak: k, games: s.g,
          winPct: s.g ? Math.round((s.w / s.g) * 1000) / 10 : 0,
          scorePct: s.g ? Math.round(((s.w + 0.5 * s.d) / s.g) * 1000) / 10 : 0,
          blundersPer100: s.mv ? Math.round((s.bl / s.mv) * 1000) / 10 : 0
        };
      }),
      sessionCurve: sessAgg.map(s => ({
        gameNum: s.gameNum, games: s.games,
        winPct: s.games ? Math.round((s.w / s.games) * 1000) / 10 : 0,
        blundersPer100: s.mv ? Math.round((s.bl / s.mv) * 1000) / 10 : 0
      })),
      rematchStats: {
        freshGames: freshG,
        freshWinPct: freshG ? Math.round((freshW / freshG) * 1000) / 10 : 0,
        rematchGames: remG,
        rematchWinPct: remG ? Math.round((remW / remG) * 1000) / 10 : 0
      },
      hourOfDaySast: hours.map(h => ({
        hour: h.hour, games: h.games,
        winPct: h.games ? Math.round((h.w / h.games) * 1000) / 10 : 0,
        acpl: h.acplCnt ? Math.round((h.acplSum / h.acplCnt) * 10) / 10 : null
      })),
      dayOfWeekSast: days.map(d => ({
        day: d.day, games: d.games,
        winPct: d.games ? Math.round((d.w / d.games) * 1000) / 10 : 0,
        acpl: d.acplCnt ? Math.round((d.acplSum / d.acplCnt) * 10) / 10 : null
      })),
      yearly: Object.values(yearMap).sort((a, b) => a.year - b.year).map(y => ({
        year: y.year, games: y.games, wins: y.wins, draws: y.draws, losses: y.losses,
        winPct: y.games ? Math.round((y.wins / y.games) * 1000) / 10 : 0,
        avgRating: y.rCnt ? Math.round(y.rSum / y.rCnt) : 0,
        peakRating: y.peak,
        acpl: y.acplCnt ? Math.round((y.acplSum / y.acplCnt) * 10) / 10 : null
      })),
      oppBrackets: brAgg.map(b => ({
        bracket: b.bracket, games: b.games, wins: b.wins, draws: b.draws, losses: b.losses,
        winPct: b.games ? Math.round((b.wins / b.games) * 1000) / 10 : 0,
        scorePct: b.games ? Math.round(((b.wins + 0.5 * b.draws) / b.games) * 1000) / 10 : 0
      }))
    };
  }

  // =========================================================================
  // Reusable Pagination Helper (Default 10/page, 10/25/50/100, URL-synced)
  // =========================================================================
  function paginate(items, page, pageSize) {
    const total = items.length;
    const totalPages = Math.max(1, Math.ceil(total / pageSize));
    const safePage = Math.min(Math.max(1, page), totalPages);
    const start = (safePage - 1) * pageSize;
    return {
      items: items.slice(start, start + pageSize),
      total,
      page: safePage,
      pageSize,
      totalPages,
      start: total ? start + 1 : 0,
      end: Math.min(total, start + pageSize)
    };
  }

  function renderPagerHtml(idPrefix, pg) {
    const showNav = pg.total > pg.pageSize;
    const showSize = pg.total > 10 || pg.pageSize !== 10;
    if (!showNav && !showSize) {
      return '<div class="pager"><div class="pager-left">Showing ' + fmtInt(pg.total) + ' item' + (pg.total === 1 ? "" : "s") + "</div></div>";
    }
    const sizeOpts = PAGE_SIZES.map(sz =>
      '<option value="' + sz + '"' + (pg.pageSize === sz ? " selected" : "") + ">" + sz + "</option>"
    ).join("");
    return '<div class="pager" data-pager="' + esc(idPrefix) + '">' +
      '<div class="pager-left">' +
        '<span>Showing <strong class="num">' + fmtInt(pg.start) + "-" + fmtInt(pg.end) + '</strong> of <strong class="num">' + fmtInt(pg.total) + "</strong></span>" +
        (showSize
          ? '<label style="display:inline-flex;align-items:center;gap:5px;margin-left:8px;">Per page ' +
            '<select class="select" data-pager-size="' + esc(idPrefix) + '" aria-label="Rows per page">' + sizeOpts + "</select></label>"
          : "") +
      "</div>" +
      (showNav
        ? '<div class="pager-right">' +
            '<button type="button" class="btn sm subtle" aria-label="First page" data-pager-go="' + esc(idPrefix) + ':1"' + (pg.page <= 1 ? " disabled" : "") + ">&laquo;</button>" +
            '<button type="button" class="btn sm subtle" aria-label="Previous page" data-pager-go="' + esc(idPrefix) + ":" + (pg.page - 1) + '"' + (pg.page <= 1 ? " disabled" : "") + ">&lsaquo;</button>" +
            '<span class="mono">' + pg.page + " / " + pg.totalPages + "</span>" +
            '<button type="button" class="btn sm subtle" aria-label="Next page" data-pager-go="' + esc(idPrefix) + ":" + (pg.page + 1) + '"' + (pg.page >= pg.totalPages ? " disabled" : "") + ">&rsaquo;</button>" +
            '<button type="button" class="btn sm subtle" aria-label="Last page" data-pager-go="' + esc(idPrefix) + ":" + pg.totalPages + '"' + (pg.page >= pg.totalPages ? " disabled" : "") + ">&raquo;</button>" +
          "</div>"
        : "") +
      "</div>";
  }

  // =========================================================================
  // SVG Chessboard Renderer (Staunton pieces, highlights, legal dots, arrows)
  // =========================================================================
  function renderChessboardSvg(opts) {
    const st = ChessCore.parseFen(opts.fen || START_FEN);
    const flipped = !!opts.flipped;
    const size = 480;
    const sq = 60;
    const hlSquares = new Set(opts.highlights || []);
    const selectedSq = opts.selectedSq != null ? opts.selectedSq : -1;
    const legalTargets = new Map();
    if (Array.isArray(opts.legalMoves)) {
      opts.legalMoves.forEach(m => {
        if (m.from === selectedSq) legalTargets.set(m.to, !!m.capture);
      });
    }
    const hintSq = opts.hintSq != null ? opts.hintSq : -1;

    function idxToXY(idx) {
      const r = idx >> 3, c = idx & 7;
      const vx = flipped ? (7 - c) * sq : c * sq;
      const vy = flipped ? (7 - r) * sq : r * sq;
      return { x: vx, y: vy };
    }

    let squares = "";
    for (let idx = 0; idx < 64; idx++) {
      const r = idx >> 3, c = idx & 7;
      const light = (r + c) % 2 === 0;
      const { x, y } = idxToXY(idx);
      const fill = light ? "var(--sq-light)" : "var(--sq-dark)";
      const hitClass = opts.interactive ? ' class="sq-hit" data-sq="' + idx + '"' : "";
      squares += '<rect x="' + x + '" y="' + y + '" width="' + sq + '" height="' + sq + '" fill="' + fill + '"' + hitClass + "/>";
      if (hlSquares.has(idx)) {
        squares += '<rect x="' + x + '" y="' + y + '" width="' + sq + '" height="' + sq + '" fill="var(--sq-hl)" pointer-events="none"/>';
      }
      if (idx === hintSq) {
        squares += '<rect x="' + (x + 2) + '" y="' + (y + 2) + '" width="' + (sq - 4) + '" height="' + (sq - 4) + '" fill="none" stroke="var(--ok)" stroke-width="3" pointer-events="none"/>';
      }
      if (idx === selectedSq) {
        squares += '<rect x="' + x + '" y="' + y + '" width="' + sq + '" height="' + sq + '" fill="var(--sq-sel)" pointer-events="none"/>';
      }
      const p = st.board[idx];
      if (p) {
        const pid = "pc-" + (p === p.toUpperCase() ? "w" + p : "b" + p.toUpperCase());
        const scale = sq / 45;
        squares += '<g transform="translate(' + x + "," + y + ") scale(" + scale.toFixed(4) + ')" pointer-events="none"><use href="#' + pid + '"/></g>';
      }
      if (legalTargets.has(idx)) {
        const isCap = legalTargets.get(idx);
        if (isCap) {
          squares += '<circle cx="' + (x + sq / 2) + '" cy="' + (y + sq / 2) + '" r="25" fill="none" stroke="rgba(14,16,19,0.42)" stroke-width="5" pointer-events="none"/>';
        } else {
          squares += '<circle cx="' + (x + sq / 2) + '" cy="' + (y + sq / 2) + '" r="9" fill="rgba(14,16,19,0.34)" pointer-events="none"/>';
        }
      }
    }

    // Coordinates
    let coords = "";
    for (let i = 0; i < 8; i++) {
      const fileCh = flipped ? FILES[7 - i] : FILES[i];
      const rankCh = flipped ? String(i + 1) : String(8 - i);
      const darkBottom = ((7 + i) % 2) === 1;
      const darkLeft = (i % 2) === 1;
      coords += '<text x="' + (i * sq + sq - 4) + '" y="' + (size - 4) + '" text-anchor="end" font-size="11" font-weight="700" fill="' + (darkBottom ? "var(--coord-on-dark)" : "var(--coord-on-light)") + '" pointer-events="none">' + fileCh + "</text>";
      coords += '<text x="4" y="' + (i * sq + 13) + '" text-anchor="start" font-size="11" font-weight="700" fill="' + (darkLeft ? "var(--coord-on-dark)" : "var(--coord-on-light)") + '" pointer-events="none">' + rankCh + "</text>";
    }

    // Arrows using SVG <marker> arrowheads (supports { from, to, color } or { uci, color })
    let arrowDefs = "";
    let arrows = "";
    const seenMarkers = new Set();
    if (Array.isArray(opts.arrows) && opts.arrows.length) {
      opts.arrows.forEach(ar => {
        if (!ar) return;
        let from = -1, to = -1;
        if (ar.from != null && ar.to != null) {
          from = typeof ar.from === "number" ? ar.from : ChessCore.sqToIdx(String(ar.from));
          to = typeof ar.to === "number" ? ar.to : ChessCore.sqToIdx(String(ar.to));
        } else if (ar.uci && ar.uci.length >= 4) {
          from = ChessCore.sqToIdx(ar.uci.slice(0, 2));
          to = ChessCore.sqToIdx(ar.uci.slice(2, 4));
        }
        if (from < 0 || to < 0 || from === to) return;
        const p1 = idxToXY(from), p2 = idxToXY(to);
        const x1 = p1.x + sq / 2, y1 = p1.y + sq / 2;
        const x2 = p2.x + sq / 2, y2 = p2.y + sq / 2;
        const dx = x2 - x1, dy = y2 - y1;
        const len = Math.hypot(dx, dy) || 1;
        const ux = dx / len, uy = dy / len;
        const sx = x1 + ux * 10, sy = y1 + uy * 10;
        const ex = x2 - ux * 16, ey = y2 - uy * 16;
        const col = ar.color || "var(--ok)";
        const mkId = "arr-" + col.replace(/[^a-zA-Z0-9]/g, "");
        if (!seenMarkers.has(mkId)) {
          seenMarkers.add(mkId);
          arrowDefs += '<marker id="' + mkId + '" markerWidth="4.2" markerHeight="4.2" refX="2.2" refY="2.1" orient="auto" markerUnits="strokeWidth">' +
            '<path d="M0,0.2 L4,2.1 L0,4 Z" fill="' + esc(col) + '"/></marker>';
        }
        arrows += '<line class="board-arrow" data-arrow-color="' + esc(col) + '" x1="' + sx.toFixed(1) + '" y1="' + sy.toFixed(1) +
          '" x2="' + ex.toFixed(1) + '" y2="' + ey.toFixed(1) + '" stroke="' + esc(col) +
          '" stroke-width="8" stroke-linecap="round" opacity="0.88" marker-end="url(#' + mkId + ')" pointer-events="none"/>';
      });
    }
    const defsHtml = arrowDefs ? "<defs>" + arrowDefs + "</defs>" : "";

    return '<svg class="chessboard-svg" viewBox="0 0 ' + size + " " + size + '" role="img" aria-label="Chessboard">' +
      defsHtml + squares + coords + arrows + "</svg>";
  }

  // =========================================================================
  // Workspace 1: Overview & Elo Leaks
  // =========================================================================
  function getActiveSlice() {
    if (!state.analysis || !state.analysis.slices) return null;
    return state.analysis.slices[state.slice] || state.analysis.slices.all || null;
  }

  function peakFromHistory(arr) {
    if (!Array.isArray(arr) || !arr.length) return null;
    let best = arr[0];
    for (let i = 1; i < arr.length; i++) if (arr[i][1] > best[1]) best = arr[i];
    return best;
  }

  function renderOverview() {
    const sl = getActiveSlice();
    const a = state.analysis;
    if (!sl || !a) return '<div class="state-box">No slice metrics available.</div>';

    const perfs = (a.profile && a.profile.perfs) || {};
    const rh = a.ratingHistory || {};
    const bPeak = peakFromHistory(rh.Blitz);
    const rPeak = peakFromHistory(rh.Rapid);
    const buPeak = peakFromHistory(rh.Bullet);
    const blitzR = (state.liveProfile && Number(state.liveProfile.blitzRating) > 0 ? Number(state.liveProfile.blitzRating) : 0) || (perfs.blitz && perfs.blitz.rating) || 0;
    const rapidR = (perfs.rapid && perfs.rapid.rating) || 0;
    const bulletR = (perfs.bullet && perfs.bullet.rating) || 0;
    const gap = rapidR && blitzR ? rapidR - blitzR : (a.gmRoadmap && a.gmRoadmap.currentSnapshot ? a.gmRoadmap.currentSnapshot.rapidBlitzGap : null);
    const eloProj = computeExpectedElo(a, getDrillProgress(), state.liveProfile);
    const eloStrip = renderExpectedEloSummaryStrip(eloProj);

    // 1. Compact Stat Strip
    const statStrip = '<div class="stat-strip" id="overviewStatStrip">' +
      '<div class="stat-cell"><div class="stat-k">Games Analyzed</div><div class="stat-v">' + fmtInt(sl.games) + '</div><div class="stat-d">' + fmtInt(sl.wins) + "W / " + fmtInt(sl.draws) + "D / " + fmtInt(sl.losses) + "L (" + fmtPct(sl.scorePct, 1) + ")</div></div>" +
      '<div class="stat-cell"><div class="stat-k">Blitz Rating</div><div class="stat-v">' + fmtInt(blitzR || sl.avgRating) + '</div><div class="stat-d">Peak ' + (bPeak ? fmtInt(bPeak[1]) + " (" + bPeak[0].slice(0, 4) + ")" : "-") + "</div></div>" +
      '<div class="stat-cell"><div class="stat-k">Rapid Rating</div><div class="stat-v">' + fmtInt(rapidR) + '</div><div class="stat-d">Peak ' + (rPeak ? fmtInt(rPeak[1]) + " (" + rPeak[0].slice(0, 4) + ")" : "-") + "</div></div>" +
      '<div class="stat-cell"><div class="stat-k">Bullet Rating</div><div class="stat-v">' + fmtInt(bulletR) + '</div><div class="stat-d">Peak ' + (buPeak ? fmtInt(buPeak[1]) + " (" + buPeak[0].slice(0, 4) + ")" : "-") + "</div></div>" +
      '<div class="stat-cell"><div class="stat-k">Accuracy / ACPL</div><div class="stat-v">' + fmtPct(sl.accuracy, 1) + '</div><div class="stat-d">ACPL ' + fmtNum(sl.acpl, 1) + " - Perf " + fmtInt(sl.performanceRating) + "</div></div>" +
      '<div class="stat-cell"><div class="stat-k">Blunders / 100 mv</div><div class="stat-v ' + ((sl.blundersPer100 || 0) > 4 ? "bad" : (sl.blundersPer100 || 0) > 2.5 ? "warn" : "ok") + '">' + fmtNum(sl.blundersPer100, 2) + '</div><div class="stat-d">' + fmtNum(sl.blundersPerGame, 2) + " / game</div></div>" +
      '<div class="stat-cell"><div class="stat-k">Rapid vs Blitz Gap</div><div class="stat-v ' + (gap != null && gap > 80 ? "warn" : "") + '">' + (gap != null ? fmtSigned(gap, 0) : "-") + '</div><div class="stat-d">' + (gap != null && gap > 0 ? "Higher slow-chess ceiling" : "Speed matches calculation") + "</div></div>" +
      "</div>";

    // 2. Quantified Elo Leak Budget
    const leaks = Array.isArray(sl.eloLeaks) ? sl.eloLeaks : [];
    const maxLeakElo = Math.max(1, ...leaks.map(x => Number(x.estimatedEloCost) || 0));
    const totalLeakElo = leaks.reduce((acc, x) => acc + (Number(x.estimatedEloCost) || 0), 0);
    const leakJumpMap = {
      tactical_blindspots: "trainer",
      winning_throws: "trainer",
      time_trouble: "clock",
      opening_leaks: "openings",
      endgame_leaks: "phases",
      tilt_fatigue: "clock",
      tilt_sessions: "clock"
    };
    const leakRowsHtml = leaks.length ? leaks.map(lk => {
      const wPct = Math.max(2, Math.round(((Number(lk.estimatedEloCost) || 0) / maxLeakElo) * 100));
      const targetTab = leakJumpMap[lk.key] || "";
      return '<div class="leak-row' + (targetTab ? " clickable" : "") + '"' + (targetTab ? ' data-jump-tab="' + targetTab + '"' : "") + ">" +
        '<div><strong>' + esc(lk.label) + '</strong><div class="muted" style="font-size:12px;">' + fmtInt(lk.games) + " games (" + fmtPct(lk.pctOfGames, 1) + ")</div></div>" +
        '<div class="leak-bar-cell"><div class="hbar-track"><div class="hbar-fill bad" style="width:' + wPct + '%"></div></div></div>' +
        '<div class="r mono muted">' + fmtPct(lk.lossRate, 1) + " L</div>" +
        '<div class="r mono bad" style="font-weight:700;">-' + fmtInt(lk.estimatedEloCost) + " Elo</div>" +
        "</div>";
    }).join("") : '<div class="muted" style="padding:10px;">No leak breakdown available in this slice.</div>';

    const leakPanel = '<section class="panel" id="eloLeaksPanel">' +
      '<div class="panel-head"><h2>Quantified Elo Leak Budget</h2><span class="panel-sub">Total estimated recoverable leak across categories: <strong class="warn mono">' + fmtInt(totalLeakElo) + ' Elo</strong> (click a row to drill down)</span></div>' +
      '<div style="border:1px solid var(--line);border-radius:6px;background:var(--bg);">' + leakRowsHtml + "</div>" +
      "</section>";

    // 3. Rating Trajectory SVG + Yearly Table
    const rhPanel = renderRatingTrajectoryPanel(rh, sl.yearly || []);

    // 4. Terminations + Opponent Brackets
    const terms = Array.isArray(sl.terminations) ? sl.terminations : [];
    const termTable = '<section class="panel" id="terminationsPanel">' +
      '<div class="panel-head"><h2>Game Terminations</h2><span class="panel-sub">' + fmtInt(sl.games) + " games</span></div>" +
      '<div class="table-wrap"><table><thead><tr><th>Termination</th><th class="r">Games</th><th>W / D / L</th><th class="r">Win</th><th class="r">Draw</th><th class="r">Loss</th></tr></thead><tbody>' +
      (terms.length ? terms.map(t => {
        const tot = (t.wins || 0) + (t.draws || 0) + (t.losses || 0);
        return "<tr><td>" + esc(t.label || t.key) + '</td><td class="r mono">' + fmtInt(tot) + "</td><td>" + wdlBarHtml(t.wins, t.draws, t.losses) +
          '</td><td class="r mono ok">' + fmtInt(t.wins) + '</td><td class="r mono muted">' + fmtInt(t.draws) + '</td><td class="r mono bad">' + fmtInt(t.losses) + "</td></tr>";
      }).join("") : '<tr><td colspan="6" class="muted">No termination records in this slice.</td></tr>') +
      "</tbody></table></div></section>";

    const brackets = Array.isArray(sl.oppBrackets) ? sl.oppBrackets : [];
    const bracketTable = '<section class="panel" id="oppBracketsPanel">' +
      '<div class="panel-head"><h2>Opponent Rating Brackets</h2><span class="panel-sub">Avg opp ' + fmtInt(sl.avgOppRating) + "</span></div>" +
      '<div class="table-wrap"><table><thead><tr><th>Bracket</th><th class="r">Games</th><th>W / D / L</th><th class="r">Win%</th><th class="r">Score%</th></tr></thead><tbody>' +
      (brackets.length ? brackets.map(b =>
        '<tr><td class="mono">' + esc(b.bracket) + '</td><td class="r mono">' + fmtInt(b.games) + "</td><td>" + wdlBarHtml(b.wins, b.draws, b.losses) +
        '</td><td class="r mono">' + fmtPct(b.winPct, 1) + '</td><td class="r mono ' + ((b.scorePct || 0) >= 50 ? "ok" : "bad") + '">' + fmtPct(b.scorePct, 1) + "</td></tr>"
      ).join("") : '<tr><td colspan="5" class="muted">No opponent bracket records in this slice.</td></tr>') +
      "</tbody></table></div></section>";

    return '<div class="stack">' + statStrip + eloStrip + leakPanel + rhPanel + '<div class="grid-2">' + termTable + bracketTable + "</div></div>";
  }

  function renderRatingTrajectoryPanel(rh, yearly) {
    const seriesMeta = [
      { key: "Blitz", color: "var(--series-blue)" },
      { key: "Rapid", color: "var(--ok)" },
      { key: "Bullet", color: "var(--warn)" }
    ];
    const activeSeries = seriesMeta.filter(s => state.ratingSeries[s.key] && Array.isArray(rh[s.key]) && rh[s.key].length);
    let minT = Infinity, maxT = -Infinity, minR = Infinity, maxR = -Infinity;
    const parsedSeries = activeSeries.map(s => {
      const pts = rh[s.key].map(p => {
        const t = Date.parse(p[0]);
        const r = Number(p[1]);
        if (isFinite(t) && isFinite(r)) {
          if (t < minT) minT = t;
          if (t > maxT) maxT = t;
          if (r < minR) minR = r;
          if (r > maxR) maxR = r;
          return { date: p[0], t, r };
        }
        return null;
      }).filter(Boolean);
      return { key: s.key, color: s.color, pts };
    }).filter(s => s.pts.length);

    let chartHtml = '<div class="muted" style="padding:18px 8px;">No rating history points available for the selected time controls.</div>';
    if (parsedSeries.length && minT < maxT) {
      const W = 900, H = 240, padL = 48, padR = 18, padT = 16, padB = 28;
      const rLo = Math.floor((minR - 40) / 100) * 100;
      const rHi = Math.ceil((maxR + 40) / 100) * 100;
      const xOf = t => padL + ((t - minT) / Math.max(1, maxT - minT)) * (W - padL - padR);
      const yOf = r => padT + (1 - (r - rLo) / Math.max(1, rHi - rLo)) * (H - padT - padB);

      let grid = "";
      const steps = 4;
      for (let i = 0; i <= steps; i++) {
        const rv = rLo + ((rHi - rLo) * i) / steps;
        const y = yOf(rv);
        grid += '<line x1="' + padL + '" y1="' + y.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + y.toFixed(1) + '" stroke="var(--line)" stroke-width="1"/>';
        grid += '<text x="' + (padL - 8) + '" y="' + (y + 4).toFixed(1) + '" text-anchor="end" font-size="11" fill="var(--muted)">' + Math.round(rv) + "</text>";
      }

      const startYear = new Date(minT).getUTCFullYear();
      const endYear = new Date(maxT).getUTCFullYear();
      for (let yr = startYear; yr <= endYear; yr++) {
        const yt = Date.UTC(yr, 0, 1);
        if (yt >= minT && yt <= maxT) {
          const x = xOf(yt);
          grid += '<line x1="' + x.toFixed(1) + '" y1="' + padT + '" x2="' + x.toFixed(1) + '" y2="' + (H - padB) + '" stroke="var(--line)" stroke-width="1"/>';
          grid += '<text x="' + x.toFixed(1) + '" y="' + (H - 8) + '" text-anchor="middle" font-size="11" fill="var(--muted)">' + yr + "</text>";
        }
      }

      let lines = "";
      parsedSeries.forEach(s => {
        // Downsample cleanly if > 300 pts so SVG stays crisp and fast
        const step = Math.max(1, Math.floor(s.pts.length / 260));
        const dPts = [];
        let peak = s.pts[0];
        for (let i = 0; i < s.pts.length; i++) {
          if (s.pts[i].r > peak.r) peak = s.pts[i];
          if (i % step === 0 || i === s.pts.length - 1 || s.pts[i] === peak) {
            dPts.push(xOf(s.pts[i].t).toFixed(1) + "," + yOf(s.pts[i].r).toFixed(1));
          }
        }
        lines += '<polyline fill="none" stroke="' + s.color + '" stroke-width="2" points="' + dPts.join(" ") + '"/>';
        const px = xOf(peak.t), py = yOf(peak.r);
        lines += '<circle cx="' + px.toFixed(1) + '" cy="' + py.toFixed(1) + '" r="4" fill="' + s.color + '" stroke="var(--panel)" stroke-width="1.5"/>';
        lines += '<text x="' + Math.min(W - padR - 4, px + 6).toFixed(1) + '" y="' + Math.max(padT + 11, py - 6).toFixed(1) + '" font-size="11" font-weight="600" fill="' + s.color + '">' + peak.r + "</text>";
      });

      chartHtml = '<div class="chart-box" id="ratingChartBox">' +
        '<svg class="chart-svg" id="ratingChartSvg" viewBox="0 0 ' + W + " " + H + '" data-min-t="' + minT + '" data-max-t="' + maxT + '" data-pad-l="' + padL + '" data-pad-r="' + padR + '">' +
        grid + lines +
        '<line id="ratingCrosshair" x1="0" y1="' + padT + '" x2="0" y2="' + (H - padB) + '" stroke="var(--text)" stroke-width="1" stroke-dasharray="3,3" visibility="hidden"/>' +
        "</svg>" +
        '<div class="chart-tooltip" id="ratingTooltip" hidden></div>' +
        "</div>";
    }

    const legend = '<div class="chart-legend">' + seriesMeta.map(s => {
      const hasPts = Array.isArray(rh[s.key]) && rh[s.key].length > 0;
      const on = !!state.ratingSeries[s.key];
      return '<label class="leg-item" style="opacity:' + (hasPts ? (on ? "1" : "0.45") : "0.3") + ';">' +
        '<input type="checkbox" data-rating-toggle="' + s.key + '"' + (on ? " checked" : "") + (hasPts ? "" : " disabled") + ' style="accent-color:' + s.color + ';"/>' +
        '<span class="leg-swatch" style="background:' + s.color + ';"></span>' + s.key + "</label>";
    }).join("") + "</div>";

    const yearTable = yearly.length ? '<div class="table-wrap" style="margin-top:12px;"><table><thead><tr>' +
      '<th>Year</th><th class="r">Games</th><th>W / D / L</th><th class="r">Win%</th><th class="r">Avg Rating</th><th class="r">Peak</th><th class="r">ACPL</th>' +
      "</tr></thead><tbody>" + yearly.map(y =>
        '<tr><td class="mono">' + esc(y.year) + '</td><td class="r mono">' + fmtInt(y.games) + "</td><td>" + wdlBarHtml(y.wins, y.draws, y.losses) +
        '</td><td class="r mono">' + fmtPct(y.winPct, 1) + '</td><td class="r mono">' + fmtInt(y.avgRating) +
        '</td><td class="r mono ok">' + fmtInt(y.peakRating) + '</td><td class="r mono">' + fmtNum(y.acpl, 1) + "</td></tr>"
      ).join("") + "</tbody></table></div>" : "";

    return '<section class="panel" id="ratingTrajectoryPanel">' +
      '<div class="panel-head"><h2>Career Rating Trajectory</h2>' + legend + "</div>" +
      chartHtml + yearTable + "</section>";
  }

  function bindRatingChartHover() {
    const svg = document.getElementById("ratingChartSvg");
    const tip = document.getElementById("ratingTooltip");
    const cross = document.getElementById("ratingCrosshair");
    if (!svg || !tip || !cross || !state.analysis) return;
    const rh = state.analysis.ratingHistory || {};
    const minT = Number(svg.dataset.minT), maxT = Number(svg.dataset.maxT);
    const padL = Number(svg.dataset.padL), padR = Number(svg.dataset.padR);
    const W = 900;

    function nearest(arr, targetT) {
      if (!Array.isArray(arr) || !arr.length) return null;
      let lo = 0, hi = arr.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (Date.parse(arr[mid][0]) < targetT) lo = mid + 1;
        else hi = mid;
      }
      if (lo > 0 && Math.abs(Date.parse(arr[lo - 1][0]) - targetT) < Math.abs(Date.parse(arr[lo][0]) - targetT)) {
        return arr[lo - 1];
      }
      return arr[lo];
    }

    svg.addEventListener("mousemove", ev => {
      const rect = svg.getBoundingClientRect();
      const relX = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * W;
      const clampedX = Math.max(padL, Math.min(W - padR, relX));
      const frac = (clampedX - padL) / Math.max(1, W - padL - padR);
      const t = minT + frac * (maxT - minT);
      cross.setAttribute("x1", clampedX.toFixed(1));
      cross.setAttribute("x2", clampedX.toFixed(1));
      cross.setAttribute("visibility", "visible");

      const lines = [];
      ["Blitz", "Rapid", "Bullet"].forEach(k => {
        if (!state.ratingSeries[k]) return;
        const pt = nearest(rh[k], t);
        if (pt) lines.push("<div><strong>" + esc(k) + ":</strong> " + esc(pt[1]) + ' <span class="muted">(' + esc(pt[0]) + ")</span></div>");
      });
      if (!lines.length) { tip.hidden = true; return; }
      tip.innerHTML = lines.join("");
      tip.hidden = false;
      const leftPx = Math.min(rect.width - tip.offsetWidth - 8, Math.max(8, ev.clientX - rect.left + 12));
      tip.style.left = leftPx + "px";
      tip.style.top = "10px";
    });

    svg.addEventListener("mouseleave", () => {
      cross.setAttribute("visibility", "hidden");
      tip.hidden = true;
    });
  }

  // =========================================================================
  // Workspace 2: Interactive Blunder Trainer
  // =========================================================================
  function normalizePhaseKey(raw) {
    const v = String(raw || "").toLowerCase().trim();
    if (v === "early middlegame" || v === "early_mg") return "early_mid";
    if (v === "late middlegame" || v === "late_mg") return "late_mid";
    return v;
  }

  function normalizePvMoves(pvSan, fallbackMove) {
    if (Array.isArray(pvSan) && pvSan.length) return pvSan;
    if (typeof pvSan === "string" && pvSan.trim()) {
      const toks = pvSan.trim().split(/\s+/).filter(tok => !/^\d+\.+$/.test(tok));
      if (toks.length) return toks;
    }
    return fallbackMove ? [fallbackMove] : [];
  }

  function drillJumpLeaks(d) {
    if (d && Array.isArray(d.jumpLeaks) && d.jumpLeaks.length) return d.jumpLeaks;
    const out = [];
    const ev = Number((d && d.evalBeforeCp) || 0);
    const wd = Number((d && d.winPctDrop) || 0);
    const th = String((d && d.theme) || "").toLowerCase();
    const ph = normalizePhaseKey(d && d.phase);
    const clk = d && d.clockSec != null ? Number(d.clockSec) : null;
    if (ev >= 200 && wd >= 25) out.push("winning_throws");
    if (th === "missed_tactic" || th === "hung_piece" || th === "missed_mate" || th === "allowed_mate" || th === "walked_into_mate") out.push("tactical_blindspots");
    if (clk != null && isFinite(clk) && clk < 30) out.push("time_trouble");
    if (ph === "endgame" || th === "endgame_throw") out.push("endgame_leaks");
    if (ph === "opening" || th === "opening_trap") out.push("opening_leaks");
    if (!out.length) out.push("tactical_blindspots");
    return out;
  }

  function isStage1JumpDrill(d) {
    const leaks = drillJumpLeaks(d);
    return leaks.includes("winning_throws") || leaks.includes("tactical_blindspots") || leaks.includes("time_trouble");
  }

  function matchesDrillFocus(d, focusKey) {
    if (!focusKey || focusKey === "all") return true;
    if (focusKey === "next_jump") return isStage1JumpDrill(d);
    return drillJumpLeaks(d).includes(focusKey);
  }

  function drillStatusRank(d, prog) {
    const p = prog[d.id];
    if (p && (p.status === "review" || (p.nextReviewAt && p.nextReviewAt <= Date.now()))) return 0;
    if (!p) return 1;
    return p.status === "solved" ? 2 : 0;
  }

  function getDrillAnchorMs() {
    let anchorMs = Date.now();
    if (state.gamesObjects.length) {
      let maxTs = 0;
      for (let i = 0; i < state.gamesObjects.length; i++) {
        const ts = state.gamesObjects[i].ts;
        const ms = typeof ts === "number" ? (ts > 1e12 ? ts : ts * 1000) : Date.parse(ts);
        if (isFinite(ms) && ms > maxTs) maxTs = ms;
      }
      if (maxTs > 0) anchorMs = maxTs;
    }
    return anchorMs;
  }

  function matchesActiveSlice(d, anchorMs) {
    if (!d) return false;
    if (state.slice === "blitz" || state.slice === "bullet" || state.slice === "rapid") {
      return String(d.perf || "").toLowerCase() === state.slice;
    }
    if (state.slice === "white" || state.slice === "black") {
      return String(d.color || "").toLowerCase() === state.slice;
    }
    if (state.slice === "recent_12m" || state.slice === "recent_90d") {
      const dMs = Date.parse(d.date || "");
      const days = state.slice === "recent_12m" ? 365 : 90;
      if (isFinite(dMs) && anchorMs - dMs > days * 86400 * 1000) return false;
    }
    return true;
  }

  function filteredDrills(overrideFocus) {
    const all = (state.analysis && Array.isArray(state.analysis.drills)) ? state.analysis.drills : [];
    const prog = getDrillProgress();
    const f = state.drillFilters;
    const focusKey = overrideFocus != null ? overrideFocus : state.drillFocus;
    const anchorMs = getDrillAnchorMs();
    const base = [];
    for (let idx = 0; idx < all.length; idx++) {
      const d = all[idx];
      if (!matchesActiveSlice(d, anchorMs)) continue;
      if (!matchesDrillFocus(d, focusKey)) continue;
      const dTheme = String(d.theme || "").toLowerCase() === "walked_into_mate" ? "allowed_mate" : String(d.theme || "").toLowerCase();
      if (f.theme !== "all" && dTheme !== f.theme) continue;
      if (f.color !== "both" && String(d.color || "").toLowerCase() !== f.color) continue;
      if (f.phase !== "all" && normalizePhaseKey(d.phase) !== f.phase) continue;
      const p = prog[d.id];
      const st = !p ? "unsolved" : (p.status === "solved" ? "solved" : "review");
      if (f.status !== "all" && st !== f.status) continue;
      base.push({ d, idx });
    }
    if (focusKey === "next_jump") {
      base.sort((a, b) => {
        const ra = drillStatusRank(a.d, prog), rb = drillStatusRank(b.d, prog);
        if (ra !== rb) return ra - rb;
        const impA = (Number(a.d.winPctDrop) || 0) + Math.min(600, Number(a.d.cpLoss) || 0) / 25;
        const impB = (Number(b.d.winPctDrop) || 0) + Math.min(600, Number(b.d.cpLoss) || 0) / 25;
        if (Math.abs(impB - impA) > 0.01) return impB - impA;
        return a.idx - b.idx;
      });
    }
    return base.map(x => x.d);
  }

  function selectDrill(drill) {
    if (!drill) return;
    state.activeDrillId = drill.id;
    state.drillFlipped = String(drill.color || "").toLowerCase() === "black";
    state.drillSelectedSq = -1;
    state.drillPendingPromo = null;
    state.drillAttempt = null;
    state.drillMissCount = 0;
    state.drillRevealed = false;
    state.drillHint = false;
    state.drillPvView = null;
  }

  function evaluateDrillMove(drill, mv, st) {
    const diag = ChessCore.diagnoseUserMove(st, mv, drill);
    const oldProj = computeExpectedElo(state.analysis, getDrillProgress(), state.liveProfile);
    if (diag.verdict === "gm" || diag.verdict === "strong") {
      const curProg = recordDrillResult(drill.id, true);
      recordSessionEvent(diag.verdict);
      const newProj = computeExpectedElo(state.analysis, getDrillProgress(), state.liveProfile);
      diag.eloDeltaExact = Math.round((newProj.expectedExact - oldProj.expectedExact) * 10) / 10;
      diag.newExpectedElo = newProj.expectedElo;
      recordEloSnapshot(newProj, false);
      postDrillAttemptToBackend(drill, mv, diag, curProg, newProj);
      state.drillAttempt = diag;
      state.drillRevealed = true;
      return;
    }
    const curProg = recordDrillResult(drill.id, false);
    recordSessionEvent(diag.verdict);
    const newProj = computeExpectedElo(state.analysis, getDrillProgress(), state.liveProfile);
    diag.eloDeltaExact = Math.round((newProj.expectedExact - oldProj.expectedExact) * 10) / 10;
    diag.newExpectedElo = newProj.expectedElo;
    recordEloSnapshot(newProj, false);
    postDrillAttemptToBackend(drill, mv, diag, curProg, newProj);
    state.drillMissCount += 1;
    state.drillAttempt = diag;
    if (state.drillMissCount >= 2) {
      state.drillRevealed = true;
    }
  }

  function buildPvPosition(drill, lineIdx, stepIdx) {
    const lines = Array.isArray(drill.topLines) ? drill.topLines : [];
    const line = lines[lineIdx];
    if (!line) return null;
    const moves = normalizePvMoves(line.pvSan, line.san || line.uci);
    let st = ChessCore.parseFen(drill.fen);
    let lastFrom = -1, lastTo = -1;
    const maxStep = Math.min(stepIdx, moves.length - 1);
    for (let i = 0; i <= maxStep; i++) {
      const applied = ChessCore.applySan(st, moves[i]);
      if (!applied) break;
      st = applied.state;
      lastFrom = applied.move.from;
      lastTo = applied.move.to;
    }
    return { kind: "pv", lineIdx, stepIdx: maxStep, fen: ChessCore.toFen(st), lastFrom, lastTo };
  }

  function getRefutationSequence(drill) {
    const playedSan = drill && drill.playedSan ? drill.playedSan : "";
    const refMoves = (drill && Array.isArray(drill.refutationPvSan) && drill.refutationPvSan.length)
      ? drill.refutationPvSan
      : (state.drillAttempt && Array.isArray(state.drillAttempt.refutationPvSan) ? state.drillAttempt.refutationPvSan : []);
    return playedSan ? [playedSan].concat(refMoves) : refMoves.slice();
  }

  function buildRefutationPosition(drill, stepIdx) {
    const seq = getRefutationSequence(drill);
    if (!seq.length) return null;
    let st = ChessCore.parseFen(drill.fen);
    let lastFrom = -1, lastTo = -1;
    const maxStep = Math.max(0, Math.min(stepIdx, seq.length - 1));
    for (let i = 0; i <= maxStep; i++) {
      const applied = (i === 0 && drill.playedUci) ? ChessCore.applyUci(st, drill.playedUci) : ChessCore.applySan(st, seq[i]);
      if (!applied) break;
      st = applied.state;
      lastFrom = applied.move.from;
      lastTo = applied.move.to;
    }
    return { kind: "refutation", lineIdx: -1, stepIdx: maxStep, fen: ChessCore.toFen(st), lastFrom, lastTo };
  }

  function renderTrainer() {
    const allDrills = (state.analysis && Array.isArray(state.analysis.drills)) ? state.analysis.drills : [];
    const prog = getDrillProgress();
    const sess = getSessionStats();
    const list = filteredDrills();

    // Stage 1 metadata & Elo leaks for Next Elo Jump bar
    const roadmap = (state.analysis && state.analysis.gmRoadmap) || {};
    const stage1 = Array.isArray(roadmap.stages) && roadmap.stages.length ? roadmap.stages[0] : null;
    const allSlice = (state.analysis && state.analysis.slices && state.analysis.slices.all) || getActiveSlice() || {};
    const eloLeaks = Array.isArray(allSlice.eloLeaks) ? allSlice.eloLeaks : [];
    const leakCostMap = {};
    eloLeaks.forEach(lk => { if (lk && lk.key) leakCostMap[lk.key] = Number(lk.estimatedEloCost) || 0; });

    const jumpPool = allDrills.filter(isStage1JumpDrill);
    const jumpMastered = jumpPool.filter(d => prog[d.id] && prog[d.id].status === "solved").length;
    const jumpDue = jumpPool.filter(d => prog[d.id] && (prog[d.id].status === "review" || (prog[d.id].nextReviewAt && prog[d.id].nextReviewAt <= Date.now()))).length;
    const jumpPct = jumpPool.length ? Math.round((jumpMastered / jumpPool.length) * 100) : 0;

    // Select 2 key Stage-1 KPI gates (prefer Blunders/100 and Flagged While Winning)
    const kpiGates = stage1 && Array.isArray(stage1.kpiGates) ? stage1.kpiGates : [];
    const kpiPicked = [];
    const blKpi = kpiGates.find(k => /blunder/i.test(k.metric || ""));
    const flKpi = kpiGates.find(k => /flag/i.test(k.metric || ""));
    if (blKpi) kpiPicked.push({ label: "Blunders/100", cur: blKpi.current, tgt: blKpi.target });
    if (flKpi) kpiPicked.push({ label: "Flagged Winning", cur: flKpi.current, tgt: flKpi.target });
    if (kpiPicked.length < 2) {
      kpiGates.forEach(k => {
        if (kpiPicked.length < 2 && !kpiPicked.some(x => x.cur === k.current && x.tgt === k.target)) {
          kpiPicked.push({ label: k.metric, cur: k.current, tgt: k.target });
        }
      });
    }

    const fromR = stage1 && stage1.fromRating ? String(Math.round(Number(stage1.fromRating))) : "-";
    const toR = stage1 && stage1.toRating ? String(Math.round(Number(stage1.toRating))) : "-";
    const stageTitle = (stage1 && stage1.title) || "Blunder Elimination & Practical Discipline";

    // Live Expected New Elo vs Current Elo projection
    const eloProj = computeExpectedElo(state.analysis, prog, state.liveProfile);
    const snapshots = getEloSnapshots();
    const sparkHtml = renderExpectedEloSparkline(snapshots, eloProj.currentElo, eloProj.targetElo);
    const gainRounded = eloProj.gainedElo;
    const gainPillTxt = eloProj.gainedExact >= 0.05
      ? ("+" + (gainRounded >= 1 ? fmtInt(gainRounded) : fmtNum(eloProj.gainedExact, 1)) + " Elo")
      : "+0 Elo";
    const baseRatio = eloProj.targetElo > 0 ? Math.max(55, Math.min(96, (eloProj.currentElo / eloProj.targetElo) * 100)) : 80;
    const expRatio = eloProj.targetElo > 0 ? Math.max(baseRatio, Math.min(100, (eloProj.expectedExact / eloProj.targetElo) * 100)) : baseRatio;

    const leakEloPillsHtml = eloProj.buckets.map(b => {
      const isAct = state.drillFocus === b.key;
      const earnStr = b.earned >= 0.05 ? ("+" + fmtNum(b.earned, b.earned < 10 ? 1 : 0)) : "+0";
      return '<button type="button" class="elo-leak-pill' + (isAct ? " active" : "") + '" data-leak-elo-filter="' + esc(b.key) + '" title="Filter queue by ' + esc(b.fullLabel) + " (" + b.solvedCount + "/" + b.drillsTotal + ' solved)">' +
        esc(b.label) + ' <span class="lk-earn">' + esc(earnStr) + "</span>/+" + fmtInt(b.cost) + "</button>";
    }).join("");

    const eloBlock = '<section class="side-block" id="expectedEloCard">' +
      '<div class="elo-line">' +
        '<span>Current <strong id="currentEloVal">' + fmtInt(eloProj.currentElo) + "</strong></span>" +
        "<span>&rarr;</span>" +
        '<span>Expected <strong class="ok" id="expectedEloVal">' + fmtInt(eloProj.expectedElo) + "</strong></span>" +
        '<span class="elo-gain-pill' + (eloProj.gainedExact < 0.05 ? " flat" : "") + '" id="expectedEloGainPill">' + esc(gainPillTxt) + "</span>" +
      "</div>" +
      '<div class="elo-sub">Target <span id="targetEloVal">' + fmtInt(eloProj.targetElo) + "</span> &middot; " + jumpMastered + "/" + jumpPool.length + " mastered" +
        (jumpDue ? ' &middot; <span class="warn">' + jumpDue + " due</span>" : "") + "</div>" +
      '<div class="jump-meter" title="Stage 1 jump drills mastered"><div class="jump-meter-fill" style="width:' + jumpPct + '%"></div></div>' +
      '<details class="disclosure" id="eloDetails" data-panel="elo"' + (state.openPanels.elo ? " open" : "") + "><summary>Plan details</summary>" +
        '<div class="disclosure-body" id="nextJumpBanner">' +
          '<div><span class="jump-range">' + esc(fromR) + " &rarr; " + esc(toR) + '</span> <span class="jump-stage-title">' + esc(stageTitle) + "</span></div>" +
          '<div class="jump-kpis">' +
            kpiPicked.map(k => "<span>" + esc(k.label) + ': <strong class="mono">' + esc(k.cur) + '</strong> &rarr; <strong class="ok mono">' + esc(k.tgt) + "</strong></span>").join("") +
          "</div>" +
          '<div class="elo-leak-pills" id="leakEloPills" aria-label="Expected Elo breakdown by leak">' + leakEloPillsHtml + "</div>" +
          sparkHtml +
          '<span class="jump-session" id="sessionSummary">This session: <strong class="ok">' + sess.solved + '</strong> solved &middot; <strong class="warn">' + sess.missedBest + '</strong> missed best &middot; <strong class="bad">' + sess.repeatedBlunders + "</strong> repeated blunders</span>" +
          '<button type="button" class="btn sm" data-jump-tab="roadmap">Full Road to GM</button>' +
        "</div>" +
      "</details>" +
    "</section>";

    // Drill focus options (counts use the shared matchesActiveSlice helper)
    const anchorMs = getDrillAnchorMs();
    const sliceDrills = allDrills.filter(d => matchesActiveSlice(d, anchorMs));

    const focusOptionsHtml = FOCUS_DEFS.map(fd => {
      const cnt = sliceDrills.filter(d => matchesDrillFocus(d, fd.key)).length;
      const eloGain = fd.leakKey && leakCostMap[fd.leakKey] > 0 ? leakCostMap[fd.leakKey] : 0;
      return '<option value="' + fd.key + '"' + (state.drillFocus === fd.key ? " selected" : "") + ">" +
        esc(fd.label) + " (" + fmtInt(cnt) + (eloGain ? ", +" + fmtInt(eloGain) + " Elo" : "") + ")</option>";
    }).join("");

    let active = list.find(d => d.id === state.activeDrillId) || list[0] || null;
    if (active && active.id !== state.activeDrillId) selectDrill(active);

    // Collect distinct themes & phases present
    const themeOptions = [
      ["all", "All Themes"],
      ["hung_piece", "Hung Piece"],
      ["missed_tactic", "Missed Tactic"],
      ["missed_mate", "Missed Mate"],
      ["allowed_mate", "Allowed Mate"],
      ["opening_trap", "Opening Trap"],
      ["endgame_throw", "Endgame Throw"],
      ["king_safety", "King Safety"]
    ];
    const phaseOptions = [
      ["all", "All Phases"],
      ["opening", "Opening"],
      ["early_mid", "Early Middlegame"],
      ["late_mid", "Late Middlegame"],
      ["endgame", "Endgame"]
    ];

    const activeFilters = ["theme", "phase", "status"].filter(k => state.drillFilters[k] !== "all").length + (state.drillFilters.color !== "both" ? 1 : 0);
    const filterBar = '<section class="side-block">' +
      '<div class="focus-row">' +
        '<select class="select" id="drillFocusSel" aria-label="Drill focus">' + focusOptionsHtml + "</select>" +
        '<button type="button" class="btn primary" id="nextUnsolvedBtn">Next drill</button>' +
      "</div>" +
      '<details class="disclosure" id="filterDetails" data-panel="filters"' + (state.openPanels.filters ? " open" : "") + ' style="margin-top:10px;">' +
        "<summary>Filters" + (activeFilters ? " (" + activeFilters + " on)" : "") + "</summary>" +
        '<div class="disclosure-body">' +
          '<div class="filter-grid">' +
            '<select class="select" id="drillThemeSel" aria-label="Filter by tactical theme">' +
              themeOptions.map(o => '<option value="' + o[0] + '"' + (state.drillFilters.theme === o[0] ? " selected" : "") + ">" + o[1] + "</option>").join("") +
            "</select>" +
            '<select class="select" id="drillColorSel" aria-label="Filter by color">' +
              [["both", "Both Colors"], ["white", "As White"], ["black", "As Black"]].map(o => '<option value="' + o[0] + '"' + (state.drillFilters.color === o[0] ? " selected" : "") + ">" + o[1] + "</option>").join("") +
            "</select>" +
            '<select class="select" id="drillPhaseSel" aria-label="Filter by game phase">' +
              phaseOptions.map(p => '<option value="' + p[0] + '"' + (state.drillFilters.phase === p[0] ? " selected" : "") + ">" + p[1] + "</option>").join("") +
            "</select>" +
            '<select class="select" id="drillStatusSel" aria-label="Filter by mastery status">' +
              [["all", "All Status"], ["unsolved", "Unsolved"], ["review", "Needs Review"], ["solved", "Solved"]].map(o => '<option value="' + o[0] + '"' + (state.drillFilters.status === o[0] ? " selected" : "") + ">" + o[1] + "</option>").join("") +
            "</select>" +
          "</div>" +
          '<button type="button" class="btn sm subtle" id="resetDrillsBtn">Reset progress</button>' +
        "</div>" +
      "</details></section>";

    if (!active) {
      return '<div class="trainer-layout">' +
        '<div class="state-box"><strong>No drills match the current focus and filters.</strong>' +
        '<span class="muted">Pick another focus or clear the filters to load your next position.</span>' +
        '<button type="button" class="btn sm" id="clearDrillFiltersBtn">Reset Jump Filters</button></div>' +
        '<aside class="side">' + eloBlock + filterBar + "</aside></div>";
    }

    const displayFen = state.drillPvView ? state.drillPvView.fen : active.fen;
    const st = ChessCore.parseFen(displayFen);
    const legal = !state.drillPvView ? ChessCore.legalMoves(st) : [];
    const highlights = [];
    if (state.drillPvView) {
      if (state.drillPvView.lastFrom >= 0) highlights.push(state.drillPvView.lastFrom);
      if (state.drillPvView.lastTo >= 0) highlights.push(state.drillPvView.lastTo);
    } else if (active.prevUci && active.prevUci.length >= 4) {
      highlights.push(ChessCore.sqToIdx(active.prevUci.slice(0, 2)), ChessCore.sqToIdx(active.prevUci.slice(2, 4)));
    }
    const arrows = [];
    if (!state.drillPvView) {
      if (state.drillAttempt && (state.drillAttempt.verdict === "blunder" || state.drillAttempt.verdict === "suboptimal")) {
        const refUci = state.drillAttempt.arrowUci || "";
        if (refUci.length >= 4) {
          arrows.push({ from: refUci.slice(0, 2), to: refUci.slice(2, 4), color: "var(--bad)" });
        }
      }
      if (state.drillRevealed) {
        if (!arrows.length && active.playedUci && active.playedUci.length >= 4) {
          arrows.push({ from: active.playedUci.slice(0, 2), to: active.playedUci.slice(2, 4), color: "var(--bad)" });
        }
        if (active.bestUci && active.bestUci.length >= 4) {
          arrows.push({ from: active.bestUci.slice(0, 2), to: active.bestUci.slice(2, 4), color: "var(--ok)" });
        }
      }
    }
    const hintSq = (state.drillHint && !state.drillRevealed && !state.drillPvView && active.bestUci)
      ? ChessCore.sqToIdx(active.bestUci.slice(0, 2)) : -1;

    // Eval bar POV: always White perspective for bar height
    const isWhiteTurn = String(active.color || "").toLowerCase() === "white";
    const shownEvalMy = state.drillRevealed ? active.evalBeforeCp : (active.evalBeforeCp != null ? active.evalBeforeCp : 0);
    const whiteCp = isWhiteTurn ? shownEvalMy : -shownEvalMy;
    const whitePct = Math.max(4, Math.min(96, cpToWinPct(whiteCp)));
    const bestLine0 = Array.isArray(active.topLines) && active.topLines[0] ? active.topLines[0] : null;
    const whiteMate = bestLine0 && bestLine0.mate != null ? (isWhiteTurn ? bestLine0.mate : -bestLine0.mate) : null;
    const evalLabel = state.drillRevealed ? fmtEvalCp(whiteCp, whiteMate) : "?";

    const promoHtml = state.drillPendingPromo ? '<div class="promo-overlay">' +
      '<div style="font-weight:600;">Choose promotion piece</div><div class="promo-row">' +
      ["q", "r", "b", "n"].map(pr => {
        const pid = "pc-" + (st.turn === "w" ? "w" + pr.toUpperCase() : "b" + pr.toUpperCase());
        return '<button type="button" class="promo-btn" data-promo="' + pr + '"><svg viewBox="0 0 45 45" width="42" height="42"><use href="#' + pid + '"/></svg></button>';
      }).join("") +
      '</div><button type="button" class="btn sm" id="cancelPromoBtn">Cancel</button></div>' : "";

    const boardHtml = '<div class="board-stage">' +
      '<div class="eval-bar' + (state.drillFlipped ? " flipped" : "") + '" title="Stockfish 19 evaluation">' +
        '<div class="eval-fill" style="height:' + whitePct.toFixed(1) + '%"></div>' +
        '<span class="eval-num ' + (whitePct >= 50 ? "bot" : "top") + '">' + esc(evalLabel) + "</span>" +
      "</div>" +
      '<div class="chessboard-wrap" id="trainerBoard">' +
        renderChessboardSvg({
          fen: displayFen,
          flipped: state.drillFlipped,
          highlights,
          selectedSq: state.drillPvView ? -1 : state.drillSelectedSq,
          legalMoves: legal,
          hintSq,
          arrows,
          interactive: !state.drillPvView
        }) + promoHtml +
      "</div></div>";

    const clkTxt = active.clockSec != null ? (Number(active.clockSec) < 60 ? Number(active.clockSec).toFixed(1) + "s" : fmtClock(active.clockSec)) : "-";
    const boardHead = '<div class="board-head">' +
        '<h2 class="board-title">' + (isWhiteTurn ? "White" : "Black") + " to move (Move " + fmtInt(active.moveNumber) + ") <span>vs " + esc(active.oppName) + " (" + fmtInt(active.oppRating) + ")</span></h2>" +
        '<span class="board-clock ' + (active.clockSec != null && Number(active.clockSec) < 15 ? "bad" : "muted") + '" title="Your clock in this game">' + esc(clkTxt) + "</span>" +
      "</div>" +
      '<div class="board-meta">' +
        "<span>" + esc(active.themeLabel || active.theme) + "</span>" +
        "<span>" + esc(active.opening) + " (" + esc(active.perf) + ", " + esc(active.date) + ")</span>" +
        '<a href="' + esc(active.url || ("https://lichess.org/" + active.gameId + "#" + active.ply)) + '" target="_blank" rel="noopener">Open on Lichess</a>' +
      "</div>";

    const actionRow = '<div class="board-actions">' +
      '<button type="button" class="btn" id="flipBoardBtn">Flip</button>' +
      '<button type="button" class="btn" id="hintDrillBtn"' + (state.drillRevealed ? " disabled" : "") + ">Hint</button>" +
      '<button type="button" class="btn" id="revealDrillBtn"' + (state.drillRevealed ? " disabled" : "") + ">Show best move</button>" +
      '<button type="button" class="btn" id="retryDrillBtn">Reset</button>' +
      (state.drillPvView ? '<button type="button" class="btn primary exit-pv-btn" data-action="exit-pv">Back to drill</button>' : "") +
      "</div>";

    const refSeq = getRefutationSequence(active);
    const refStripHtml = refSeq.length ? '<div class="ref-strip" id="refutationStrip">' +
      '<span class="coach-lbl bad" style="font-size:12px;">Refutation Line:</span>' +
      refSeq.map((mvSan, si) => {
        const isAct = state.drillPvView && state.drillPvView.kind === "refutation" && state.drillPvView.stepIdx === si;
        const prefix = si === 0 ? "You: " : (si === 1 ? "Opp: " : "");
        return '<button type="button" class="pv-mv' + (isAct ? " active" : "") + '" data-ref-step="' + si + '">' + esc(prefix + mvSan) + "</button>";
      }).join("") +
      (state.drillPvView && state.drillPvView.kind === "refutation"
        ? '<span style="margin-left:auto;display:inline-flex;gap:4px;">' +
            '<button type="button" class="btn sm" id="pvPrevBtn">&lt; Prev</button>' +
            '<button type="button" class="btn sm" id="pvNextBtn">Next &gt;</button>' +
            '<button type="button" class="btn sm exit-pv-btn" data-action="exit-pv">Back to Drill Position</button>' +
          "</span>"
        : "") +
      "</div>" : "";

    let feedbackHtml = "";
    const att = state.drillAttempt;
    if (att) {
      if (att.verdict === "gm" || att.verdict === "strong") {
        const eloUnlockHtml = (att.eloDeltaExact != null && att.eloDeltaExact > 0)
          ? '<div><span class="elo-delta-callout" id="solvedEloDelta">(+' + esc(fmtNum(att.eloDeltaExact, 1)) + " Expected Elo unlocked - no new Lichess games needed)</span></div>"
          : "";
        feedbackHtml = '<div class="coach-card ok" id="coachFeedbackCard">' +
          '<div class="coach-head">' +
            '<span class="coach-title ok">' + esc(att.title) + "</span>" +
            '<button type="button" class="btn sm primary" id="coachNextBtn">Next Jump Drill &rarr;</button>' +
          "</div>" +
          eloUnlockHtml +
          (att.detail ? '<div class="coach-row">' + esc(att.detail) + "</div>" : "") +
          '<div class="coach-row"><span class="coach-lbl ok">Why ' + esc(active.bestSan) + " wins:</span>" + esc(att.whyBestWins) + "</div>" +
          '<div class="coach-row"><span class="coach-lbl bad">Why your game move (' + esc(active.playedSan) + ") lost:</span>" + esc(att.whyBlunderFails) + "</div>" +
          '<div class="coach-row"><span class="coach-lbl">Why you missed it in the game:</span>' + esc(att.whyYouMissed) + "</div>" +
          '<div class="coach-habit"><span class="coach-lbl">Check before moving:</span>' + esc(att.habitCue) + "</div>" +
          refStripHtml +
          "</div>";
      } else if (att.verdict === "blunder") {
        feedbackHtml = '<div class="coach-card bad" id="coachFeedbackCard">' +
          '<div class="coach-head">' +
            '<span class="coach-title bad">' + esc(att.title) + "</span>" +
            '<span class="mono bad" style="font-size:12px;">-' + fmtInt(active.cpLoss) + " cp / -" + fmtNum(active.winPctDrop, 1) + "% win</span>" +
          "</div>" +
          '<div class="coach-row"><span class="coach-lbl bad">Why ' + esc(active.playedSan) + " loses:</span>" + esc(att.whyMoveFails) + "</div>" +
          refStripHtml +
          '<div class="coach-row"><span class="coach-lbl">Why you missed it:</span>' + esc(att.whyYouMissed) + "</div>" +
          '<div class="coach-habit"><span class="coach-lbl">Check before moving:</span>' + esc(att.habitCue) + "</div>" +
          '<div class="coach-actions">' +
            (refSeq.length > 1 ? '<button type="button" class="btn sm" id="seeRefutationBtn">See Refutation</button>' : "") +
            (!state.drillRevealed ? '<button type="button" class="btn sm" id="coachHintBtn">Hint (Piece)</button>' : "") +
            (!state.drillRevealed ? '<button type="button" class="btn sm" id="coachRevealBtn">Show Best Move & Why</button>' : "") +
            '<button type="button" class="btn sm primary" id="coachNextBtn">Next Drill &rarr;</button>' +
            '<span class="muted" style="font-size:12px;align-self:center;margin-left:auto;">Click another piece on the board to retry</span>' +
          "</div>" +
          "</div>";
      } else {
        feedbackHtml = '<div class="coach-card ' + esc(att.cls || "warn") + '" id="coachFeedbackCard">' +
          '<div class="coach-head">' +
            '<span class="coach-title ' + esc(att.cls || "warn") + '">' + esc(att.title) + "</span>" +
            (state.drillMissCount >= 2 ? '<span class="muted" style="font-size:12px;">Best move comparison revealed below</span>' : '<span class="muted" style="font-size:12px;">Try again on the board (2nd miss reveals best move)</span>') +
          "</div>" +
          '<div class="coach-row"><span class="coach-lbl">Concrete issue:</span>' + esc(att.whyMoveFails) + "</div>" +
          '<div class="coach-row"><span class="coach-lbl">Why positions like this trip you up:</span>' + esc(att.whyYouMissed) + "</div>" +
          '<div class="coach-habit"><span class="coach-lbl">Check before moving:</span>' + esc(att.habitCue) + "</div>" +
          '<div class="coach-actions">' +
            (!state.drillRevealed ? '<button type="button" class="btn sm" id="coachHintBtn">Hint (Piece)</button>' : "") +
            (!state.drillRevealed ? '<button type="button" class="btn sm" id="coachRevealBtn">Show Best Move & Why</button>' : "") +
            '<button type="button" class="btn sm primary" id="coachNextBtn">Next Drill &rarr;</button>' +
          "</div>" +
          "</div>";
      }
    } else if (!state.drillRevealed) {
      feedbackHtml = '<div class="feedback-box">' +
        'In this game you played <strong class="bad mono">' + esc(active.playedSan) + "</strong> (cost <strong class=\"bad mono\">-" + fmtInt(active.cpLoss) + " cp</strong>, clock <strong class=\"mono\">" + esc(clkTxt) + "</strong>). " +
        "Click a piece on the board to find the winning continuation." +
        (state.drillHint ? ' <span class="ok">Hint: move the piece highlighted in green.</span>' : "") +
        "</div>";
    }

    let solutionHtml = "";
    if (state.drillRevealed) {
      const topLines = Array.isArray(active.topLines) ? active.topLines : [];
      const pvNav = (state.drillPvView && state.drillPvView.kind === "pv") ? '<div style="display:flex;gap:6px;margin-bottom:8px;align-items:center;">' +
        '<button type="button" class="btn sm" id="pvPrevBtn">&lt; Prev</button>' +
        '<button type="button" class="btn sm" id="pvNextBtn">Next &gt;</button>' +
        '<span class="muted mono">Line #' + (state.drillPvView.lineIdx + 1) + ", ply " + (state.drillPvView.stepIdx + 1) + "</span>" +
        '<button type="button" class="btn sm exit-pv-btn" data-action="exit-pv">Back to Drill Position</button>' +
        "</div>" : "";
      const showCompareText = !(att && (att.verdict === "gm" || att.verdict === "strong"));
      const bestWhyTxt = active.whyBestWins || (att && att.whyBestWins) || active.coachingNote || "";
      const blunderWhyTxt = active.whyBlunderFails || (att && att.whyBlunderFails) || "";
      const playedMate = resolvePlayedMate(active);

      solutionHtml = '<div id="bestMovePanel" style="margin-top:14px;">' +
        '<div style="display:flex;flex-wrap:wrap;gap:10px 18px;margin-bottom:8px;font-size:13px;">' +
          '<span>Played: <strong class="bad mono">' + esc(active.playedSan) + "</strong> (" + esc(fmtEvalCp(active.evalAfterCp, playedMate)) + ")</span>" +
          '<span>Best: <strong class="ok mono">' + esc(active.bestSan) + "</strong> (" + esc(fmtEvalCp(active.evalBeforeCp, bestLine0 ? bestLine0.mate : null)) + ")</span>" +
          '<span>Drop: <strong class="warn mono">-' + fmtInt(active.cpLoss) + " cp / -" + fmtNum(active.winPctDrop, 1) + "% win</strong></span>" +
        "</div>" +
        (showCompareText && bestWhyTxt ? '<div class="coach-row" style="margin-bottom:6px;"><span class="coach-lbl ok">Why ' + esc(active.bestSan) + " wins:</span>" + esc(bestWhyTxt) + "</div>" : "") +
        (showCompareText && blunderWhyTxt && !(att && att.verdict === "blunder") ? '<div class="coach-row" style="margin-bottom:8px;"><span class="coach-lbl bad">Why ' + esc(active.playedSan) + " failed:</span>" + esc(blunderWhyTxt) + "</div>" : "") +
        (showCompareText && !(att && att.verdict === "blunder") && refStripHtml ? '<div style="margin-bottom:8px;">' + refStripHtml + "</div>" : "") +
        pvNav +
        '<div style="border:1px solid var(--line);border-radius:6px;">' +
        (topLines.length ? topLines.map((tl, li) => {
          const pv = normalizePvMoves(tl.pvSan, tl.san || tl.uci);
          return '<div class="pv-line">' +
            '<span class="pv-score">#' + (li + 1) + " " + esc(fmtEvalCp(tl.cp, tl.mate)) + "</span>" +
            pv.map((mvSan, si) => {
              const isAct = state.drillPvView && state.drillPvView.kind === "pv" && state.drillPvView.lineIdx === li && state.drillPvView.stepIdx === si;
              return '<button type="button" class="pv-mv' + (isAct ? " active" : "") + '" data-pv="' + li + ":" + si + '">' + esc(mvSan) + "</button>";
            }).join("") +
            "</div>";
        }).join("") : '<div class="pv-line muted">No MultiPV lines stored for this drill.</div>') +
        "</div></div>";
    }

    // Right column: Paginated Drill Queue (default 10/page, URL-synced, compact leak tags)
    const pg = paginate(list, state.drillPage, state.drillPageSize);
    state.drillPage = pg.page;
    const queueHtml = '<section class="side-block" id="drillQueue">' +
      '<h2 class="side-title">Drill Queue <span class="panel-sub">' + fmtInt(list.length) + " drills</span></h2>" +
      '<div class="queue-list">' +
      pg.items.map(d => {
        const p = prog[d.id];
        const mark = !p ? "" : p.status === "solved" ? ' <span class="status-mark ok">solved</span>' : ' <span class="status-mark warn">review</span>';
        const leaks = drillJumpLeaks(d).map(lk => LEAK_SHORT_LABELS[lk] || lk).join(", ");
        return '<div class="drill-item' + (d.id === active.id ? " active" : "") + '" data-drill-id="' + esc(d.id) + '"' + (leaks ? ' title="' + esc(leaks) + '"' : "") + ">" +
          '<div style="min-width:0;">' +
            '<div class="drill-line">' + esc(d.themeLabel || d.theme) + ' <span class="mono muted">' + fmtInt(d.moveNumber) + (d.color === "white" ? ". " : "... ") + esc(d.playedSan) + "</span>" + mark + "</div>" +
            '<div class="drill-sub">' + esc(d.opening) + " &middot; " + esc(d.date) + "</div>" +
          "</div>" +
          '<div class="mono drill-loss">-' + fmtInt(d.cpLoss) + "</div>" +
          "</div>";
      }).join("") +
      "</div>" +
      renderPagerHtml("drills", pg) +
      "</section>";

    return '<div class="trainer-layout">' +
      '<div class="board-col">' + boardHead + boardHtml + actionRow + "</div>" +
      '<aside class="side">' + eloBlock +
        '<section class="side-block" id="coachBlock">' + feedbackHtml + solutionHtml + "</section>" +
        filterBar + queueHtml +
      "</aside></div>";
  }

  // =========================================================================
  // Workspace 3: Openings & Repertoire
  // =========================================================================
  function resolveTreeNode(rootArr, path) {
    let nodes = Array.isArray(rootArr) ? rootArr : [];
    let st = ChessCore.parseFen(START_FEN);
    let lastFrom = -1, lastTo = -1;
    const validPath = [];
    for (let i = 0; i < path.length; i++) {
      const hit = nodes.find(n => n.move === path[i]);
      if (!hit) break;
      const applied = ChessCore.applySan(st, hit.move);
      if (applied) {
        st = applied.state;
        lastFrom = applied.move.from;
        lastTo = applied.move.to;
      }
      validPath.push(hit.move);
      nodes = Array.isArray(hit.children) ? hit.children : [];
    }
    return { children: nodes, fen: ChessCore.toFen(st), lastFrom, lastTo, validPath };
  }

  function renderOpenings() {
    const sl = getActiveSlice();
    if (!sl) return '<div class="state-box">No opening metrics available.</div>';

    const isWhite = state.openSide === "white";
    const rawList = isWhite ? (sl.openingsWhite || []) : (sl.openingsBlack || []);
    const treeRoot = isWhite ? (sl.openingTreeWhite || []) : (sl.openingTreeBlack || []);

    // Top Leaking Lines Spotlight
    const minG = rawList.some(o => o.games >= 10) ? 10 : 3;
    const leaks = rawList.filter(o => o.games >= minG)
      .slice()
      .sort((a, b) => (a.netElo - b.netElo) || (a.scorePct - b.scorePct))
      .slice(0, 5);

    const spotlightHtml = '<section class="panel">' +
      '<div class="panel-head"><h2>Top Leaking Lines (' + (isWhite ? "As White" : "As Black") + ', >=' + minG + ' games)</h2><span class="panel-sub">Sorted by net Elo lost</span></div>' +
      '<div class="table-wrap"><table><thead><tr><th>ECO</th><th>Opening</th><th class="r">Games</th><th class="r">Score%</th><th class="r">Eval @ M12</th><th class="r">Op. Blunder%</th><th class="r">Net Elo</th><th>Sample</th></tr></thead><tbody>' +
      (leaks.length ? leaks.map(o =>
        '<tr><td class="mono muted">' + esc(o.eco) + "</td><td><strong>" + esc(o.name) + '</strong></td><td class="r mono">' + fmtInt(o.games) +
        '</td><td class="r mono ' + (o.scorePct < 45 ? "bad" : "warn") + '">' + fmtPct(o.scorePct, 1) +
        '</td><td class="r mono ' + ((o.avgEvalM12 || 0) < -80 ? "bad" : "") + '">' + fmtEvalCp(o.avgEvalM12) +
        '</td><td class="r mono">' + fmtPct(o.openingBlunderPct, 1) +
        '</td><td class="r mono ' + (o.netElo < 0 ? "bad" : "ok") + '">' + fmtSigned(o.netElo, 0) +
        '</td><td>' + (o.sampleGameId ? '<a href="https://lichess.org/' + esc(o.sampleGameId) + '" target="_blank" rel="noopener">Game</a>' : "-") + "</td></tr>"
      ).join("") : '<tr><td colspan="8" class="muted">Not enough repeated games in this slice to flag leaking lines.</td></tr>') +
      "</tbody></table></div></section>";

    // Interactive Opening Tree + Mini-board
    const tr = resolveTreeNode(treeRoot, state.treePath);
    state.treePath = tr.validPath;
    const totalNodeGames = tr.children.reduce((acc, c) => acc + (c.games || 0), 0) || 1;
    const crumbsHtml = '<div class="crumbs">' +
      '<button type="button" class="crumb-btn" data-tree-cut="0">Start</button>' +
      tr.validPath.map((mv, idx) =>
        '<span class="muted">&gt;</span><button type="button" class="crumb-btn" data-tree-cut="' + (idx + 1) + '">' +
        (idx % 2 === 0 ? Math.floor(idx / 2) + 1 + ". " : Math.floor(idx / 2) + 1 + "... ") + esc(mv) + "</button>"
      ).join("") +
      (tr.validPath.length ? '<button type="button" class="btn sm subtle" style="margin-left:auto;" data-tree-cut="' + (tr.validPath.length - 1) + '">Back</button>' : "") +
      "</div>";

    const treeHtml = '<section class="panel">' +
      '<div class="panel-head"><h2>Interactive Opening Tree (' + (isWhite ? "White" : "Black") + ')</h2><span class="panel-sub">Click any continuation to step deeper</span></div>' +
      crumbsHtml +
      '<div class="tree-layout">' +
        '<div class="mini-board-col"><div class="chessboard-wrap">' +
          renderChessboardSvg({
            fen: tr.fen,
            flipped: !isWhite,
            highlights: tr.lastFrom >= 0 ? [tr.lastFrom, tr.lastTo] : [],
            interactive: false
          }) +
        "</div></div>" +
        '<div class="table-wrap"><table><thead><tr><th>Move</th><th class="r">Games</th><th class="r">Share</th><th>W / D / L</th><th class="r">Win%</th><th class="r">Eval @ M12</th></tr></thead><tbody>' +
        (tr.children.length ? tr.children.map(ch => {
          const wp = ch.games ? (ch.wins / ch.games) * 100 : 0;
          const share = (ch.games / totalNodeGames) * 100;
          return '<tr class="clickable" data-tree-push="' + esc(ch.move) + '">' +
            '<td class="mono" style="font-weight:700;">' + esc(ch.move) + "</td>" +
            '<td class="r mono">' + fmtInt(ch.games) + "</td>" +
            '<td class="r mono muted">' + fmtPct(share, 1) + "</td>" +
            "<td>" + wdlBarHtml(ch.wins, ch.draws, ch.losses) + "</td>" +
            '<td class="r mono ' + (wp >= 50 ? "ok" : "bad") + '">' + fmtPct(wp, 1) + "</td>" +
            '<td class="r mono">' + fmtEvalCp(ch.avgEvalM12) + "</td></tr>";
        }).join("") : '<tr><td colspan="6" class="muted">Leaf reached. Use Back or Start to explore another branch.</td></tr>') +
        "</tbody></table></div></div></section>";

    // Filter + Sort + Paginate Openings Table
    const q = state.openSearch.trim().toLowerCase();
    let list = rawList.filter(o => !q || String(o.name || "").toLowerCase().includes(q) || String(o.eco || "").toLowerCase().includes(q));
    list = list.slice().sort((a, b) => {
      if (state.openSort === "worst_win") return (a.winPct - b.winPct) || (b.games - a.games);
      if (state.openSort === "best_win") return (b.winPct - a.winPct) || (b.games - a.games);
      if (state.openSort === "worst_eval") return ((a.avgEvalM12 == null ? 9999 : a.avgEvalM12) - (b.avgEvalM12 == null ? 9999 : b.avgEvalM12));
      if (state.openSort === "net_elo") return (a.netElo - b.netElo);
      return b.games - a.games;
    });
    const pg = paginate(list, state.openPage, state.openPageSize);
    state.openPage = pg.page;

    const controls = '<div class="filter-bar">' +
      '<button type="button" class="btn sm' + (isWhite ? " active" : "") + '" data-open-side="white">As White (' + fmtInt((sl.openingsWhite || []).length) + ")</button>" +
      '<button type="button" class="btn sm' + (!isWhite ? " active" : "") + '" data-open-side="black">As Black (' + fmtInt((sl.openingsBlack || []).length) + ")</button>" +
      '<input type="search" class="input" id="openSearchInput" value="' + esc(state.openSearch) + '" placeholder="Search ECO or opening name..."/>' +
      '<select class="select" id="openSortSel" aria-label="Sort openings">' +
        [["games", "Sort: Most Games"], ["worst_win", "Sort: Worst Win%"], ["worst_eval", "Sort: Worst Move-12 Eval"], ["net_elo", "Sort: Net Elo Lost"], ["best_win", "Sort: Best Win%"]].map(o =>
          '<option value="' + o[0] + '"' + (state.openSort === o[0] ? " selected" : "") + ">" + o[1] + "</option>"
        ).join("") +
      "</select></div>";

    const fullTable = '<section class="panel">' +
      '<div class="panel-head"><h2>Full Repertoire Ledger</h2><span class="panel-sub">' + fmtInt(list.length) + " openings</span></div>" +
      controls +
      '<div class="table-wrap"><table><thead><tr>' +
      '<th>ECO</th><th>Opening</th><th class="r">Games</th><th>W / D / L</th><th class="r">Score%</th><th class="r">Avg Opp</th><th class="r">Perf</th><th class="r">Eval @ M12</th><th class="r">Op. Bl%</th><th class="r">Net Elo</th><th>Sample</th>' +
      "</tr></thead><tbody>" +
      (pg.items.length ? pg.items.map(o =>
        '<tr><td class="mono muted">' + esc(o.eco) + "</td><td>" + esc(o.name) + '</td><td class="r mono">' + fmtInt(o.games) +
        "</td><td>" + wdlBarHtml(o.wins, o.draws, o.losses) +
        '</td><td class="r mono ' + (o.scorePct >= 50 ? "ok" : "bad") + '">' + fmtPct(o.scorePct, 1) +
        '</td><td class="r mono muted">' + fmtInt(o.avgOpp) +
        '</td><td class="r mono">' + fmtInt(o.perf) +
        '</td><td class="r mono">' + fmtEvalCp(o.avgEvalM12) +
        '</td><td class="r mono">' + fmtPct(o.openingBlunderPct, 1) +
        '</td><td class="r mono ' + (o.netElo >= 0 ? "ok" : "bad") + '">' + fmtSigned(o.netElo, 0) +
        '</td><td>' + (o.sampleGameId ? '<a href="https://lichess.org/' + esc(o.sampleGameId) + '" target="_blank" rel="noopener">View</a>' : "-") + "</td></tr>"
      ).join("") : '<tr><td colspan="11" class="muted">No openings match your filter.</td></tr>') +
      "</tbody></table></div>" +
      renderPagerHtml("openings", pg) +
      "</section>";

    return '<div class="stack">' + spotlightHtml + treeHtml + fullTable + "</div>";
  }

  // =========================================================================
  // Workspace 4: Phases, Tactics & Endgames
  // =========================================================================
  function renderPhases() {
    const sl = getActiveSlice();
    if (!sl) return '<div class="state-box">No phase metrics available.</div>';

    const phases = Array.isArray(sl.phases) ? sl.phases : [];
    const maxBl = Math.max(1, ...phases.map(p => Number(p.blundersPer100) || 0));
    const phaseBars = phases.map(p => {
      const blW = Math.round(((Number(p.blundersPer100) || 0) / maxBl) * 100);
      const accW = Math.max(0, Math.min(100, Number(p.accuracy) || 0));
      return '<div style="padding:10px 12px;border-bottom:1px solid var(--line);">' +
        '<div style="display:flex;justify-content:space-between;margin-bottom:6px;"><strong>' + esc(p.label) + '</strong><span class="mono muted">' + fmtInt(p.moves) + " moves | Acc " + fmtPct(p.accuracy, 1) + " | ACPL " + fmtNum(p.acpl, 1) + "</span></div>" +
        '<div style="display:grid;grid-template-columns:110px minmax(0,1fr) 64px;gap:8px;align-items:center;font-size:12px;margin-bottom:4px;">' +
          '<span class="muted">Accuracy</span><div class="hbar-track"><div class="hbar-fill ok" style="width:' + accW.toFixed(1) + '%"></div></div><span class="r mono">' + fmtPct(p.accuracy, 1) + "</span></div>" +
        '<div style="display:grid;grid-template-columns:110px minmax(0,1fr) 64px;gap:8px;align-items:center;font-size:12px;">' +
          '<span class="muted">Blunders/100</span><div class="hbar-track"><div class="hbar-fill bad" style="width:' + blW + '%"></div></div><span class="r mono bad">' + fmtNum(p.blundersPer100, 1) + "</span></div>" +
        "</div>";
    }).join("");

    const phasePanel = '<section class="panel">' +
      '<div class="panel-head"><h2>4-Phase Accuracy & Error Rate</h2><span class="panel-sub">Opening, Early MG, Late MG, Endgame</span></div>' +
      '<div style="border:1px solid var(--line);border-radius:6px;background:var(--bg);margin-bottom:12px;">' + (phaseBars || '<div class="muted" style="padding:10px;">No phase data.</div>') + "</div>" +
      '<div class="table-wrap"><table><thead><tr><th>Phase</th><th class="r">Moves</th><th class="r">Accuracy</th><th class="r">ACPL</th><th class="r">Blunders/100</th><th class="r">Mistakes/100</th><th class="r">Inacc/100</th></tr></thead><tbody>' +
      phases.map(p =>
        "<tr><td>" + esc(p.label) + '</td><td class="r mono">' + fmtInt(p.moves) + '</td><td class="r mono ok">' + fmtPct(p.accuracy, 1) +
        '</td><td class="r mono">' + fmtNum(p.acpl, 1) + '</td><td class="r mono bad">' + fmtNum(p.blundersPer100, 2) +
        '</td><td class="r mono warn">' + fmtNum(p.mistakesPer100, 2) + '</td><td class="r mono muted">' + fmtNum(p.inaccuraciesPer100, 2) + "</td></tr>"
      ).join("") +
      "</tbody></table></div></section>";

    const motifs = Array.isArray(sl.motifs) ? sl.motifs : [];
    const maxMotif = Math.max(1, ...motifs.map(m => Number(m.count) || 0));
    const motifPanel = '<section class="panel">' +
      '<div class="panel-head"><h2>Tactical Motif Leak Breakdown</h2><span class="panel-sub">Click any motif to launch filtered Blunder Trainer drills</span></div>' +
      '<div style="border:1px solid var(--line);border-radius:6px;background:var(--bg);">' +
      (motifs.length ? motifs.map(m => {
        const w = Math.max(3, Math.round(((Number(m.count) || 0) / maxMotif) * 100));
        return '<div class="leak-row clickable" data-jump-motif="' + esc(m.key) + '">' +
          "<div><strong>" + esc(m.label) + "</strong></div>" +
          '<div class="leak-bar-cell"><div class="hbar-track"><div class="hbar-fill warn" style="width:' + w + '%"></div></div></div>' +
          '<div class="r mono">' + fmtInt(m.count) + " (" + fmtPct(m.pct, 1) + ")</div>" +
          '<div class="r"><span class="btn sm">Drill</span></div>' +
          "</div>";
      }).join("") : '<div class="muted" style="padding:10px;">No tactical motif counts recorded in this slice.</div>') +
      "</div></section>";

    const endgames = Array.isArray(sl.endgames) ? sl.endgames : [];
    const egPanel = '<section class="panel">' +
      '<div class="panel-head"><h2>Endgame Conversion & Defensive Save Matrix</h2><span class="panel-sub">Conversion when >= +2.0 ahead vs Save% when <= -2.0 behind</span></div>' +
      '<div class="table-wrap"><table><thead><tr><th>Endgame Type</th><th class="r">Games</th><th>W / D / L</th><th class="r">Win%</th><th class="r">Conversion (+2.0)</th><th class="r">Save (-2.0)</th></tr></thead><tbody>' +
      (endgames.length ? endgames.map(e => {
        const cCls = e.conversionWhenAheadPct == null ? "muted" : (e.conversionWhenAheadPct >= 75 ? "ok" : e.conversionWhenAheadPct < 55 ? "bad" : "warn");
        const sCls = e.saveWhenBehindPct == null ? "muted" : (e.saveWhenBehindPct >= 25 ? "ok" : "muted");
        return "<tr><td><strong>" + esc(e.type) + '</strong></td><td class="r mono">' + fmtInt(e.games) + "</td><td>" + wdlBarHtml(e.wins, e.draws, e.losses) +
          '</td><td class="r mono">' + fmtPct(e.winPct, 1) +
          '</td><td class="r mono ' + cCls + '">' + fmtPct(e.conversionWhenAheadPct, 1) +
          '</td><td class="r mono ' + sCls + '">' + fmtPct(e.saveWhenBehindPct, 1) + "</td></tr>";
      }).join("") : '<tr><td colspan="6" class="muted">No endgame breakdown available in this slice.</td></tr>') +
      "</tbody></table></div></section>";

    return '<div class="stack">' + phasePanel + '<div class="grid-2">' + motifPanel + egPanel + "</div></div>";
  }

  // =========================================================================
  // Workspace 5: Clock, Tilt & Psychology
  // =========================================================================
  function renderSimpleLineChart(items, xKey, seriesA, seriesB, opts) {
    if (!items.length) return '<div class="muted" style="padding:12px;">No data points in this slice.</div>';
    const W = (opts && opts.width) || 540, H = (opts && opts.height) || 200;
    const padL = 42, padR = 42, padT = 16, padB = 30;
    const maxA = Math.max(10, ...items.map(d => Number(d[seriesA.key]) || 0));
    const maxB = seriesB ? Math.max(10, ...items.map(d => Number(d[seriesB.key]) || 0)) : 100;
    const stepX = items.length > 1 ? (W - padL - padR) / (items.length - 1) : 0;
    const xOf = i => items.length > 1 ? padL + i * stepX : (padL + W - padR) / 2;
    const yA = v => padT + (1 - Math.min(1, Math.max(0, (Number(v) || 0) / maxA))) * (H - padT - padB);
    const yB = v => padT + (1 - Math.min(1, Math.max(0, (Number(v) || 0) / maxB))) * (H - padT - padB);

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const y = padT + ((H - padT - padB) * i) / 4;
      const vA = maxA * (1 - i / 4);
      grid += '<line x1="' + padL + '" y1="' + y.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + y.toFixed(1) + '" stroke="var(--line)" stroke-width="1"/>';
      grid += '<text x="' + (padL - 6) + '" y="' + (y + 4).toFixed(1) + '" text-anchor="end" font-size="10.5" fill="' + seriesA.color + '">' + vA.toFixed(0) + (seriesA.suffix || "") + "</text>";
      if (seriesB) {
        const vB = maxB * (1 - i / 4);
        grid += '<text x="' + (W - padR + 6) + '" y="' + (y + 4).toFixed(1) + '" text-anchor="start" font-size="10.5" fill="' + seriesB.color + '">' + vB.toFixed(0) + (seriesB.suffix || "") + "</text>";
      }
    }

    const ptsA = items.map((d, i) => xOf(i).toFixed(1) + "," + yA(d[seriesA.key]).toFixed(1)).join(" ");
    let body = '<polyline fill="none" stroke="' + seriesA.color + '" stroke-width="2.2" points="' + ptsA + '"/>';
    if (seriesB) {
      const ptsB = items.map((d, i) => xOf(i).toFixed(1) + "," + yB(d[seriesB.key]).toFixed(1)).join(" ");
      body += '<polyline fill="none" stroke="' + seriesB.color + '" stroke-width="2" stroke-dasharray="5,3" points="' + ptsB + '"/>';
    }

    items.forEach((d, i) => {
      const x = xOf(i);
      body += '<circle cx="' + x.toFixed(1) + '" cy="' + yA(d[seriesA.key]).toFixed(1) + '" r="3.5" fill="' + seriesA.color + '"><title>' + esc(d[xKey]) + ": " + seriesA.label + " " + fmtNum(d[seriesA.key], 1) + (seriesA.suffix || "") + "</title></circle>";
      if (seriesB) {
        body += '<circle cx="' + x.toFixed(1) + '" cy="' + yB(d[seriesB.key]).toFixed(1) + '" r="3.5" fill="' + seriesB.color + '"><title>' + esc(d[xKey]) + ": " + seriesB.label + " " + fmtNum(d[seriesB.key], 1) + (seriesB.suffix || "") + "</title></circle>";
      }
      body += '<text x="' + x.toFixed(1) + '" y="' + (H - 8) + '" text-anchor="middle" font-size="10.5" fill="var(--muted)">' + esc(d[xKey]) + "</text>";
    });

    const leg = '<div class="chart-legend" style="margin-bottom:6px;">' +
      '<span class="leg-item"><span class="leg-swatch" style="background:' + seriesA.color + ';"></span>' + esc(seriesA.label) + "</span>" +
      (seriesB ? '<span class="leg-item"><span class="leg-swatch" style="background:' + seriesB.color + ';"></span>' + esc(seriesB.label) + "</span>" : "") +
      "</div>";
    return leg + '<svg class="chart-svg" viewBox="0 0 ' + W + " " + H + '">' + grid + body + "</svg>";
  }

  function renderClockTilt() {
    const sl = getActiveSlice();
    if (!sl) return '<div class="state-box">No clock/psychology metrics available.</div>';

    const clk = Array.isArray(sl.clockBuckets) ? sl.clockBuckets : [];
    const clockPanel = '<section class="panel">' +
      '<div class="panel-head"><h2>Clock Pressure Curve</h2><span class="panel-sub">Blunder% and ACPL as remaining time drops</span></div>' +
      renderSimpleLineChart(clk, "bucket",
        { key: "blunderPct", label: "Blunder%", color: "var(--bad)", suffix: "%" },
        { key: "acpl", label: "ACPL", color: "var(--accent)", suffix: "" },
        { width: 760, height: 210 }
      ) +
      '<div class="table-wrap" style="margin-top:10px;"><table><thead><tr><th>Clock Left</th><th class="r">Moves</th><th class="r">Blunder%</th><th class="r">ACPL</th><th class="r">Avg Think</th></tr></thead><tbody>' +
      clk.map(c =>
        '<tr><td class="mono">' + esc(c.bucket) + '</td><td class="r mono">' + fmtInt(c.moves) +
        '</td><td class="r mono ' + (c.blunderPct >= 8 ? "bad" : c.blunderPct >= 5 ? "warn" : "") + '">' + fmtPct(c.blunderPct, 1) +
        '</td><td class="r mono">' + fmtNum(c.acpl, 1) + '</td><td class="r mono muted">' + fmtNum(c.avgThinkSec, 1) + "s</td></tr>"
      ).join("") +
      "</tbody></table></div></section>";

    const fl = sl.flaggingStats || {};
    const flTot = Math.max(1, fl.flaggedTotal || 0);
    const flWinPct = ((fl.flaggedWhileWinning || 0) / flTot) * 100;
    const flEqPct = ((fl.flaggedWhileEqual || 0) / flTot) * 100;
    const flLosPct = ((fl.flaggedWhileLosing || 0) / flTot) * 100;
    const flagPanel = '<section class="panel">' +
      '<div class="panel-head"><h2>Flagging Autopsy</h2><span class="panel-sub">Total flagged: ' + fmtInt(fl.flaggedTotal) + " vs Opponent flagged: " + fmtInt(fl.oppFlaggedTotal) + "</span></div>" +
      '<div class="wdl-bar" style="height:14px;margin-bottom:10px;">' +
        '<div style="width:' + flWinPct.toFixed(1) + '%;background:var(--bad);" title="Flagged while winning >= +2.0"></div>' +
        '<div style="width:' + flEqPct.toFixed(1) + '%;background:var(--warn);" title="Flagged while equal"></div>' +
        '<div style="width:' + flLosPct.toFixed(1) + '%;background:var(--neutral);" title="Flagged while losing"></div>' +
      "</div>" +
      '<div class="table-wrap"><table><thead><tr><th>State at Flag</th><th class="r">Games</th><th class="r">Share of Flags</th></tr></thead><tbody>' +
        '<tr><td><strong class="bad">Winning (&gt;= +2.0)</strong></td><td class="r mono bad">' + fmtInt(fl.flaggedWhileWinning) + '</td><td class="r mono bad">' + fmtPct(flWinPct, 1) + "</td></tr>" +
        '<tr><td>Equal (-2.0 to +2.0)</td><td class="r mono warn">' + fmtInt(fl.flaggedWhileEqual) + '</td><td class="r mono">' + fmtPct(flEqPct, 1) + "</td></tr>" +
        '<tr><td>Losing (&lt;= -2.0)</td><td class="r mono muted">' + fmtInt(fl.flaggedWhileLosing) + '</td><td class="r mono muted">' + fmtPct(flLosPct, 1) + "</td></tr>" +
        '<tr><td>Opponent Flagged (Your Wins)</td><td class="r mono ok">' + fmtInt(fl.oppFlaggedTotal) + '</td><td class="r mono muted">-</td></tr>' +
      "</tbody></table></div></section>";

    const sess = Array.isArray(sl.sessionCurve) ? sl.sessionCurve : [];
    const sessPanel = '<section class="panel">' +
      '<div class="panel-head"><h2>Session Fatigue Curve</h2><span class="panel-sub">Win% and Blunders/100 by game # in session</span></div>' +
      renderSimpleLineChart(sess, "gameNum",
        { key: "winPct", label: "Win%", color: "var(--ok)", suffix: "%" },
        { key: "blundersPer100", label: "Blunders/100", color: "var(--bad)", suffix: "" }
      ) +
      '<div class="table-wrap" style="margin-top:8px;"><table><thead><tr><th>Session Game</th><th class="r">Games</th><th class="r">Win%</th><th class="r">Blunders/100</th></tr></thead><tbody>' +
      sess.map(s =>
        '<tr><td class="mono">' + esc(s.gameNum) + '</td><td class="r mono">' + fmtInt(s.games) +
        '</td><td class="r mono ' + (s.winPct >= 50 ? "ok" : "bad") + '">' + fmtPct(s.winPct, 1) +
        '</td><td class="r mono">' + fmtNum(s.blundersPer100, 1) + "</td></tr>"
      ).join("") + "</tbody></table></div></section>";

    const tilt = Array.isArray(sl.tiltByStreak) ? sl.tiltByStreak : [];
    const rem = sl.rematchStats || {};
    const remDelta = (rem.rematchWinPct || 0) - (rem.freshWinPct || 0);
    const tiltPanel = '<section class="panel">' +
      '<div class="panel-head"><h2>Tilt Cascade & Rematch Effect</h2><span class="panel-sub">After 0, 1, 2, 3+ consecutive losses</span></div>' +
      renderSimpleLineChart(tilt, "streak",
        { key: "winPct", label: "Win%", color: "var(--accent)", suffix: "%" },
        { key: "blundersPer100", label: "Blunders/100", color: "var(--warn)", suffix: "" }
      ) +
      '<div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin-top:10px;padding:8px 10px;border:1px solid var(--line);border-radius:6px;background:var(--bg);font-size:12.5px;">' +
        '<div><div class="muted">Fresh Opponent</div><div class="mono" style="font-size:15px;font-weight:700;">' + fmtPct(rem.freshWinPct, 1) + '</div><div class="muted">' + fmtInt(rem.freshGames) + " games</div></div>" +
        '<div><div class="muted">Immediate Rematch</div><div class="mono" style="font-size:15px;font-weight:700;">' + fmtPct(rem.rematchWinPct, 1) + '</div><div class="muted">' + fmtInt(rem.rematchGames) + " games</div></div>" +
        '<div><div class="muted">Rematch Delta</div><div class="mono ' + (remDelta >= 0 ? "ok" : "bad") + '" style="font-size:15px;font-weight:700;">' + fmtSigned(remDelta, 1) + '%</div><div class="muted">' + (remDelta < -3 ? "Rematches leak Elo" : "Neutral rematch split") + "</div></div>" +
      "</div></section>";

    // Circadian SAST UTC+2
    const hrs = Array.isArray(sl.hourOfDaySast) ? sl.hourOfDaySast : [];
    const maxHrG = Math.max(1, ...hrs.map(h => h.games || 0));
    const hrBars = hrs.map((h, i) => {
      const bx = 26 + i * 32;
      const bh = Math.max(4, Math.round(((h.games || 0) / maxHrG) * 110));
      const col = h.games < 5 ? "var(--line-strong)" : (h.winPct >= 52 ? "var(--ok)" : h.winPct <= 46 ? "var(--bad)" : "var(--accent)");
      const hh = (h.hour < 10 ? "0" : "") + h.hour;
      return '<g><rect x="' + bx + '" y="' + (126 - bh) + '" width="24" height="' + bh + '" rx="2" fill="' + col + '"><title>' +
        hh + ":00 SAST - " + h.games + " games, Win " + fmtPct(h.winPct, 1) + ", ACPL " + fmtNum(h.acpl, 1) + "</title></rect>" +
        '<text x="' + (bx + 12) + '" y="144" text-anchor="middle" font-size="10" fill="var(--muted)">' + hh + "</text></g>";
    }).join("");

    const dows = Array.isArray(sl.dayOfWeekSast) ? sl.dayOfWeekSast : [];
    const circPanel = '<section class="panel">' +
      '<div class="panel-head"><h2>Circadian Performance (24h SAST, UTC+2)</h2><span class="panel-sub">Bar height = volume | Green &gt;=52% win, Blue 47-51%, Red &lt;=46%</span></div>' +
      '<svg class="chart-svg" viewBox="0 0 800 156">' + hrBars + "</svg>" +
      '<div class="table-wrap" style="margin-top:12px;"><table><thead><tr><th>Day (SAST)</th><th class="r">Games</th><th class="r">Win%</th><th class="r">ACPL</th></tr></thead><tbody>' +
      dows.map(d =>
        "<tr><td>" + esc(d.day) + '</td><td class="r mono">' + fmtInt(d.games) +
        '</td><td class="r mono ' + (d.winPct >= 50 ? "ok" : "bad") + '">' + fmtPct(d.winPct, 1) +
        '</td><td class="r mono">' + fmtNum(d.acpl, 1) + "</td></tr>"
      ).join("") + "</tbody></table></div></section>";

    return '<div class="stack">' + clockPanel + flagPanel + '<div class="grid-2">' + sessPanel + tiltPanel + "</div>" + circPanel + "</div>";
  }

  // =========================================================================
  // Workspace 6: Road to GM
  // =========================================================================
  function renderRoadmap() {
    const rm = state.analysis && state.analysis.gmRoadmap;
    if (!rm) return '<div class="state-box">No Road to GM plan found in this dataset.</div>';

    const snap = rm.currentSnapshot || {};
    const stages = Array.isArray(rm.stages) ? rm.stages : [];
    if (state.roadmapStage >= stages.length) state.roadmapStage = 0;
    const eloProj = computeExpectedElo(state.analysis, getDrillProgress(), state.liveProfile);
    const eloStrip = renderExpectedEloSummaryStrip(eloProj);

    const diagPanel = '<section class="panel">' +
      '<div class="panel-head"><h2>Executive Diagnosis</h2><span class="panel-sub">Estimated FIDE classical equivalent: <strong class="mono">' + fmtInt(snap.estimatedFideEquivalent) + "</strong></span></div>" +
      '<div style="margin-bottom:12px;font-size:14px;">' + esc(snap.diagnosisHeadline || "") + "</div>" +
      '<div class="stat-strip" style="grid-template-columns:repeat(5,minmax(0,1fr));margin-bottom:12px;">' +
        '<div class="stat-cell"><div class="stat-k">Blitz</div><div class="stat-v">' + fmtInt(snap.blitzRating) + "</div></div>" +
        '<div class="stat-cell"><div class="stat-k">Rapid</div><div class="stat-v">' + fmtInt(snap.rapidRating) + "</div></div>" +
        '<div class="stat-cell"><div class="stat-k">Bullet</div><div class="stat-v">' + fmtInt(snap.bulletRating) + "</div></div>" +
        '<div class="stat-cell"><div class="stat-k">Puzzle</div><div class="stat-v">' + fmtInt(snap.puzzleRating) + "</div></div>" +
        '<div class="stat-cell"><div class="stat-k">Rapid - Blitz Gap</div><div class="stat-v warn">' + fmtSigned(snap.rapidBlitzGap, 0) + "</div></div>" +
      "</div>" +
      '<div class="table-wrap"><table><thead><tr><th>Ranked Elo Leak</th><th class="r">Games</th><th class="r">Est. Gain</th><th>Now</th><th>Target</th><th>Concrete Action</th></tr></thead><tbody>' +
      (Array.isArray(snap.topLeaksRanked) && snap.topLeaksRanked.length ? snap.topLeaksRanked.map(lk =>
        "<tr><td><strong>" + esc(lk.label) + '</strong></td><td class="r mono">' + fmtInt(lk.gamesAffected) +
        '</td><td class="r mono ok">+' + fmtInt(lk.estimatedEloGain) + "</td>" +
        '<td class="mono bad">' + esc(lk.metricNow) + '</td><td class="mono ok">' + esc(lk.metricTarget) + "</td><td>" + esc(lk.action) + "</td></tr>"
      ).join("") : '<tr><td colspan="6" class="muted">No ranked leaks present.</td></tr>') +
      "</tbody></table></div></section>";

    if (!stages.length) return '<div class="stack">' + eloStrip + diagPanel + "</div>";

    const st = stages[state.roadmapStage];
    const splitColors = ["var(--accent)", "var(--ok)", "var(--warn)", "#c084fc", "var(--bad)"];
    const splits = Array.isArray(st.focusSplit) ? st.focusSplit : [];
    const habits = Array.isArray(st.dailyHabits) ? st.dailyHabits : [];
    const hProg = getHabitProgress();
    const doneCount = habits.filter((_, hi) => !!hProg["s" + st.stage + "_" + hi]).length;

    const cleanMonths = (v) => String(v == null ? "" : v).replace(/\s*(months?|mo)\b/gi, "").trim();
    const cleanHours = (v) => String(v == null ? "" : v).replace(/\s*(hrs?\/(?:wk|week)|hours?\/(?:wk|week))\b/gi, "").trim();

    const stageTabsHtml = '<div class="stage-tabs">' + stages.map((s, idx) =>
      '<button type="button" class="stage-tab' + (idx === state.roadmapStage ? " active" : "") + '" data-stage-idx="' + idx + '">' +
        '<div class="stage-tab-num">Stage ' + esc(s.stage) + " - " + esc(cleanMonths(s.timelineMonths)) + " mo</div>" +
        '<div class="stage-tab-range">' + esc(s.fromRating) + " -&gt; " + esc(s.toRating) + "</div>" +
        '<div class="stage-tab-name">' + esc(s.title) + "</div>" +
      "</button>"
    ).join("") + "</div>";

    const splitHtml = '<div style="margin-bottom:14px;">' +
      '<div style="display:flex;justify-content:space-between;margin-bottom:6px;font-size:13px;"><strong>Weekly Training Split (' + esc(cleanHours(st.weeklyHours)) + ' hrs/week)</strong><span class="muted">Timeline: ' + esc(cleanMonths(st.timelineMonths)) + " months</span></div>" +
      '<div class="split-bar">' + splits.map((sp, i) =>
        '<div style="width:' + sp.pct + "%;background:" + splitColors[i % splitColors.length] + ';" title="' + esc(sp.area + ": " + sp.pct + "%") + '"></div>'
      ).join("") + "</div>" +
      '<div class="chart-legend" style="margin-top:6px;">' + splits.map((sp, i) =>
        '<span class="leg-item"><span class="leg-swatch" style="background:' + splitColors[i % splitColors.length] + ';"></span>' + esc(sp.area) + " " + sp.pct + "%</span>"
      ).join("") + "</div></div>";

    const kpiHtml = '<div class="table-wrap" style="margin-bottom:14px;"><table><thead><tr><th>Measurable Exit Gate KPI</th><th>Current</th><th>Target</th></tr></thead><tbody>' +
      (Array.isArray(st.kpiGates) && st.kpiGates.length ? st.kpiGates.map(g =>
        "<tr><td>" + esc(g.metric) + '</td><td class="mono muted">' + esc(g.current) + '</td><td class="mono ok">' + esc(g.target) + "</td></tr>"
      ).join("") : '<tr><td colspan="3" class="muted">No KPI gates defined for this stage.</td></tr>') +
      "</tbody></table></div>";

    const repHtml = Array.isArray(st.repertoireActions) && st.repertoireActions.length
      ? '<div class="table-wrap" style="margin-bottom:14px;"><table><thead><tr><th>Color</th><th>Opening</th><th>Observed Issue</th><th>Concrete Fix</th></tr></thead><tbody>' +
        st.repertoireActions.map(r =>
          '<tr><td class="mono">' + esc(r.color) + "</td><td><strong>" + esc(r.opening) + '</strong></td><td class="warn">' + esc(r.issue) + "</td><td>" + esc(r.fix) + "</td></tr>"
        ).join("") + "</tbody></table></div>"
      : "";

    const habitsHtml = '<div style="border:1px solid var(--line);border-radius:6px;background:var(--bg);padding:8px 12px;">' +
      '<div style="display:flex;justify-content:space-between;margin-bottom:6px;"><strong>Daily Habits Checklist</strong><span class="mono muted">' + doneCount + " / " + habits.length + " checked</span></div>" +
      (habits.length ? habits.map((h, hi) => {
        const hk = "s" + st.stage + "_" + hi;
        const checked = !!hProg[hk];
        return '<label class="habit-item' + (checked ? " done" : "") + '"><input type="checkbox" data-habit-key="' + esc(hk) + '"' + (checked ? " checked" : "") + "/><span>" + esc(h) + "</span></label>";
      }).join("") : '<div class="muted">No habits listed for this stage.</div>') +
      "</div>";

    const stagePanel = '<section class="panel">' +
      '<div class="panel-head"><h2>5-Stage Progression Ladder</h2><span class="panel-sub">Select a stage to inspect weekly split, KPI exit gates, repertoire fixes, and habits</span></div>' +
      stageTabsHtml +
      '<div style="border-top:1px solid var(--line);padding-top:12px;">' +
        '<h3 style="margin:0 0 10px;font-size:15px;">Stage ' + esc(st.stage) + ": " + esc(st.title) + " (" + esc(st.fromRating) + " -&gt; " + esc(st.toRating) + ")</h3>" +
        splitHtml + kpiHtml + repHtml + habitsHtml +
      "</div></section>";

    return '<div class="stack">' + eloStrip + diagPanel + stagePanel + "</div>";
  }

  // =========================================================================
  // Workspace 7: All Games Searchable Paginated Ledger
  // =========================================================================
  function filteredGames() {
    const nowMs = Date.now();
    const f = state.gameFilters;
    const q = f.search.trim().toLowerCase();
    let list = state.gamesObjects.filter(g => {
      // Respect global slice too
      if (state.slice === "blitz" || state.slice === "bullet" || state.slice === "rapid") {
        if (g.perf !== state.slice) return false;
      } else if (state.slice === "white" || state.slice === "black") {
        if (g.color !== state.slice) return false;
      } else if (state.slice === "recent_12m" || state.slice === "recent_90d") {
        const ms = typeof g.ts === "number" ? (g.ts > 1e12 ? g.ts : g.ts * 1000) : Date.parse(g.ts);
        const days = state.slice === "recent_12m" ? 365 : 90;
        if (isFinite(ms) && nowMs - ms > days * 86400 * 1000) return false;
      }
      if (f.res !== "all" && g.res !== f.res) return false;
      if (f.perf !== "all" && g.perf !== f.perf) return false;
      if (f.color !== "all" && g.color !== f.color) return false;
      if (f.term !== "all") {
        if (f.term === "timeout") {
          if (g.term !== "timeout" && g.term !== "outoftime") return false;
        } else if (g.term !== f.term) {
          return false;
        }
      }
      if (q) {
        const hay = (g.opp + " " + g.opening + " " + g.eco + " " + g.id).toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    list = list.slice().sort((a, b) => {
      const ta = typeof a.ts === "number" ? a.ts : (Date.parse(a.ts) || 0);
      const tb = typeof b.ts === "number" ? b.ts : (Date.parse(b.ts) || 0);
      if (f.sort === "oldest") return ta - tb;
      if (f.sort === "blunders") return (b.bl - a.bl) || (tb - ta);
      if (f.sort === "worst_acpl") return ((b.acpl == null ? -1 : b.acpl) - (a.acpl == null ? -1 : a.acpl));
      if (f.sort === "best_acc") return ((b.acc == null ? -1 : b.acc) - (a.acc == null ? -1 : a.acc));
      if (f.sort === "biggest_throw") {
        const throwA = a.res !== "win" && a.maxAdv != null ? a.maxAdv : -9999;
        const throwB = b.res !== "win" && b.maxAdv != null ? b.maxAdv : -9999;
        return throwB - throwA;
      }
      return tb - ta;
    });
    return list;
  }

  function renderGames() {
    if (!state.gamesObjects.length) {
      return '<div class="state-box"><strong>No game ledger rows loaded.</strong>' +
        '<span class="muted">Ensure ' + esc(state.user) + '-games.json is available or fetch this player via Live Lichess API.</span></div>';
    }
    const list = filteredGames();
    const pg = paginate(list, state.gamesPage, state.gamesPageSize);
    state.gamesPage = pg.page;
    const f = state.gameFilters;

    const filterBar = '<div class="filter-bar">' +
      '<input type="search" class="input" id="gameSearchInput" value="' + esc(f.search) + '" placeholder="Search opponent, opening, ECO, game ID..."/>' +
      '<select class="select" id="gameResSel" aria-label="Filter by result">' +
        [["all", "All Results"], ["win", "Wins"], ["draw", "Draws"], ["loss", "Losses"]].map(o => '<option value="' + o[0] + '"' + (f.res === o[0] ? " selected" : "") + ">" + o[1] + "</option>").join("") +
      "</select>" +
      '<select class="select" id="gamePerfSel" aria-label="Filter by time control">' +
        [["all", "All Speeds"], ["blitz", "Blitz"], ["bullet", "Bullet"], ["rapid", "Rapid"]].map(o => '<option value="' + o[0] + '"' + (f.perf === o[0] ? " selected" : "") + ">" + o[1] + "</option>").join("") +
      "</select>" +
      '<select class="select" id="gameColorSel" aria-label="Filter by color">' +
        [["all", "Both Colors"], ["white", "White"], ["black", "Black"]].map(o => '<option value="' + o[0] + '"' + (f.color === o[0] ? " selected" : "") + ">" + o[1] + "</option>").join("") +
      "</select>" +
      '<select class="select" id="gameTermSel" aria-label="Filter by termination">' +
        [["all", "All Terms"], ["mate", "Checkmate"], ["resign", "Resign"], ["timeout", "Timeout"], ["draw", "Draw"]].map(o => '<option value="' + o[0] + '"' + (f.term === o[0] ? " selected" : "") + ">" + o[1] + "</option>").join("") +
      "</select>" +
      '<select class="select" id="gameSortSel" aria-label="Sort games">' +
        [["newest", "Sort: Newest"], ["oldest", "Sort: Oldest"], ["blunders", "Sort: Most Blunders"], ["worst_acpl", "Sort: Worst ACPL"], ["best_acc", "Sort: Best Accuracy"], ["biggest_throw", "Sort: Biggest Throw"]].map(o => '<option value="' + o[0] + '"' + (f.sort === o[0] ? " selected" : "") + ">" + o[1] + "</option>").join("") +
      "</select>" +
      '<button type="button" class="btn sm subtle" id="resetGameFiltersBtn">Reset</button>' +
      "</div>";

    const rowsHtml = pg.items.length ? pg.items.map(g => {
      const resCls = g.res === "win" ? "ok" : g.res === "loss" ? "bad" : "muted";
      const resLabel = g.res === "win" ? "Win" : g.res === "loss" ? "Loss" : "Draw";
      const throwTxt = g.res !== "win" && g.maxAdv != null && g.maxAdv >= 200 ? fmtEvalCp(g.maxAdv) : "-";
      return "<tr>" +
        '<td class="mono muted" style="white-space:nowrap;">' + esc(fmtSastDateTime(g.ts)) + "</td>" +
        '<td style="text-transform:capitalize;">' + esc(g.perf) + "</td>" +
        '<td style="text-transform:capitalize;">' + esc(g.color) + "</td>" +
        '<td class="mono ' + resCls + '" style="font-weight:700;">' + resLabel + "</td>" +
        '<td class="muted" style="text-transform:capitalize;">' + esc(g.term) + "</td>" +
        '<td class="mono" style="white-space:nowrap;">' + fmtInt(g.myR) + " vs " + fmtInt(g.oppR) + "</td>" +
        "<td>" + esc(g.opp) + "</td>" +
        '<td><span class="mono muted">' + esc(g.eco) + "</span> " + esc(g.opening) + "</td>" +
        '<td class="r mono">' + fmtInt(Math.ceil((g.plies || 0) / 2)) + "</td>" +
        '<td class="r mono">' + fmtPct(g.acc, 1) + "</td>" +
        '<td class="r mono">' + fmtNum(g.acpl, 1) + "</td>" +
        '<td class="r mono" style="white-space:nowrap;"><span class="bad">' + g.bl + '</span> / <span class="warn">' + g.mi + '</span> / <span class="muted">' + g.inacc + "</span></td>" +
        '<td class="r mono">' + fmtEvalCp(g.evalM12) + "</td>" +
        '<td class="r mono ' + (throwTxt !== "-" ? "bad" : "muted") + '">' + esc(throwTxt) + "</td>" +
        '<td><a href="https://lichess.org/' + esc(g.id) + '" target="_blank" rel="noopener">Open</a></td>' +
        "</tr>";
    }).join("") : '<tr><td colspan="15" class="muted">No games match the current filters.</td></tr>';

    return '<section class="panel">' +
      '<div class="panel-head"><h2>Full Game Ledger</h2><span class="panel-sub">' + fmtInt(list.length) + " matching of " + fmtInt(state.gamesObjects.length) + " games (timestamps in 24h SAST)</span></div>" +
      filterBar +
      '<div class="table-wrap"><table><thead><tr>' +
      '<th>Date (SAST)</th><th>Speed</th><th>Color</th><th>Result</th><th>Term</th><th>Ratings</th><th>Opponent</th><th>Opening</th><th class="r">Moves</th><th class="r">Acc%</th><th class="r">ACPL</th><th class="r">BL/MI/IN</th><th class="r">M12</th><th class="r">Throw</th><th>Link</th>' +
      "</tr></thead><tbody>" + rowsHtml + "</tbody></table></div>" +
      renderPagerHtml("games", pg) +
      "</section>";
  }

  // =========================================================================
  // Topbar, Slice Bar, Tabs, Main Render & Events
  // =========================================================================
  function renderChrome() {
    const a = state.analysis;
    const badge = document.getElementById("playerBadge");
    const profLink = document.getElementById("profileLink");
    const sourceTag = document.getElementById("sourceTag");
    const resetBtn = document.getElementById("resetDefaultBtn");
    const userInput = document.getElementById("userInput");

    const uname = (a && a.username) || state.user || CFG.defaultUser;
    badge.textContent = uname;
    profLink.href = (a && a.profile && a.profile.url) || ("https://lichess.org/@/" + encodeURIComponent(uname));
    if (document.activeElement !== userInput) userInput.value = uname;

    if (state.mode === "live") {
      sourceTag.className = "source-tag live-api";
      sourceTag.textContent = a && a.engine
        ? "Live Lichess API (" + fmtInt(a.slices && a.slices.all ? a.slices.all.games : 0) + " games, " + fmtInt(a.engine.gamesAnalyzed) + " with evals)"
        : "Live Lichess API";
    } else {
      sourceTag.className = "source-tag";
      sourceTag.textContent = a && a.engine
        ? (a.engine.name || "Stockfish 19") + " - d" + (a.engine.pass2Depth || 16) + " MultiPV " + (a.engine.pass2Multipv || 3)
        : "Stockfish 19 Career Report";
    }

    const isDefaultStatic = state.mode === "static" && uname.toLowerCase() === (CFG.defaultUser || "marvijochess").toLowerCase();
    resetBtn.hidden = isDefaultStatic;

    const syncDot = document.getElementById("syncDot");
    syncDot.className = "sync-dot" + (state.dbSynced ? " on" : "");
    syncDot.title = state.dbSynced ? "Synced" : "Not synced";

    const syncChip = document.getElementById("syncStatusChip");
    if (syncChip) {
      if (API_BASE) {
        syncChip.hidden = false;
        const dbBadgeHtml = state.dbSynced ? '<span class="db-badge" id="dbSyncedBadge">DB synced</span>' : "";
        const syncLbl = state.lastSyncedAt ? ("Synced " + fmtRelativeTime(state.lastSyncedAt)) : "Lichess sync";
        const msgCls = state.syncStatusTone === "ok" ? "ok" : (state.syncStatusTone === "warn" ? "warn" : "muted");
        const msgHtml = state.syncStatusMsg ? '<span class="sync-msg ' + msgCls + '" id="syncFeedbackMsg">' + esc(state.syncStatusMsg) + "</span>" : "";
        syncChip.innerHTML = dbBadgeHtml +
          '<span id="syncRelativeTime">' + esc(syncLbl) + "</span>" +
          '<button type="button" class="btn sm" id="syncLichessBtn"' + (state.syncInFlight ? " disabled" : "") + ">" + (state.syncInFlight ? "Checking..." : "Check Lichess") + "</button>" +
          msgHtml;
      } else {
        syncChip.hidden = true;
        syncChip.innerHTML = "";
      }
    }

    // Slice filter
    const sliceSel = document.getElementById("sliceSel");
    const slices = (a && a.slices) || {};
    const activeSl = slices[state.slice] || slices.all;
    sliceSel.innerHTML = SLICE_DEFS.map(sd => {
      const cnt = slices[sd.key] ? slices[sd.key].games : null;
      return '<option value="' + sd.key + '"' + (state.slice === sd.key ? " selected" : "") + ">" +
        esc(sd.label) + (cnt != null ? " (" + fmtInt(cnt) + ")" : "") + "</option>";
    }).join("");
    document.getElementById("sliceCount").textContent = activeSl
      ? fmtInt(activeSl.games) + " games, " + fmtPct(activeSl.scorePct, 1) + " score" : "";

    // Tabs
    const tabBar = document.getElementById("tabBar");
    tabBar.innerHTML = TAB_DEFS.map(td =>
      '<button type="button" role="tab" aria-selected="' + (state.tab === td.key ? "true" : "false") + '" class="tab-btn' + (state.tab === td.key ? " active" : "") + '" data-tab="' + td.key + '">' + esc(td.label) + "</button>"
    ).join("");
  }

  function renderMainOnly() {
    const main = document.getElementById("appMain");
    if (state.loading || !state.initialized) {
      main.innerHTML = '<div class="state-box" role="status">' +
        '<strong>' + esc(state.progressText || "Loading Lichess Learning dataset...") + "</strong>" +
        '<div class="progress-track"><div class="progress-fill" style="width:' + Math.max(5, state.progressPct) + '%"></div></div>' +
        '<span class="muted">Zero placeholder data - computing from verified games and Stockfish evaluations.</span>' +
        "</div>";
      return;
    }

    if (state.error) {
      main.innerHTML = '<div class="state-box" role="alert">' +
        '<strong class="bad">Could not load data for ' + esc(state.user) + "</strong>" +
        '<div>' + esc(state.error) + "</div>" +
        '<div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:4px;">' +
          '<button type="button" class="btn primary" id="errLiveFetchBtn">Fetch ' + esc(state.user) + " live from Lichess API</button>" +
          '<button type="button" class="btn" id="errRetryBtn">Retry</button>' +
          '<button type="button" class="btn subtle" id="errDefaultBtn">Load ' + esc(CFG.defaultUser) + " SF19 Report</button>" +
        "</div></div>";
      return;
    }

    if (state.tab === "overview") {
      main.innerHTML = renderOverview();
      bindRatingChartHover();
    } else if (state.tab === "trainer") {
      main.innerHTML = renderTrainer();
    } else if (state.tab === "openings") {
      main.innerHTML = renderOpenings();
    } else if (state.tab === "phases") {
      main.innerHTML = renderPhases();
    } else if (state.tab === "clock") {
      main.innerHTML = renderClockTilt();
    } else if (state.tab === "roadmap") {
      main.innerHTML = renderRoadmap();
    } else if (state.tab === "games") {
      main.innerHTML = renderGames();
    }
  }

  function renderAll() {
    renderChrome();
    renderMainOnly();
  }

  // =========================================================================
  // Event Delegation
  // =========================================================================
  document.getElementById("tourneyLink").href = CFG.tourneyHref || "/ai-chess/";

  document.getElementById("userForm").addEventListener("submit", ev => {
    ev.preventDefault();
    const u = (document.getElementById("userInput").value || "").trim();
    const cap = document.getElementById("maxGamesSelect").value;
    if (!u) return;
    document.getElementById("playerMenu").open = false;
    loadLiveLichessUser(u, cap);
  });

  document.getElementById("resetDefaultBtn").addEventListener("click", () => {
    loadStaticUser(CFG.defaultUser || "marvijochess");
  });

  document.getElementById("topbar").addEventListener("click", ev => {
    const syncBtn = ev.target.closest("#syncLichessBtn");
    if (syncBtn && !syncBtn.disabled) {
      triggerLichessSync(false);
    }
  });

  document.getElementById("sliceSel").addEventListener("change", ev => {
    state.slice = ev.target.value;
    state.drillPage = 1;
    state.openPage = 1;
    state.gamesPage = 1;
    state.treePath = [];
    syncUrl();
    renderAll();
  });

  const playerMenu = document.getElementById("playerMenu");
  document.addEventListener("click", ev => {
    if (playerMenu.open && !ev.composedPath().includes(playerMenu)) playerMenu.open = false;
  });
  document.addEventListener("keydown", ev => {
    if (ev.key === "Escape") playerMenu.open = false;
  });

  const THEME_KEY = "lichessLearning:theme";
  const themeBtn = document.getElementById("themeToggleBtn");
  function applyTheme(theme) {
    const next = theme === "ivory" ? "ivory" : "salon";
    document.documentElement.dataset.theme = next;
    const label = next === "ivory" ? "Switch to the dark Salon theme" : "Switch to the light Ivory theme";
    themeBtn.setAttribute("aria-label", label);
    themeBtn.title = label;
  }
  applyTheme(document.documentElement.dataset.theme);
  themeBtn.addEventListener("click", () => {
    applyTheme(document.documentElement.dataset.theme === "ivory" ? "salon" : "ivory");
    try { localStorage.setItem(THEME_KEY, document.documentElement.dataset.theme); } catch (e) { /* ignore */ }
  });

  // <details> toggle does not bubble, so capture it to survive re-renders.
  document.getElementById("appMain").addEventListener("toggle", ev => {
    const key = ev.target.dataset && ev.target.dataset.panel;
    if (key) state.openPanels[key] = ev.target.open;
  }, true);

  document.getElementById("tabBar").addEventListener("click", ev => {
    const btn = ev.target.closest("[data-tab]");
    if (!btn) return;
    state.tab = btn.dataset.tab;
    syncUrl();
    renderAll();
  });

  document.getElementById("appMain").addEventListener("click", ev => {
    const t = ev.target;

    // Error actions
    if (t.closest("#errLiveFetchBtn")) {
      loadLiveLichessUser(state.user, document.getElementById("maxGamesSelect").value);
      return;
    }
    if (t.closest("#errRetryBtn")) {
      if (state.mode === "live") loadLiveLichessUser(state.user, document.getElementById("maxGamesSelect").value);
      else loadStaticUser(state.user);
      return;
    }
    if (t.closest("#errDefaultBtn")) {
      loadStaticUser(CFG.defaultUser || "marvijochess");
      return;
    }

    // Jump from leak row or motif row
    const jumpTab = t.closest("[data-jump-tab]");
    if (jumpTab) {
      state.tab = jumpTab.dataset.jumpTab;
      syncUrl();
      renderAll();
      return;
    }
    const jumpMotif = t.closest("[data-jump-motif]");
    if (jumpMotif) {
      state.drillFocus = "all";
      state.drillFilters.theme = jumpMotif.dataset.jumpMotif;
      state.drillPage = 1;
      state.activeDrillId = null;
      state.tab = "trainer";
      syncUrl();
      renderAll();
      return;
    }

    // Pager navigation
    const pgGo = t.closest("[data-pager-go]");
    if (pgGo && !pgGo.disabled) {
      const parts = pgGo.dataset.pagerGo.split(":");
      const kind = parts[0], num = Math.max(1, parseInt(parts[1], 10) || 1);
      if (kind === "drills") state.drillPage = num;
      else if (kind === "openings") state.openPage = num;
      else if (kind === "games") state.gamesPage = num;
      syncUrl();
      renderMainOnly();
      return;
    }

    // Trainer controls
    const leakEloBtn = t.closest("[data-leak-elo-filter]");
    if (leakEloBtn) {
      state.drillFocus = leakEloBtn.dataset.leakEloFilter;
      state.drillPage = 1;
      state.activeDrillId = null;
      syncUrl();
      renderMainOnly();
      return;
    }
    if (t.closest("#clearDrillFiltersBtn")) {
      state.drillFocus = "next_jump";
      state.drillFilters = { theme: "all", color: "both", phase: "all", status: "all" };
      state.drillPage = 1;
      state.activeDrillId = null;
      syncUrl();
      renderMainOnly();
      return;
    }
    const drillItem = t.closest("[data-drill-id]");
    if (drillItem) {
      const found = filteredDrills().find(d => d.id === drillItem.dataset.drillId);
      if (found) { selectDrill(found); renderMainOnly(); }
      return;
    }
    if (t.closest("#flipBoardBtn")) { state.drillFlipped = !state.drillFlipped; renderMainOnly(); return; }
    if (t.closest("#hintDrillBtn") || t.closest("#coachHintBtn")) { state.drillHint = true; state.drillPvView = null; renderMainOnly(); return; }
    if (t.closest("#revealDrillBtn") || t.closest("#coachRevealBtn")) { state.drillRevealed = true; state.drillPvView = null; renderMainOnly(); return; }
    if (t.closest("#seeRefutationBtn")) {
      const active = filteredDrills().find(d => d.id === state.activeDrillId);
      if (active) {
        const seq = getRefutationSequence(active);
        state.drillPvView = buildRefutationPosition(active, seq.length > 1 ? 1 : 0);
        renderMainOnly();
      }
      return;
    }
    if (t.closest("#retryDrillBtn")) {
      state.drillSelectedSq = -1;
      state.drillPendingPromo = null;
      state.drillAttempt = null;
      state.drillMissCount = 0;
      state.drillRevealed = false;
      state.drillHint = false;
      state.drillPvView = null;
      renderMainOnly();
      return;
    }
    if (t.closest('[data-action="exit-pv"]')) { state.drillPvView = null; renderMainOnly(); return; }
    if (t.closest("#nextUnsolvedBtn") || t.closest("#coachNextBtn")) {
      const list = filteredDrills();
      const prog = getDrillProgress();
      const idx = list.findIndex(d => d.id === state.activeDrillId);
      let next = null;
      for (let off = 1; off <= list.length; off++) {
        const cand = list[(idx + off) % list.length];
        if (!prog[cand.id] || prog[cand.id].status !== "solved") { next = cand; break; }
      }
      if (!next && list.length) next = list[(idx + 1) % list.length];
      if (next) { selectDrill(next); renderMainOnly(); }
      return;
    }
    if (t.closest("#resetDrillsBtn")) {
      if (confirm("Reset all saved blunder drill progress for " + state.user + "?")) {
        saveDrillProgress({});
        saveSessionStats({ solved: 0, missedBest: 0, repeatedBlunders: 0 });
        saveEloSnapshots([]);
        seedInitialEloSnapshot();
        renderMainOnly();
      }
      return;
    }

    // Refutation step buttons
    const refStepBtn = t.closest("[data-ref-step]");
    if (refStepBtn) {
      const active = filteredDrills().find(d => d.id === state.activeDrillId);
      if (active) {
        state.drillPvView = buildRefutationPosition(active, parseInt(refStepBtn.dataset.refStep, 10) || 0);
        renderMainOnly();
      }
      return;
    }

    // PV step buttons
    const pvBtn = t.closest("[data-pv]");
    if (pvBtn) {
      const parts = pvBtn.dataset.pv.split(":");
      const active = filteredDrills().find(d => d.id === state.activeDrillId);
      if (active) {
        state.drillPvView = buildPvPosition(active, parseInt(parts[0], 10), parseInt(parts[1], 10));
        renderMainOnly();
      }
      return;
    }
    if (t.closest("#pvPrevBtn") && state.drillPvView) {
      const active = filteredDrills().find(d => d.id === state.activeDrillId);
      if (active) {
        if (state.drillPvView.stepIdx <= 0) state.drillPvView = null;
        else if (state.drillPvView.kind === "refutation") state.drillPvView = buildRefutationPosition(active, state.drillPvView.stepIdx - 1);
        else state.drillPvView = buildPvPosition(active, state.drillPvView.lineIdx, state.drillPvView.stepIdx - 1);
        renderMainOnly();
      }
      return;
    }
    if (t.closest("#pvNextBtn") && state.drillPvView) {
      const active = filteredDrills().find(d => d.id === state.activeDrillId);
      if (active) {
        if (state.drillPvView.kind === "refutation") {
          const seq = getRefutationSequence(active);
          if (state.drillPvView.stepIdx < seq.length - 1) {
            state.drillPvView = buildRefutationPosition(active, state.drillPvView.stepIdx + 1);
            renderMainOnly();
          }
        } else {
          const line = (active.topLines || [])[state.drillPvView.lineIdx];
          const pvMoves = line ? normalizePvMoves(line.pvSan, line.san || line.uci) : [];
          const maxIdx = pvMoves.length ? pvMoves.length - 1 : 0;
          if (state.drillPvView.stepIdx < maxIdx) {
            state.drillPvView = buildPvPosition(active, state.drillPvView.lineIdx, state.drillPvView.stepIdx + 1);
            renderMainOnly();
          }
        }
      }
      return;
    }

    // Promotion picker
    const promoBtn = t.closest("[data-promo]");
    if (promoBtn && state.drillPendingPromo) {
      const active = filteredDrills().find(d => d.id === state.activeDrillId);
      if (active) {
        const st = ChessCore.parseFen(active.fen);
        const mv = ChessCore.legalMoves(st).find(m =>
          m.from === state.drillPendingPromo.from && m.to === state.drillPendingPromo.to && m.promo === promoBtn.dataset.promo
        );
        state.drillPendingPromo = null;
        state.drillSelectedSq = -1;
        if (mv) evaluateDrillMove(active, mv, st);
        renderMainOnly();
      }
      return;
    }
    if (t.closest("#cancelPromoBtn")) { state.drillPendingPromo = null; renderMainOnly(); return; }

    // Interactive chessboard square click
    const sqEl = t.closest("[data-sq]");
    if (sqEl && state.tab === "trainer" && !state.drillPvView) {
      const active = filteredDrills().find(d => d.id === state.activeDrillId);
      if (!active) return;
      const sq = parseInt(sqEl.dataset.sq, 10);
      const st = ChessCore.parseFen(active.fen);
      const legal = ChessCore.legalMoves(st);
      if (state.drillSelectedSq >= 0) {
        const matches = legal.filter(m => m.from === state.drillSelectedSq && m.to === sq);
        if (matches.length > 1) {
          state.drillPendingPromo = { from: state.drillSelectedSq, to: sq };
          renderMainOnly();
          return;
        }
        if (matches.length === 1) {
          state.drillSelectedSq = -1;
          evaluateDrillMove(active, matches[0], st);
          renderMainOnly();
          return;
        }
      }
      const p = st.board[sq];
      const isMine = p && ((st.turn === "w" && p === p.toUpperCase()) || (st.turn === "b" && p === p.toLowerCase()));
      state.drillSelectedSq = (isMine && sq !== state.drillSelectedSq) ? sq : -1;
      renderMainOnly();
      return;
    }

    // Openings controls
    const openSideBtn = t.closest("[data-open-side]");
    if (openSideBtn) {
      state.openSide = openSideBtn.dataset.openSide;
      state.openPage = 1;
      state.treePath = [];
      syncUrl();
      renderMainOnly();
      return;
    }
    const treePush = t.closest("[data-tree-push]");
    if (treePush) {
      state.treePath = state.treePath.concat([treePush.dataset.treePush]);
      renderMainOnly();
      return;
    }
    const treeCut = t.closest("[data-tree-cut]");
    if (treeCut) {
      const len = Math.max(0, parseInt(treeCut.dataset.treeCut, 10) || 0);
      state.treePath = state.treePath.slice(0, len);
      renderMainOnly();
      return;
    }

    // Roadmap stage switch
    const stBtn = t.closest("[data-stage-idx]");
    if (stBtn) {
      state.roadmapStage = parseInt(stBtn.dataset.stageIdx, 10) || 0;
      renderMainOnly();
      return;
    }

    // Games reset
    if (t.closest("#resetGameFiltersBtn")) {
      state.gameFilters = { search: "", res: "all", perf: "all", color: "all", term: "all", sort: "newest" };
      state.gamesPage = 1;
      syncUrl();
      renderMainOnly();
      return;
    }
  });

  document.getElementById("appMain").addEventListener("change", ev => {
    const t = ev.target;
    if (t.matches("[data-rating-toggle]")) {
      state.ratingSeries[t.dataset.ratingToggle] = t.checked;
      renderMainOnly();
      return;
    }
    if (t.matches("[data-pager-size]")) {
      const kind = t.dataset.pagerSize;
      const sz = PAGE_SIZES.includes(parseInt(t.value, 10)) ? parseInt(t.value, 10) : 10;
      if (kind === "drills") { state.drillPageSize = sz; state.drillPage = 1; }
      else if (kind === "openings") { state.openPageSize = sz; state.openPage = 1; }
      else if (kind === "games") { state.gamesPageSize = sz; state.gamesPage = 1; }
      syncUrl();
      renderMainOnly();
      return;
    }
    if (t.id === "drillFocusSel") { state.drillFocus = t.value; state.drillPage = 1; state.activeDrillId = null; syncUrl(); renderMainOnly(); return; }
    if (t.id === "drillThemeSel") { state.drillFilters.theme = t.value; state.drillPage = 1; state.activeDrillId = null; syncUrl(); renderMainOnly(); return; }
    if (t.id === "drillColorSel") { state.drillFilters.color = t.value; state.drillPage = 1; state.activeDrillId = null; renderMainOnly(); return; }
    if (t.id === "drillPhaseSel") { state.drillFilters.phase = t.value; state.drillPage = 1; state.activeDrillId = null; renderMainOnly(); return; }
    if (t.id === "drillStatusSel") { state.drillFilters.status = t.value; state.drillPage = 1; state.activeDrillId = null; renderMainOnly(); return; }
    if (t.id === "openSortSel") { state.openSort = t.value; state.openPage = 1; renderMainOnly(); return; }
    if (t.matches("[data-habit-key]")) {
      const hp = getHabitProgress();
      hp[t.dataset.habitKey] = t.checked;
      saveHabitProgress(hp);
      renderMainOnly();
      return;
    }
    if (t.id === "gameResSel") { state.gameFilters.res = t.value; state.gamesPage = 1; syncUrl(); renderMainOnly(); return; }
    if (t.id === "gamePerfSel") { state.gameFilters.perf = t.value; state.gamesPage = 1; syncUrl(); renderMainOnly(); return; }
    if (t.id === "gameColorSel") { state.gameFilters.color = t.value; state.gamesPage = 1; syncUrl(); renderMainOnly(); return; }
    if (t.id === "gameTermSel") { state.gameFilters.term = t.value; state.gamesPage = 1; syncUrl(); renderMainOnly(); return; }
    if (t.id === "gameSortSel") { state.gameFilters.sort = t.value; state.gamesPage = 1; syncUrl(); renderMainOnly(); return; }
  });

  document.getElementById("appMain").addEventListener("input", ev => {
    const t = ev.target;
    if (t.id === "openSearchInput") {
      const pos = t.selectionStart;
      state.openSearch = t.value;
      state.openPage = 1;
      renderMainOnly();
      const next = document.getElementById("openSearchInput");
      if (next) { next.focus(); try { next.setSelectionRange(pos, pos); } catch (e) { /* ignore */ } }
      return;
    }
    if (t.id === "gameSearchInput") {
      const pos = t.selectionStart;
      state.gameFilters.search = t.value;
      state.gamesPage = 1;
      renderMainOnly();
      const next = document.getElementById("gameSearchInput");
      if (next) { next.focus(); try { next.setSelectionRange(pos, pos); } catch (e) { /* ignore */ } }
      return;
    }
  });

  // Boot
  if (state.mode === "live") {
    loadLiveLichessUser(state.user, document.getElementById("maxGamesSelect").value);
  } else {
    loadStaticUser(state.user);
  }
})();
"""


def build_page(
    default_user: str = DEFAULT_USER,
    data_base: str = DEFAULT_DATA_BASE,
    tourney_href: str = DEFAULT_TOURNEY_HREF,
    api_base: str = DEFAULT_API_BASE,
) -> str:
    """Return the deterministic, self-contained HTML string for Lichess Learning."""
    config_json = json.dumps(
        {
            "apiBase": api_base.strip().rstrip("/"),
            "dataBase": data_base.rstrip("/") or ".",
            "defaultUser": default_user.strip() or DEFAULT_USER,
            "tourneyHref": tourney_href.strip() or DEFAULT_TOURNEY_HREF,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).replace("</", "<\\/")
    title = f"Lichess Learning - {default_user}"
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en" data-theme="salon">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n"
        '<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=\'http://www.w3.org/2000/svg\' viewBox=\'0 0 32 32\'%3E%3Crect width=\'32\' height=\'32\' rx=\'6\' fill=\'%23171a1f\'/%3E%3Ctext x=\'16\' y=\'23\' text-anchor=\'middle\' font-size=\'20\' fill=\'%235b9dff\'%3E%E2%99%9E%3C/text%3E%3C/svg%3E">\n'
        '<meta name="description" content="Full-career Stockfish 19 Lichess game analyzer, interactive blunder trainer, opening tree, clock/tilt psychology, and Road to GM planner.">\n'
        "<script>try{if(localStorage.getItem('lichessLearning:theme')==='ivory')document.documentElement.dataset.theme='ivory'}catch(e){}</script>\n"
        "<style>\n"
        f"{CSS.strip()}\n"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        f"{PIECE_SPRITE_SVG}\n"
        '<header class="topbar" id="topbar">\n'
        '  <div class="topbar-inner">\n'
        '    <h1 class="brand">Lichess Learning</h1>\n'
        '    <div class="top-actions">\n'
        '      <select class="select" id="sliceSel" aria-label="Global game slice filter"></select>\n'
        '      <details class="menu" id="playerMenu">\n'
        '        <summary class="btn"><span class="sync-dot" id="syncDot"></span><span id="playerBadge"></span></summary>\n'
        '        <div class="menu-pop">\n'
        '          <a id="profileLink" href="#" target="_blank" rel="noopener">Open Lichess profile</a>\n'
        '          <span class="source-tag" id="sourceTag">Stockfish 19 Career Report</span>\n'
        '          <span class="sync-chip" id="syncStatusChip" hidden></span>\n'
        '          <form class="user-form" id="userForm" autocomplete="off">\n'
        '            <label class="sr-only" for="userInput">Lichess username</label>\n'
        '            <input class="input user-in" id="userInput" type="text" placeholder="Any Lichess user..." aria-label="Lichess username">\n'
        '            <select class="select" id="maxGamesSelect" aria-label="Max games to fetch live">\n'
        '              <option value="200">200 games</option>\n'
        '              <option value="500" selected>500 games</option>\n'
        '              <option value="1000">1,000 games</option>\n'
        '              <option value="0">All games</option>\n'
        "            </select>\n"
        '            <button type="submit" class="btn primary" id="liveFetchBtn">Analyze</button>\n'
        f'            <button type="button" class="btn sm" id="resetDefaultBtn" hidden>Back to {html.escape(default_user)}</button>\n'
        "          </form>\n"
        "        </div>\n"
        "      </details>\n"
        f'      <a class="btn subtle" id="tourneyLink" href="{html.escape(tourney_href)}"><span>Live<span class="wide-only"> Tournament</span></span></a>\n'
        '      <button type="button" class="btn icon" id="themeToggleBtn" aria-label="Switch theme"><svg viewBox="0 0 24 24" width="17" height="17" aria-hidden="true"><circle cx="12" cy="12" r="8" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M12 4a8 8 0 0 1 0 16z" fill="currentColor"/></svg></button>\n'
        "    </div>\n"
        "  </div>\n"
        "</header>\n"
        '<nav class="tab-shell" aria-label="Lichess Learning workspaces">\n'
        '  <div class="tab-inner">\n'
        '    <div class="tab-bar" id="tabBar" role="tablist"></div>\n'
        '    <span class="slice-count mono" id="sliceCount"></span>\n'
        "  </div>\n"
        "</nav>\n"
        '<main class="main-wrap" id="appMain"></main>\n'
        f"<script>window.LICHESS_LEARNING_CONFIG={config_json};</script>\n"
        "<script>\n"
        f"{APP_JS.strip()}\n"
        "</script>\n"
        "</body>\n"
        "</html>\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--out", type=Path, help="Output HTML path (default: stdout)")
    parser.add_argument("--default-user", default=DEFAULT_USER, help="Default pre-analyzed Lichess username")
    parser.add_argument("--data-base", default=DEFAULT_DATA_BASE, help="Base URL/path for <user>-analysis.json and <user>-games.json")
    parser.add_argument("--tourney-href", default=DEFAULT_TOURNEY_HREF, help="Href for the Live Tournament back-link")
    parser.add_argument("--api-base", default=DEFAULT_API_BASE, help="Optional backend API base URL (e.g. /api/lichess-learning); empty disables backend calls")
    args = parser.parse_args(argv)

    page = build_page(
        default_user=args.default_user,
        data_base=args.data_base,
        tourney_href=args.tourney_href,
        api_base=args.api_base,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(page)
        print(f"wrote {args.out} ({len(page.encode('utf-8'))} bytes)", file=sys.stderr)
    else:
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
        sys.stdout.write(page)
    return 0


if __name__ == "__main__":
    sys.exit(main())
