#!/usr/bin/env python3
"""Public read-only mirror of the local AI-chess tournament viewer (runs on the VPS).

The laptop pusher (tools/aichess_push.py) posts the viewer's live data to the INGEST
listener (127.0.0.1 only, token required). The PUBLIC listener serves the same GET API
shapes as tools/llm_tournament_viewer.py, so a hosted page (marvijo.com/ai-chess, through
its server-side proxy) can show the tournament live.

  PUBLIC  (0.0.0.0:8780, GET/HEAD only)
    /api/tournament[?since=<updated_epoch_ms>]   latest state (gzip when accepted)
    /api/tournament?id=<id>                     one earlier tournament from the archive
    /api/tournaments                            {"current": id, "tournaments": [summary, ...]} newest first
    /api/memory                                 each AI's MEMORY.md (what it has learnt)
    /api/commentary?after=N[&game=ID]           commentary clip metadata
    /api/commentary/audio/clip-N.wav            clip audio (immutable)
    /api/thinking?game=&ply=&since=             thinking tail of one move
    /api/analyze                                {"enabled": false}
    /api/viewer-version                         {"version": ...}
    /healthz                                    relay health numbers
  INGEST  (127.0.0.1:8781, POST, header X-Ingest-Token)
    /ingest/state  /ingest/clip-audio/clip-N.wav  /ingest/clips  /ingest/thinking  /ingest/version
    /ingest/archive  {"summary": {...}, "state": {...}}  one earlier tournament (idempotent by id)
    /ingest/memory   the local viewer's /api/memory body
    GET /healthz (same numbers, so the pusher can ask through its ssh tunnel)
    GET /ingest/archive-index  {id: updated_epoch_ms} of every archived tournament

Python standard library only. All time math uses this machine's clock: the laptop clock
is never compared with it.
"""

from __future__ import annotations

import argparse
import gzip
import hmac
import json
import os
import re
import shutil
import struct
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

CLIP_NAME = re.compile(r"clip-\d{1,9}\.wav")
SAFE_ID = re.compile(r"[A-Za-z0-9-]{1,80}")
SAFE_GAME_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")
MAX_BODY = 12 * 1024 * 1024          # any ingest body
MAX_HUMAN_MOVE_BODY = 4096           # public POST /api/human-move cap
MAX_WAV = 4 * 1024 * 1024            # one clip
MAX_STATE_JSON = 64 * 1024 * 1024    # decompressed state (gzip bomb guard)
CLIPS_DISK_CAP = 400 * 1024 * 1024   # oldest WAVs are pruned beyond this
MAX_CLIP_META = 5000                 # clip metadata entries kept
CLIP_IDENTITY = ("game", "ply", "text", "audio")   # a resend of a held seq matches on these
THINK_TAIL_MAX = 64 * 1024           # bytes kept per game/ply
THINK_PLIES_PER_GAME = 40            # newest plies kept per game
THINK_TOTAL_CAP = 100 * 1024 * 1024  # all thinking tails together
THINK_CHUNK = 60_000                 # same read limit as the local viewer
THINK_MAX_PLY = 1000
VOLATILE = ("state_age_s", "server_now_ms", "hosted", "relay_received_epoch_ms")
LOG_ROTATE_BYTES = 20 * 1024 * 1024
ARCHIVE_KEEP = 300                   # earlier tournaments kept (oldest pruned beyond this)
MAX_MEMORY_JSON = 2 * 1024 * 1024    # the /api/memory body
SUMMARY_KEYS = ("id", "number", "title", "finished", "champion", "runner_up", "players", "games", "rounds",
                "created_at", "updated_at", "updated_epoch_ms")


# ---------------------------------------------------------------- helpers

def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def strip_key(obj, key: str):
    """Remove `key` from every dict inside obj (in place)."""
    if isinstance(obj, dict):
        obj.pop(key, None)
        for value in obj.values():
            strip_key(value, key)
    elif isinstance(obj, list):
        for value in obj:
            strip_key(value, key)
    return obj


PRIVATE_KEYS = ("pgn_path", "route", "toolsDir", "human_seat_token")   # private fields stripped before serving public state
PRIVATE_PLAYER_KEYS = ("path",)                      # server file paths in a player's engine config
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def scrub_public(obj):
    """Drop everything private from a state before it is served: account routes, server paths, email addresses."""
    for key in PRIVATE_KEYS:
        strip_key(obj, key)
    if not isinstance(obj, dict):
        return obj
    for player in obj.get("players") or []:
        if isinstance(player, dict):
            for key in PRIVATE_PLAYER_KEYS:
                player.pop(key, None)
    forever = (obj.get("config") or {}).get("forever")
    if isinstance(forever, dict):
        forever.pop("memoryRepo", None)       # server folder and ssh alias of the memory repo
        forever.pop("memoryRemote", None)
    return obj


def scrub_body(body: bytes) -> bytes:
    """Last line of defence: no email address survives in the served JSON, wherever it was typed."""
    return EMAIL.sub("[removed]", body.decode("utf-8")).encode("utf-8")


def bounded_gunzip(data: bytes, limit: int) -> bytes:
    inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)
    out = inflater.decompress(data, limit + 1)
    if len(out) > limit or inflater.unconsumed_tail:
        raise ValueError("decompressed body too large")
    return out


def _tournament_wins(archive_rows, players) -> dict:
    """Count recorded titles and runner-up finishes once per completed id (matches viewer schema)."""
    counts: dict[str, int] = {}
    for p in players or []:
        if isinstance(p, dict) and p.get("name"):
            counts[str(p["name"])] = 0
        elif isinstance(p, str) and p:
            counts[p] = 0
    runners: dict[str, int] = {}
    seen: set[str] = set()
    for row in archive_rows or []:
        if not isinstance(row, dict):
            continue
        tid, champion = row.get("id"), row.get("champion")
        for name in row.get("players") or []:
            if isinstance(name, str) and name:
                counts.setdefault(name, 0)
        if not tid or tid in seen or not row.get("finished") or not champion:
            continue
        seen.add(str(tid))
        champ_str = str(champion)
        counts[champ_str] = counts.get(champ_str, 0) + 1
        runner = row.get("runner_up")
        if isinstance(runner, str) and runner and runner != champ_str:
            counts.setdefault(runner, 0)
            runners[runner] = runners.get(runner, 0) + 1
    return {
        "completed": len(seen),
        "players": [
            {"name": name, "wins": wins, "runners_up": runners.get(name, 0)}
            for name, wins in sorted(counts.items(), key=lambda item: (-item[1], -runners.get(item[0], 0), item[0].casefold()))
        ],
    }


def is_wav(data: bytes) -> bool:
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def clip_seq(name: str) -> int:
    return int(name[5:-4])


def gzip_member(deflate: bytes, crc: int, size: int) -> bytes:
    header = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff"
    return header + deflate + struct.pack("<II", crc & 0xFFFFFFFF, size & 0xFFFFFFFF)


def read_tail(base: int, data: bytes, since: int, limit: int = THINK_CHUNK) -> dict:
    """read_thinking() of the local viewer, answered from a stored tail.

    The tail holds the file bytes [base, base + len(data)). A reader asking for bytes
    before `base` gets what is kept, flagged truncated.
    """
    size = base + len(data)
    start = max(0, min(since, size))
    if since > size:                    # the file was replaced: start over
        start = 0
    truncated = size - start > limit
    if truncated:
        start = size - limit
    if start < base:
        start, truncated = base, True
    raw = data[start - base:]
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
    return {"exists": True, "size": start + len(raw), "text": raw.decode("utf-8", errors="replace"),
            "from": start, "truncated": truncated}


class Log:
    def __init__(self, path: Path | None = None):
        self.path = path
        self.lock = threading.Lock()

    def __call__(self, message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        with self.lock:
            if self.path is None:
                print(line, flush=True)
                return
            try:
                if self.path.exists() and self.path.stat().st_size > LOG_ROTATE_BYTES:
                    os.replace(self.path, self.path.with_name(self.path.name + ".1"))
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
            except OSError:
                print(line, flush=True)


# ---------------------------------------------------------------- store

class Store:
    """Everything the relay keeps, in memory and in data_dir. Thread-safe."""

    def __init__(self, data_dir: Path, clock=time.time, log=print,
                 clips_cap: int = CLIPS_DISK_CAP, think_cap: int = THINK_TOTAL_CAP):
        self.dir = Path(data_dir)
        self.clock = clock
        self.log = log
        self.clips_cap = clips_cap
        self.think_cap = think_cap
        self.lock = threading.RLock()
        self.state: dict | None = None      # {tail, deflate, crc, length, updated, received, age, id, gz_len}
        self.clips: dict[int, dict] = {}    # seq -> clip (+ _received, _age)
        self.wavs: dict[str, int] = {}      # name -> bytes
        self.thinking: dict[str, dict[int, dict]] = {}   # game -> ply -> {base, data, received}
        self.thinking_tournament: str | None = None
        self.version = "relay"
        self.archive: dict[str, dict] = {}  # tournament id -> summary
        self.memory: bytes | None = None    # the /api/memory JSON body
        self.human_seats: dict[str, dict] = {}          # game_id -> {token, claim_mode, tournament_id, ply, legal_moves, side, updated_ms}
        self.human_moves: dict[tuple[str, int], dict] = {}  # (game_id, ply) -> {uci, action, received_ms}
        self.claimed_tokens: dict[str, str] = {}        # tournament_id -> claimed client token (newest 20)
        self.human_controls: dict[str, dict] = {}       # tournament_id -> {seq, action, from_game_id, received_ms} (newest 20)
        self.human_control_seq: int = 0
        (self.dir / "clips").mkdir(parents=True, exist_ok=True)
        (self.dir / "thinking").mkdir(parents=True, exist_ok=True)
        (self.dir / "archive").mkdir(parents=True, exist_ok=True)
        self._load()

    # ----- loading

    def _load(self) -> None:
        state_file = self.dir / "state.json.gz"
        meta_file = self.dir / "state.meta.json"
        if state_file.exists() and meta_file.exists():
            try:
                body = gzip.decompress(state_file.read_bytes())
                meta = json.loads(meta_file.read_text("utf-8"))
                self._set_state(body, float(meta["received"]), float(meta["age"]), persist=False)
            except (OSError, ValueError, KeyError) as exc:
                self.log(f"state reload failed: {exc}")
        try:
            for clip in json.loads((self.dir / "clips.json").read_text("utf-8")):
                if isinstance(clip, dict) and isinstance(clip.get("seq"), int):
                    self.clips[clip["seq"]] = clip
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            self.log(f"clips reload failed: {exc}")
        for wav in (self.dir / "clips").iterdir():
            if CLIP_NAME.fullmatch(wav.name):
                self.wavs[wav.name] = wav.stat().st_size
        for game_dir in (self.dir / "thinking").iterdir():
            if not (game_dir.is_dir() and SAFE_ID.fullmatch(game_dir.name)):
                continue
            for item in game_dir.iterdir():
                if not re.fullmatch(r"\d{1,4}\.json", item.name):
                    continue
                try:
                    rec = json.loads(item.read_text("utf-8"))
                    current_id = self.state["id"] if self.state else None
                    if rec.get("tournament_id") != current_id:
                        continue
                    self.thinking.setdefault(game_dir.name, {})[int(item.stem)] = {
                        "base": int(rec["from"]), "data": rec["text"].encode("utf-8"),
                        "received": float(rec["received"])}
                except (OSError, ValueError, KeyError):
                    continue
        current_id = self.state["id"] if self.state else None
        try:
            scope = json.loads((self.dir / "thinking.meta.json").read_text("utf-8"))["tournament_id"]
        except (OSError, ValueError, KeyError):
            scope = object()   # legacy cache has no trustworthy tournament association
        if scope != current_id:
            self._reset_thinking(current_id)
        else:
            self.thinking_tournament = current_id
        try:
            self.version = json.loads((self.dir / "version.json").read_text("utf-8"))["version"]
        except (OSError, ValueError, KeyError):
            pass
        try:
            index = json.loads((self.dir / "archive" / "index.json").read_text("utf-8"))
            for tid, summary in index.items():
                if SAFE_ID.fullmatch(tid) and isinstance(summary, dict) and (self.dir / "archive" / f"{tid}.json.gz").is_file():
                    self.archive[tid] = summary
        except FileNotFoundError:
            pass
        except (OSError, ValueError, AttributeError) as exc:
            self.log(f"archive reload failed: {exc}")
        try:
            self.memory = (self.dir / "memory.json").read_bytes()
        except OSError:
            pass

    # ----- state

    def _set_state(self, body: bytes, received: float, age: float, persist: bool = True) -> None:
        obj = json.loads(body)
        tail = body[1:]
        compressor = zlib.compressobj(6, zlib.DEFLATED, -15)
        deflate = compressor.compress(tail) + compressor.flush(zlib.Z_FINISH)
        entry = {"tail": tail, "deflate": deflate, "length": len(body), "updated": obj.get("updated_epoch_ms"),
                 "received": received, "age": age, "id": obj.get("id"), "gz_len": len(deflate) + 18}
        with self.lock:
            if persist and self.thinking_tournament != entry["id"]:
                self._reset_thinking(entry["id"])
            self.state = entry              # serve from memory even when the disk write fails
        if persist:
            try:
                atomic_write(self.dir / "state.json.gz", gzip.compress(body, 1))
                atomic_write(self.dir / "state.meta.json", json.dumps({"received": received, "age": age}).encode())
            except OSError as exc:
                self.log(f"state persist failed (kept in memory): {exc}")

    def ingest_state(self, raw: bytes) -> dict:
        if raw[:2] == b"\x1f\x8b":
            raw = bounded_gunzip(raw, MAX_STATE_JSON)
        obj = json.loads(raw)
        if not isinstance(obj, dict) or not obj.get("id"):
            raise ValueError("state payload has no id")
        age = obj.get("state_age_s")
        age = float(age) if isinstance(age, (int, float)) and age >= 0 else 0.0
        for key in VOLATILE:
            obj.pop(key, None)
        scrub_public(obj)
        existing_tw = obj.get("tournament_wins")
        if not (isinstance(existing_tw, dict) and existing_tw):
            with self.lock:
                archive_rows = list(self.archive.values())
            if obj.get("finished") and not obj.get("abandoned"):
                ko = obj.get("knockout") if isinstance(obj.get("knockout"), dict) else {}
                champ = ko.get("champion") or obj.get("champion") or obj.get("winner") or ""
                runner = ko.get("runner_up") or obj.get("runner_up") or ""
                if not runner:
                    standings = obj.get("standings")
                    if isinstance(standings, list) and len(standings) >= 2 and isinstance(standings[1], dict):
                        cand = standings[1].get("name")
                        if isinstance(cand, str) and cand and cand != champ:
                            runner = cand
                if isinstance(champ, str) and champ:
                    archive_rows.append({
                        "id": obj.get("id"),
                        "finished": True,
                        "champion": champ,
                        "runner_up": runner if isinstance(runner, str) else "",
                        "players": [p["name"] for p in (obj.get("players") or []) if isinstance(p, dict) and p.get("name")],
                    })
            obj["tournament_wins"] = _tournament_wins(archive_rows, obj.get("players") or [])
        body = scrub_body(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        self._set_state(body, self.clock(), age)
        return {"ok": True, "id": obj.get("id"), "updated_epoch_ms": obj.get("updated_epoch_ms"), "bytes": len(body)}

    def state_age(self) -> float | None:
        st = self.state
        if st is None:
            return None
        return round(st["age"] + max(0.0, self.clock() - st["received"]), 1)

    def state_response(self, since: str | None, want_gzip: bool) -> tuple[int, bytes, bool]:
        """(status, body, gzipped)."""
        st = self.state
        now = self.clock()
        if st is None:
            return 404, b'{"error":"no tournament state yet"}', False
        age = round(st["age"] + max(0.0, now - st["received"]), 1)
        if since is not None and since == str(st["updated"]):
            return 200, json.dumps({"unchanged": True, "state_age_s": age, "server_now_ms": int(now * 1000),
                                    "hosted": True}).encode(), False
        head = {"state_age_s": age, "server_now_ms": int(now * 1000), "hosted": True,
                "relay_received_epoch_ms": int(st["received"] * 1000)}
        prefix = json.dumps(head, separators=(",", ":")).encode()[:-1]
        if st["tail"] != b"}":
            prefix += b","
        if not want_gzip:
            return 200, prefix + st["tail"], False
        # Splice: the prefix ends on a byte boundary (sync flush), the cached tail stream follows.
        compressor = zlib.compressobj(6, zlib.DEFLATED, -15)
        lead = compressor.compress(prefix) + compressor.flush(zlib.Z_SYNC_FLUSH)
        crc = zlib.crc32(st["tail"], zlib.crc32(prefix))
        return 200, gzip_member(lead + st["deflate"], crc, len(prefix) + len(st["tail"])), True

    # ----- earlier tournaments

    @staticmethod
    def _summary(raw, tid: str) -> dict:
        """Only the known summary fields, each small (the list is public and grows with every tournament)."""
        out: dict = {"id": tid}
        for key in SUMMARY_KEYS[1:]:
            value = (raw or {}).get(key)
            if key == "players":
                if isinstance(value, list):
                    out[key] = [str(v)[:80] for v in value[:32]]
            elif isinstance(value, (bool, int, float)):
                out[key] = value
            elif isinstance(value, str):
                out[key] = value[:200]
        return out

    def ingest_archive(self, raw: bytes) -> dict:
        if raw[:2] == b"\x1f\x8b":
            raw = bounded_gunzip(raw, MAX_STATE_JSON)
        obj = json.loads(raw)
        state = obj.get("state") if isinstance(obj, dict) else None
        if not isinstance(state, dict) or not SAFE_ID.fullmatch(str(state.get("id") or "")):
            raise ValueError("archive payload has no state with a plain id")
        tid = state["id"]
        for key in VOLATILE:
            state.pop(key, None)
        scrub_public(state)
        state["hosted"] = True
        state["archived"] = True
        body = scrub_body(json.dumps(state, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        summary = self._summary(obj.get("summary") if isinstance(obj.get("summary"), dict) else state, tid)
        atomic_write(self.dir / "archive" / f"{tid}.json.gz", gzip.compress(body, 6))
        with self.lock:
            self.archive[tid] = summary
            pruned = self._prune_archive()
            index = dict(self.archive)
        atomic_write(self.dir / "archive" / "index.json", json.dumps(index, ensure_ascii=False).encode("utf-8"))
        return {"ok": True, "id": tid, "updated_epoch_ms": summary.get("updated_epoch_ms"), "bytes": len(body),
                "archived": len(index), "pruned": pruned}

    @staticmethod
    def _archive_order(summary: dict) -> tuple:
        number = summary.get("number")
        return (number if isinstance(number, (int, float)) else -1, summary.get("updated_epoch_ms") or 0, summary.get("id") or "")

    def _prune_archive(self) -> int:
        """Caller holds the lock. Drops the oldest tournaments beyond ARCHIVE_KEEP."""
        extra = sorted(self.archive.values(), key=self._archive_order)[: max(0, len(self.archive) - ARCHIVE_KEEP)]
        for summary in extra:
            self.archive.pop(summary["id"], None)
            try:
                (self.dir / "archive" / f"{summary['id']}.json.gz").unlink()
            except OSError:
                pass
        return len(extra)

    def archive_index(self) -> dict:
        with self.lock:
            return {tid: summary.get("updated_epoch_ms") for tid, summary in self.archive.items()}

    def tournaments(self) -> dict:
        st = self.state
        with self.lock:
            rows = sorted(self.archive.values(), key=self._archive_order, reverse=True)
        current = st["id"] if st else None
        return {"current": current, "tournaments": [row for row in rows if row.get("id") != current]}

    def archive_response(self, tid: str, want_gzip: bool) -> tuple[int, bytes, bool]:
        """(status, body, gzipped) for one archived tournament."""
        with self.lock:
            known = tid in self.archive
        if not known or not SAFE_ID.fullmatch(tid):
            return 404, b'{"error":"no such tournament in the archive"}', False
        try:
            packed = (self.dir / "archive" / f"{tid}.json.gz").read_bytes()
        except OSError:
            return 404, b'{"error":"no such tournament in the archive"}', False
        # Archives stored before the scrub existed still carry routes and emails: clean them on the way out.
        body = scrub_body(json.dumps(scrub_public(json.loads(gzip.decompress(packed))),
                                     separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        return (200, gzip.compress(body, 1), True) if want_gzip else (200, body, False)

    # ----- what each AI has learnt

    def ingest_memory(self, raw: bytes) -> dict:
        if raw[:2] == b"\x1f\x8b":
            raw = bounded_gunzip(raw, MAX_MEMORY_JSON)
        if len(raw) > MAX_MEMORY_JSON:
            raise ValueError("memory payload too large")
        obj = json.loads(raw)
        if not isinstance(obj, dict) or not isinstance(obj.get("players"), list):
            raise ValueError("memory payload has no players list")
        body = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        self.memory = body
        atomic_write(self.dir / "memory.json", body)
        return {"ok": True, "players": len(obj["players"]), "bytes": len(body)}

    def memory_response(self) -> bytes:
        return self.memory or b'{"players":[]}'

    # ----- human player seat and moves

    def set_human_seat(self, rec) -> dict:
        if not isinstance(rec, dict):
            raise ValueError("human seat must be a JSON object")
        game_id = rec.get("game_id")
        if not isinstance(game_id, str) or not SAFE_GAME_ID.fullmatch(game_id):
            raise ValueError("bad game_id")
        if rec.get("clear"):
            with self.lock:
                self.human_seats.pop(game_id, None)
                for key in [k for k in self.human_moves if k[0] == game_id]:
                    del self.human_moves[key]
            return {"ok": True}
        token = rec.get("token")
        raw_mode = rec.get("claim_mode")
        if raw_mode is None:
            claim_mode = "auto" if token == "" or token is None else "fixed"
        elif raw_mode in ("auto", "fixed"):
            claim_mode = raw_mode
        else:
            raise ValueError("bad claim_mode")
        raw_tid = rec.get("tournament_id")
        if raw_tid is None or raw_tid == "":
            tournament_id = ""
        elif isinstance(raw_tid, str) and SAFE_ID.fullmatch(raw_tid):
            tournament_id = raw_tid
        else:
            raise ValueError("bad tournament_id")
        if claim_mode == "auto":
            if token is None:
                token = ""
            if not isinstance(token, str) or len(token) > 256:
                raise ValueError("bad token")
        else:
            if not isinstance(token, str) or not (1 <= len(token) <= 256):
                raise ValueError("bad token")
        ply = rec.get("ply")
        if not isinstance(ply, int) or isinstance(ply, bool) or ply < 0:
            raise ValueError("bad ply")
        legal_moves = rec.get("legal_moves")
        if not isinstance(legal_moves, list) or not all(isinstance(m, str) and 4 <= len(m) <= 6 for m in legal_moves):
            raise ValueError("bad legal_moves")
        side = rec.get("side")
        if side not in ("white", "black"):
            raise ValueError("bad side")
        now_ms = int(self.clock() * 1000)
        with self.lock:
            prev = self.human_seats.get(game_id)
            if claim_mode == "auto":
                if prev is not None and prev.get("tournament_id", "") == tournament_id and ply >= prev["ply"] and prev.get("token"):
                    effective_token = prev["token"]
                elif tournament_id and tournament_id in self.claimed_tokens:
                    effective_token = self.claimed_tokens[tournament_id]
                else:
                    effective_token = ""
                reset_all = prev is not None and (ply < prev["ply"] or prev.get("tournament_id", "") != tournament_id)
            else:
                effective_token = token
                reset_all = prev is not None and (prev["token"] != token or ply < prev["ply"])
            self.human_seats[game_id] = {
                "token": effective_token,
                "claim_mode": claim_mode,
                "tournament_id": tournament_id,
                "ply": ply,
                "legal_moves": set(legal_moves),
                "side": side,
                "updated_ms": now_ms,
            }
            for key in [k for k in self.human_moves if k[0] == game_id and (reset_all or k[1] < ply)]:
                del self.human_moves[key]
        return {"ok": True}

    def get_human_move(self, game_id: str, ply: int) -> dict:
        with self.lock:
            rec = self.human_moves.get((game_id, ply))
        if rec is None:
            return {"ok": True, "ready": False}
        return {"ok": True, "ready": True, "uci": rec["uci"], "action": rec["action"]}

    def get_human_control(self, tournament_id: str, after: int = 0) -> dict:
        with self.lock:
            rec = self.human_controls.get(tournament_id)
        if rec is not None and int(rec["seq"]) > after:
            return {
                "ok": True,
                "pending": True,
                "seq": rec["seq"],
                "action": rec["action"],
                "from_game_id": rec["from_game_id"],
            }
        return {"ok": True, "pending": False, "seq": after}

    def submit_human_move(self, rec) -> tuple[int, dict]:
        if not isinstance(rec, dict):
            return 400, {"error": "invalid_json"}
        game_id = rec.get("game_id")
        token = rec.get("token")
        action = "move" if rec.get("action") is None else rec.get("action")
        uci = rec.get("uci")
        ply = rec.get("ply")
        with self.lock:
            seat = self.human_seats.get(game_id) if isinstance(game_id, str) else None
            if action == "new_game":
                tournament_id = str(rec.get("tournament_id") or "").strip()
                if not tournament_id and seat is not None:
                    tournament_id = str(seat.get("tournament_id") or "").strip()
                if not tournament_id and self.state is not None:
                    tournament_id = str(self.state.get("id") or "").strip()
                if not tournament_id or not SAFE_ID.fullmatch(tournament_id):
                    return 400, {"error": "invalid_tournament_id"}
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
                    tok_ok = isinstance(token, str) and len(token) > 0 and hmac.compare_digest(token, expected_tok)
                    if not tok_ok:
                        return 403, {"error": "seat_claimed" if claim_mode == "auto" else "invalid_seat_token"}
                else:
                    if not isinstance(token, str) or not (8 <= len(token) <= 256):
                        return 403, {"error": "invalid_seat_token"}
                    self.claimed_tokens[tournament_id] = token
                    while len(self.claimed_tokens) > 20:
                        self.claimed_tokens.pop(next(iter(self.claimed_tokens)))
                self.human_control_seq += 1
                seq = self.human_control_seq
                self.human_controls.pop(tournament_id, None)
                self.human_controls[tournament_id] = {
                    "seq": seq,
                    "action": "new_game",
                    "from_game_id": str(game_id or ""),
                    "received_ms": int(self.clock() * 1000),
                }
                while len(self.human_controls) > 20:
                    self.human_controls.pop(next(iter(self.human_controls)))
                if isinstance(game_id, str) and game_id in self.human_seats:
                    self.human_seats.pop(game_id, None)
                    for key in [k for k in self.human_moves if k[0] == game_id]:
                        del self.human_moves[key]
                return 200, {"ok": True, "action": "new_game", "seq": seq, "tournament_id": tournament_id}
            if seat is None:
                return 403, {"error": "invalid_seat_token"}
            claim_mode = seat.get("claim_mode", "fixed")
            expected_tok = seat.get("token", "")
            is_claiming = claim_mode == "auto" and not expected_tok
            if is_claiming:
                if not isinstance(token, str) or not (8 <= len(token) <= 256):
                    return 403, {"error": "invalid_seat_token"}
            else:
                tok_ok = isinstance(token, str) and len(token) > 0 and hmac.compare_digest(token, expected_tok)
                if not tok_ok:
                    return 403, {"error": "seat_claimed" if claim_mode == "auto" else "invalid_seat_token"}
            if action not in ("move", "resign"):
                return 400, {"error": "invalid_action"}
            if isinstance(ply, bool) or ply is None:
                return 400, {"error": "invalid_ply"}
            try:
                ply_int = int(ply)
            except (TypeError, ValueError):
                return 400, {"error": "invalid_ply"}
            if ply_int != int(seat["ply"]):
                return 409, {"error": "stale_ply", "expected_ply": seat["ply"]}
            if action == "move":
                if not isinstance(uci, str) or uci not in seat["legal_moves"]:
                    return 400, {"error": "illegal_move"}
            else:
                uci = str(uci or "")
            existing = self.human_moves.get((game_id, ply_int))
            if existing is not None:
                if existing["action"] == action and (action == "resign" or existing["uci"] == uci):
                    return 200, {"ok": True, "game_id": game_id, "ply": ply_int, "uci": uci, "action": action}
                return 409, {"error": "already_moved"}
            if is_claiming:
                seat["token"] = token
                tid = seat.get("tournament_id")
                if tid:
                    self.claimed_tokens[tid] = token
                    while len(self.claimed_tokens) > 20:
                        self.claimed_tokens.pop(next(iter(self.claimed_tokens)))
            self.human_moves[(game_id, ply_int)] = {
                "uci": uci,
                "action": action,
                "received_ms": int(self.clock() * 1000),
            }
            resp: dict = {"ok": True, "game_id": game_id, "ply": ply_int, "uci": uci, "action": action}
            if is_claiming:
                resp["claimed"] = True
            return 200, resp

    # ----- clips

    def ingest_clip_audio(self, name: str, data: bytes) -> dict:
        if not CLIP_NAME.fullmatch(name):
            raise ValueError("bad clip name")
        if len(data) > MAX_WAV:
            raise ValueError("clip too large")
        if not is_wav(data):
            raise ValueError("not a WAV file")
        atomic_write(self.dir / "clips" / name, data)
        with self.lock:
            self.wavs[name] = len(data)
            pruned = self._prune_wavs()
        return {"ok": True, "name": name, "bytes": len(data), "pruned": pruned}

    def _prune_wavs(self) -> int:
        pruned = 0
        total = sum(self.wavs.values())
        for name in sorted(self.wavs, key=clip_seq):
            if total <= self.clips_cap:
                break
            try:
                (self.dir / "clips" / name).unlink()
            except FileNotFoundError:
                pass
            total -= self.wavs.pop(name)
            pruned += 1
        return pruned

    def ingest_clips(self, clips) -> dict:
        if not isinstance(clips, list):
            raise ValueError("clips must be a JSON list")
        now = self.clock()
        added = 0
        with self.lock:
            for clip in clips:
                if not isinstance(clip, dict) or not isinstance(clip.get("seq"), int) or isinstance(clip.get("seq"), bool):
                    raise ValueError("each clip needs an integer seq")
                audio = clip.get("audio")
                if audio and not (isinstance(audio, str) and CLIP_NAME.fullmatch(audio)):
                    raise ValueError("bad clip audio name")
                tid = clip.get("tournament_id")
                if tid is not None and not (isinstance(tid, str) and 0 < len(tid) <= 200):
                    raise ValueError("bad clip tournament_id")
                held_tid = self._clips_tid()
                if tid and held_tid and tid != held_tid:
                    self.clips.clear()      # clips of a new tournament: the old ones are stale
                have = self.clips.get(clip["seq"])
                if have is not None:
                    if all(have.get(k) == clip.get(k) for k in CLIP_IDENTITY):
                        continue            # idempotent by tournament id + seq
                    # Same seq, other clip: the source renumbered (a fresh viewer starts at 1 again),
                    # so everything held from this seq up belongs to the old numbering.
                    for seq in [s for s in self.clips if s >= clip["seq"]]:
                        del self.clips[seq]
                age = clip.get("age_s")
                entry = {k: v for k, v in clip.items() if not k.startswith("_")}
                entry["_received"] = now
                entry["_age"] = float(age) if isinstance(age, (int, float)) else 0.0
                self.clips[clip["seq"]] = entry
                added += 1
            for seq in sorted(self.clips)[:-MAX_CLIP_META]:
                del self.clips[seq]
            if added:
                data = json.dumps([self.clips[s] for s in sorted(self.clips)], ensure_ascii=False).encode("utf-8")
                try:
                    atomic_write(self.dir / "clips.json", data)
                except OSError as exc:
                    self.log(f"clips persist failed (kept in memory): {exc}")
            last = max(self.clips) if self.clips else 0
        return {"ok": True, "added": added, "last_clip_seq": last}

    def _clips_tid(self) -> str | None:
        """Tournament of the clips held (the newest clip's tag; None for untagged or no clips)."""
        return self.clips[max(self.clips)].get("tournament_id") if self.clips else None

    def clips_after(self, after: int, game: str = "") -> list[dict]:
        now = self.clock()
        with self.lock:
            chosen = [self.clips[s] for s in sorted(self.clips) if s > after]
        out = []
        for clip in chosen:
            if game and clip.get("game") != game:
                continue
            item = {k: v for k, v in clip.items() if not k.startswith("_")}
            item["age_s"] = round(clip["_age"] + max(0.0, now - clip["_received"]), 1)
            out.append(item)
        return out

    def wav_path(self, name: str) -> Path | None:
        if not CLIP_NAME.fullmatch(name):
            return None
        with self.lock:
            known = name in self.wavs
        path = self.dir / "clips" / name
        return path if known and path.is_file() else None

    # ----- thinking

    def _reset_thinking(self, tournament_id: str | None) -> None:
        """Drop only relay cache; full thinking remains in the tournament runner's files."""
        with self.lock:
            for game, plies in list(self.thinking.items()):
                for ply in list(plies):
                    try:
                        self._drop_thinking(game, ply)
                    except OSError as exc:
                        self.log(f"old thinking cache removal failed: {exc}")
            self.thinking.clear()
            self.thinking_tournament = tournament_id
            try:
                atomic_write(self.dir / "thinking.meta.json", json.dumps({"tournament_id": tournament_id}).encode())
            except OSError as exc:
                self.log(f"thinking scope persist failed (kept in memory): {exc}")

    def ingest_thinking(self, rec) -> dict:
        if not isinstance(rec, dict):
            raise ValueError("thinking must be a JSON object")
        game, ply, text, base = rec.get("game"), rec.get("ply"), rec.get("text"), rec.get("from", 0)
        if not (isinstance(game, str) and SAFE_ID.fullmatch(game)):
            raise ValueError("bad game id")
        if not (isinstance(ply, int) and 1 <= ply <= THINK_MAX_PLY):
            raise ValueError("bad ply")
        if not isinstance(text, str) or not isinstance(base, int) or base < 0:
            raise ValueError("bad text or from")
        data = text.encode("utf-8")
        if len(data) > THINK_TAIL_MAX:      # keep the newest 64 KB, never mid-character
            cut = len(data) - THINK_TAIL_MAX
            while cut < len(data) and 0x80 <= data[cut] <= 0xBF:
                cut += 1
            data, base = data[cut:], base + cut
        now = self.clock()
        stored = {"base": base, "data": data, "received": now}
        with self.lock:
            if "tournament_id" in rec and rec["tournament_id"] != self.thinking_tournament:
                raise ValueError("thinking belongs to a different tournament")
            try:
                atomic_write(self.dir / "thinking" / game / f"{ply}.json",
                             json.dumps({"from": base, "text": data.decode("utf-8", errors="replace"),
                                         "received": now, "tournament_id": self.thinking_tournament},
                                        ensure_ascii=False).encode("utf-8"))
            except OSError as exc:
                self.log(f"thinking persist failed (kept in memory): {exc}")
            plies = self.thinking.setdefault(game, {})
            plies[ply] = stored
            for old in sorted(plies)[:-THINK_PLIES_PER_GAME]:
                self._drop_thinking(game, old)
            self._prune_thinking()
        return {"ok": True, "game": game, "ply": ply, "size": base + len(data)}

    def _drop_thinking(self, game: str, ply: int) -> None:
        self.thinking.get(game, {}).pop(ply, None)
        try:
            (self.dir / "thinking" / game / f"{ply}.json").unlink()
        except FileNotFoundError:
            pass
        if game in self.thinking and not self.thinking[game]:
            del self.thinking[game]
            try:
                (self.dir / "thinking" / game).rmdir()
            except OSError:
                pass

    def thinking_bytes(self) -> int:
        with self.lock:
            return sum(len(r["data"]) for plies in self.thinking.values() for r in plies.values())

    def _prune_thinking(self) -> None:
        total = self.thinking_bytes()
        if total <= self.think_cap:
            return
        order = sorted(((r["received"], g, p) for g, plies in self.thinking.items() for p, r in plies.items()))
        for _, game, ply in order:
            if total <= self.think_cap:
                break
            total -= len(self.thinking[game][ply]["data"])
            self._drop_thinking(game, ply)

    def read_thinking(self, game: str, ply: int, since: int) -> dict:
        with self.lock:
            rec = self.thinking.get(game, {}).get(ply)
        if rec is None:
            return {"exists": False, "size": 0, "text": "", "from": 0, "truncated": False}
        return read_tail(rec["base"], rec["data"], since)

    # ----- version and health

    def set_version(self, version) -> dict:
        if not isinstance(version, (str, int, float)) or len(str(version)) > 100:
            raise ValueError("bad version")
        self.version = version
        atomic_write(self.dir / "version.json", json.dumps({"version": version}).encode())
        return {"ok": True, "version": version}

    def health(self) -> dict:
        st = self.state
        with self.lock:
            last = max(self.clips) if self.clips else 0
            n = len(self.clips)
            clips_tid = self._clips_tid()
            wav_bytes = sum(self.wavs.values())
        used = wav_bytes + self.thinking_bytes() + (st["gz_len"] if st else 0)
        try:
            free = shutil.disk_usage(self.dir).free // (1024 * 1024)
        except OSError:
            free = None
        return {"ok": True, "state_age_s": self.state_age(), "state_updated_epoch_ms": st["updated"] if st else None,
                "tournament_id": st["id"] if st else None, "last_clip_seq": last, "clips": n,
                "clips_tournament_id": clips_tid, "clip_wavs": len(self.wavs), "archived": len(self.archive),
                "memory_bytes": len(self.memory or b""), "disk_mb": round(used / (1024 * 1024), 1), "disk_free_mb": free}


# ---------------------------------------------------------------- HTTP

class BaseHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30
    store: Store
    log = staticmethod(print)

    def log_message(self, fmt, *args) -> None:  # quiet console
        pass

    def _send(self, code: int, body: bytes, kind: str, headers: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        if not headers or "Cache-Control" not in headers:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, payload, code: int = 200) -> None:
        self._send(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json")

    def _not_found(self) -> None:
        self._send(404, b"not found", "text/plain")


class PublicHandler(BaseHandler):
    def do_GET(self) -> None:  # noqa: N802
        try:
            self._route()
        except (BrokenPipeError, ConnectionResetError):
            pass

    do_HEAD = do_GET

    def _reject_method(self) -> None:
        self.close_connection = True
        self._not_found()

    def do_POST(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        if url.path != "/api/human-move":
            self._reject_method()
            return
        try:
            length = int(self.headers.get("Content-Length") or -1)
        except ValueError:
            length = -1
        if length < 0:
            self.close_connection = True
            self._json({"error": "Content-Length required"}, 411)
            return
        if length > MAX_HUMAN_MOVE_BODY:
            self.close_connection = True
            self._json({"error": "body too large"}, 413)
            return
        body = self.rfile.read(length)
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json({"error": "invalid_json"}, 400)
            return
        code, resp = self.store.submit_human_move(payload)
        self._json(resp, code)

    do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _reject_method

    def _route(self) -> None:
        url = urlparse(self.path)
        query = parse_qs(url.query)
        path = url.path
        store = self.store
        if path == "/api/tournament":
            since = (query.get("since") or [None])[0]
            wanted = (query.get("id") or [""])[0]
            gz_ok = "gzip" in (self.headers.get("Accept-Encoding") or "").lower()
            current = store.state["id"] if store.state else None
            if wanted and wanted != current:
                code, body, gz = store.archive_response(wanted, gz_ok)
            else:
                code, body, gz = store.state_response(since, gz_ok)
            headers = {"Vary": "Accept-Encoding"}
            if gz:
                headers["Content-Encoding"] = "gzip"
            self._send(code, body, "application/json", headers)
        elif path == "/api/commentary":
            try:
                after = int((query.get("after") or ["0"])[0] or 0)
            except ValueError:
                after = 0
            game = (query.get("game") or [""])[0]
            if game and not SAFE_ID.fullmatch(game):
                self._json({"enabled": True, "clips": [], "error": "bad game id"}, 400)
                return
            self._json({"enabled": True, "clips": store.clips_after(after, game), "quiet_s": 0, "held": False})
        elif path.startswith("/api/commentary/audio/"):
            name = unquote(path[len("/api/commentary/audio/"):])
            wav = store.wav_path(name)
            if wav is None:
                self._not_found()
                return
            try:
                data = wav.read_bytes()
            except OSError:
                self._not_found()
                return
            self._send(200, data, "audio/wav", {"Cache-Control": "public, max-age=86400, immutable"})
        elif path == "/api/thinking":
            game = (query.get("game") or [""])[0]
            try:
                ply = int((query.get("ply") or [""])[0])
                since = int((query.get("since") or ["0"])[0] or 0)
            except ValueError:
                self._json({"error": "ply and since must be whole numbers"}, 400)
                return
            wanted = (query.get("id") or [""])[0]
            if not SAFE_ID.fullmatch(game) or (wanted and not SAFE_ID.fullmatch(wanted)) or not 1 <= ply <= THINK_MAX_PLY or since < 0:
                self._json({"error": "bad game, id, ply or since"}, 400)
                return
            self._json(store.read_thinking(game, ply, since))
        elif path == "/api/analyze":
            self._json({"enabled": False})
        elif path == "/api/tournaments":
            self._json(store.tournaments())
        elif path == "/api/memory":
            self._send(200, store.memory_response(), "application/json")
        elif path == "/api/viewer-version":
            self._json({"version": store.version})
        elif path == "/healthz":
            self._json(store.health())
        else:
            self._not_found()


class IngestHandler(BaseHandler):
    token: bytes = b""

    def _authorized(self) -> bool:
        given = (self.headers.get("X-Ingest-Token") or "").encode("utf-8")
        return bool(self.token) and hmac.compare_digest(given, self.token)

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        path = url.path
        if path == "/healthz":
            self._json(self.store.health())
        elif path == "/ingest/archive-index":
            self._json(self.store.archive_index())
        elif path == "/ingest/human-move":
            if not self._authorized():
                self.close_connection = True
                self._json({"error": "bad token"}, 403)
                self.log(f"ingest {path} refused: bad token")
                return
            query = parse_qs(url.query)
            game = (query.get("game") or [""])[0]
            ply_raw = (query.get("ply") or [""])[0]
            try:
                ply = int(ply_raw)
            except ValueError:
                ply = -1
            if not SAFE_GAME_ID.fullmatch(game) or ply < 0:
                self._json({"error": "bad game or ply"}, 400)
                return
            self._json(self.store.get_human_move(game, ply))
        elif path == "/ingest/human-control":
            if not self._authorized():
                self.close_connection = True
                self._json({"error": "bad token"}, 403)
                self.log(f"ingest {path} refused: bad token")
                return
            query = parse_qs(url.query)
            tid = (query.get("tournament_id") or [""])[0].strip()
            after_raw = (query.get("after") or ["0"])[0]
            try:
                after = int(after_raw)
            except ValueError:
                after = -1
            if not SAFE_ID.fullmatch(tid) or after < 0:
                self._json({"error": "bad tournament_id or after"}, 400)
                return
            self._json(self.store.get_human_control(tid, after))
        else:
            self._not_found()

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if not self._authorized():
            self.close_connection = True
            self._json({"error": "bad token"}, 403)
            self.log(f"ingest {path} refused: bad token")
            return
        try:
            length = int(self.headers.get("Content-Length") or -1)
        except ValueError:
            length = -1
        if length < 0:
            self.close_connection = True
            self._json({"error": "Content-Length required"}, 411)
            return
        if length > MAX_BODY:
            self.close_connection = True
            self._json({"error": "body too large"}, 413)
            self.log(f"ingest {path} refused: {length} bytes")
            return
        body = self.rfile.read(length)
        if (self.headers.get("Content-Encoding") or "").lower() == "gzip" and body[:2] != b"\x1f\x8b":
            self._json({"error": "body is not gzip"}, 400)
            return
        store = self.store
        try:
            if path == "/ingest/state":
                result = store.ingest_state(body)
            elif path.startswith("/ingest/clip-audio/"):
                result = store.ingest_clip_audio(unquote(path[len("/ingest/clip-audio/"):]), body)
            elif path == "/ingest/clips":
                result = store.ingest_clips(json.loads(self._plain(body)))
            elif path == "/ingest/thinking":
                result = store.ingest_thinking(json.loads(self._plain(body)))
            elif path == "/ingest/version":
                result = store.set_version((json.loads(self._plain(body)) or {}).get("version"))
            elif path == "/ingest/archive":
                result = store.ingest_archive(body)
            elif path == "/ingest/memory":
                result = store.ingest_memory(body)
            elif path == "/ingest/human-seat":
                result = store.set_human_seat(json.loads(self._plain(body)))
            else:
                self._not_found()
                return
        except (ValueError, TypeError, AttributeError) as exc:
            self._json({"error": str(exc)}, 400)
            self.log(f"ingest {path} {length}B rejected: {exc}")
            return
        except OSError as exc:
            self._json({"error": "storage error"}, 500)
            self.log(f"ingest {path} {length}B storage error: {exc}")
            return
        self._json(result)
        brief = {k: v for k, v in result.items() if k in ("id", "updated_epoch_ms", "name", "added", "last_clip_seq", "game", "ply", "size", "pruned", "version", "archived", "players", "bytes")}
        self.log(f"ingest {path} {length}B ok {json.dumps(brief)}")

    @staticmethod
    def _plain(body: bytes) -> bytes:
        return bounded_gunzip(body, MAX_BODY) if body[:2] == b"\x1f\x8b" else body


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64


def make_servers(store: Store, token: bytes, public_host: str, public_port: int, ingest_port: int, log=print):
    public = type("Public", (PublicHandler,), {"store": store, "log": staticmethod(log)})
    ingest = type("Ingest", (IngestHandler,), {"store": store, "token": token, "log": staticmethod(log)})
    pub = Server((public_host, public_port), public)
    ing = Server(("127.0.0.1", ingest_port), ingest)   # never exposed
    return pub, ing


def read_token(path: Path) -> bytes:
    try:
        token = path.read_text("utf-8").strip()
    except OSError as exc:
        raise SystemExit(f"token file unreadable: {path} ({exc.__class__.__name__})")
    if len(token) < 16:
        raise SystemExit(f"token file {path} is empty or too short")
    return token.encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--public-host", default="0.0.0.0")
    parser.add_argument("--public-port", type=int, default=8780)
    parser.add_argument("--ingest-port", type=int, default=8781)
    parser.add_argument("--data-dir", type=Path, default=Path("~/acl-chess-relay/data"))
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--log-file", type=Path, help="append log lines here (rotated at 20 MB); default stdout")
    args = parser.parse_args(argv)
    token = read_token(args.token_file.expanduser())
    log = Log(args.log_file.expanduser() if args.log_file else None)
    store = Store(args.data_dir.expanduser(), log=log)
    pub, ing = make_servers(store, token, args.public_host, args.public_port, args.ingest_port, log)
    threading.Thread(target=ing.serve_forever, daemon=True).start()
    health = store.health()
    log(f"relay up: public {args.public_host}:{args.public_port}, ingest 127.0.0.1:{args.ingest_port}, "
        f"data {store.dir}, clips {health['clips']}, state {health['tournament_id']}")
    try:
        pub.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
