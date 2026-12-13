"""Fetch, tag, deduplicate, and summarize Magnus Carlsen OTB and Lichess games."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import chess.pgn

DEFAULT_OUT_DIR = Path(r"C:\dev\chess-harness-codex\out\carlsen-mind\corpus")
PGN_MENTOR_URL = "https://www.pgnmentor.com/players/Carlsen.zip"
LICHESS_USERS = ("DrNykterstein", "DrDrunkenstein")
USER_AGENT = "chess-harness-codex/1.0 (carlsen-mind research)"

EVAL_RE = re.compile(r"\[%eval\s+[^\]]+\]")
CLK_RE = re.compile(r"\[%clk\s+[^\]]+\]")
LICHESS_SITE_RE = re.compile(r"https?://lichess\.org/([A-Za-z0-9]{8,12})")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, data: Any) -> None:
    atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=True) + "\n")


def parse_int(value: str | None) -> int | None:
    if not value:
        return None
    cleaned = value.strip()
    if not cleaned or "?" in cleaned:
        return None
    try:
        return int(cleaned)
    except ValueError:
        return None


def parse_date_parts(date_str: str | None) -> tuple[int | None, int | None, int | None]:
    if not date_str:
        return (None, None, None)
    parts = date_str.strip().replace("-", ".").split(".")
    nums: list[int | None] = []
    for idx in range(3):
        if idx < len(parts) and parts[idx].isdigit():
            val = int(parts[idx])
            nums.append(val if val > 0 else None)
        else:
            nums.append(None)
    return (nums[0], nums[1], nums[2])


def classify_era(year: int | None) -> str:
    if year is None:
        return "unknown"
    if year <= 2004:
        return "childhood_2000_2004"
    if year <= 2009:
        return "rising_gm_2005_2009"
    if year <= 2022:
        return "peak_wcc_2010_2022"
    return "modern_2023_2026"


def infer_time_class(event: str, time_control: str, source: str) -> str:
    ev = event.lower()
    if "bullet" in ev or "ultrabullet" in ev:
        return "bullet"
    if "blitz" in ev:
        return "blitz"
    if "rapid" in ev:
        return "rapid"
    if "classical" in ev or "standard" in ev:
        return "classical"
    tc = time_control.strip()
    if "+" in tc:
        base_str = tc.split("+", 1)[0]
        inc_str = tc.split("+", 1)[1]
        if base_str.isdigit() and inc_str.isdigit():
            est_total = int(base_str) + 40 * int(inc_str)
            if est_total < 180:
                return "bullet"
            if est_total < 480:
                return "blitz"
            if est_total < 1500:
                return "rapid"
            return "classical"
    if source == "pgn_mentor":
        return "classical"
    return "unknown"


def detect_carlsen_side(white: str, black: str, source: str) -> str | None:
    w = white.lower()
    b = black.lower()
    if source == "lichess_DrNykterstein":
        if "drnykterstein" in w:
            return "white"
        if "drnykterstein" in b:
            return "black"
    if source == "lichess_DrDrunkenstein":
        if "drdrunkenstein" in w:
            return "white"
        if "drdrunkenstein" in b:
            return "black"
    w_match = "carlsen" in w
    b_match = "carlsen" in b
    if w_match and not b_match:
        return "white"
    if b_match and not w_match:
        return "black"
    if w_match and b_match:
        if "magnus" in w or w.startswith("carlsen,m") or w.startswith("carlsen, m"):
            return "white"
        return "black"
    return None


def compute_carlsen_result(result: str, color: str) -> str | None:
    res = result.strip()
    if res == "1/2-1/2":
        return "draw"
    if res == "1-0":
        return "win" if color == "white" else "loss"
    if res == "0-1":
        return "win" if color == "black" else "loss"
    return None


def download_pgn_mentor(raw_dir: Path, force: bool = False, timeout: int = 60) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "Carlsen.zip"
    if zip_path.exists() and zip_path.stat().st_size > 100_000 and not force:
        print(f"[pgn_mentor] Using cached {zip_path} ({zip_path.stat().st_size} bytes)")
        return zip_path
    print(f"[pgn_mentor] Downloading {PGN_MENTOR_URL} ...")
    req = urllib.request.Request(PGN_MENTOR_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    tmp = zip_path.with_suffix(".zip.tmp")
    tmp.write_bytes(data)
    tmp.replace(zip_path)
    print(f"[pgn_mentor] Saved {zip_path} ({len(data)} bytes)")
    return zip_path


def extract_pgn_texts_from_zip(zip_path: Path) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if name.lower().endswith(".pgn"):
                raw = zf.read(name)
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    text = raw.decode("latin-1", errors="replace")
                out.append((name, text))
    return out


def stream_lichess_user(
    username: str,
    raw_dir: Path,
    max_seconds: int = 90,
    max_games: int = 0,
    until_ms: int | None = None,
    append: bool = False,
    since_ms: int | None = None,
    write_raw: bool = True,
) -> tuple[Path | None, dict[str, Any], str]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    pgn_path = raw_dir / f"lichess_{username}.pgn"
    url = (
        f"https://lichess.org/api/games/user/{username}"
        f"?evals=true&clocks=true&opening=true&pgnInJson=false"
    )
    if until_ms is not None:
        url += f"&until={until_ms}"
    if since_ms is not None:
        url += f"&since={since_ms}"
    if max_games > 0:
        url += f"&max={max_games}"

    print(
        f"[lichess:{username}] Streaming (cap {max_seconds}s, until={until_ms}, since={since_ms}) ..."
    )
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/x-chess-pgn",
            "User-Agent": USER_AGENT,
        },
    )
    start = time.monotonic()
    chunks: list[bytes] = []
    total_bytes = 0
    games_est = 0
    timed_out = False
    error_msg: str | None = None

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            while True:
                if time.monotonic() - start >= max_seconds:
                    timed_out = True
                    break
                line = resp.readline()
                if not line:
                    break
                chunks.append(line)
                total_bytes += len(line)
                if line.startswith(b"[Event "):
                    games_est += 1
                    if max_games > 0 and games_est >= max_games:
                        # Drain trailing lines of last game briefly? Better to read until blank+next or stop after a short read.
                        pass
                if games_est > 0 and games_est % 250 == 0 and line.startswith(b"[Event "):
                    elapsed = time.monotonic() - start
                    print(f"[lichess:{username}]   streamed ~{games_est} games ({total_bytes // 1024} KB in {elapsed:.1f}s)")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        error_msg = str(exc)
        print(f"[lichess:{username}] Stream ended early: {error_msg}")

    raw_text = b"".join(chunks).decode("utf-8", errors="replace")
    # If stopped mid-stream, drop any trailing incomplete game after the last double newline if it has no moves/result
    if timed_out and "[Event " in raw_text:
        last_ev = raw_text.rfind("[Event ")
        tail = raw_text[last_ev:]
        if not any(tok in tail for tok in (" 1-0", " 0-1", " 1/2-1/2", "\n1-0", "\n0-1", "\n1/2-1/2")):
            raw_text = raw_text[:last_ev].rstrip() + "\n\n"

    saved_path: Path | None = None
    if write_raw:
        mode = "a" if append and pgn_path.exists() else "w"
        with pgn_path.open(mode, encoding="utf-8") as fh:
            if mode == "a":
                fh.write("\n\n")
            fh.write(raw_text)
        saved_path = pgn_path

    elapsed = round(time.monotonic() - start, 2)
    print(f"[lichess:{username}] Done: ~{games_est} games, {total_bytes} bytes in {elapsed}s (cap_reached={timed_out})")
    return saved_path, {
        "username": username,
        "pgn_path": str(saved_path) if saved_path is not None else None,
        "bytes_fetched": total_bytes,
        "games_estimated": games_est,
        "elapsed_seconds": elapsed,
        "cap_reached": timed_out,
        "error": error_msg,
        "requested_until_ms": until_ms,
        "requested_since_ms": since_ms,
    }, raw_text


def load_existing_jsonl(jsonl_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("dedup_key"):
                records.append(rec)
    return records


def utc_header_to_ms(date_str: str | None, time_str: str | None) -> int | None:
    if not date_str or not time_str:
        return None
    y, m, d = parse_date_parts(date_str)
    if not (y and m and d):
        return None
    tparts = time_str.strip().split(":")
    if len(tparts) != 3 or not all(p.isdigit() for p in tparts):
        return None
    hh, mm, ss = int(tparts[0]), int(tparts[1]), int(tparts[2])
    try:
        import datetime as dt

        stamp = dt.datetime(y, m, d, hh, mm, ss, tzinfo=dt.timezone.utc)
        return int(stamp.timestamp() * 1000)
    except ValueError:
        return None


def iter_parsed_games(pgn_text: str, source: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    stream = io.StringIO(pgn_text)
    exporter_cls = chess.pgn.StringExporter

    while True:
        game = chess.pgn.read_game(stream)
        if game is None:
            break
        headers = game.headers
        white = headers.get("White", "")
        black = headers.get("Black", "")
        color = detect_carlsen_side(white, black, source)
        if color is None:
            continue
        result = headers.get("Result", "*")
        carlsen_result = compute_carlsen_result(result, color)
        if carlsen_result is None:
            continue

        # Skip non-standard chess variants on Lichess (e.g., Chess960, Atomic, Horde) unless standard
        variant = headers.get("Variant", "Standard").strip().lower()
        if variant not in ("", "standard", "from position"):
            continue
        if headers.get("FEN") or headers.get("SetUp") == "1":
            # Skip non-standard starting positions (Chess960 / puzzles) to keep standard chess clean
            continue

        uci_moves: list[str] = []
        node = game
        while node.variations:
            nxt = node.variation(0)
            uci_moves.append(nxt.move.uci())
            node = nxt
        if len(uci_moves) < 4:
            continue

        raw_pgn = game.accept(exporter_cls(headers=True, variations=False, comments=True))
        date_str = headers.get("UTCDate") or headers.get("Date") or "????.??.??"
        year, month, day = parse_date_parts(date_str)
        event = headers.get("Event", "")
        site = headers.get("Site", "")
        time_control = headers.get("TimeControl", "")
        opponent = black if color == "white" else white
        carlsen_elo = parse_int(headers.get("WhiteElo") if color == "white" else headers.get("BlackElo"))
        opponent_elo = parse_int(headers.get("BlackElo") if color == "white" else headers.get("WhiteElo"))

        has_evals = bool(EVAL_RE.search(raw_pgn))
        has_clocks = bool(CLK_RE.search(raw_pgn))
        moves_hash = hashlib.sha1(" ".join(uci_moves).encode("ascii")).hexdigest()[:16]

        lichess_match = LICHESS_SITE_RE.search(site)
        if lichess_match:
            dedup_key = f"lichess:{lichess_match.group(1)}"
        else:
            opp_surname = opponent.split(",")[0].strip().lower()[:16]
            dedup_key = f"otb:{year or 0}:{color}:{carlsen_result}:{opp_surname}:{moves_hash}"

        utc_ms = utc_header_to_ms(headers.get("UTCDate") or date_str, headers.get("UTCTime"))
        game_id = hashlib.sha1(f"{dedup_key}:{source}:{date_str}".encode("utf-8")).hexdigest()[:16]

        records.append(
            {
                "game_id": game_id,
                "dedup_key": dedup_key,
                "source": source,
                "time_class": infer_time_class(event, time_control, source),
                "era": classify_era(year),
                "carlsen_color": color,
                "carlsen_result": carlsen_result,
                "result": result,
                "date": date_str,
                "year": year,
                "month": month,
                "day": day,
                "utc_ms": utc_ms,
                "opponent": opponent,
                "carlsen_elo": carlsen_elo,
                "opponent_elo": opponent_elo,
                "has_evals": has_evals,
                "has_clocks": has_clocks,
                "event": event,
                "site": site,
                "eco": headers.get("ECO", ""),
                "opening": headers.get("Opening", ""),
                "time_control": time_control,
                "plies": len(uci_moves),
                "moves_hash": moves_hash,
                "pgn": raw_pgn,
            }
        )
    return records


def record_richness(rec: dict[str, Any]) -> tuple[int, int, int, int]:
    return (
        1 if rec.get("has_evals") else 0,
        1 if rec.get("has_clocks") else 0,
        1 if rec.get("carlsen_elo") else 0,
        1 if rec.get("day") else 0,
    )


def deduplicate_and_sort(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    by_key: dict[str, dict[str, Any]] = {}
    dups = 0
    for rec in records:
        key = rec["dedup_key"]
        prev = by_key.get(key)
        if prev is None:
            by_key[key] = rec
        else:
            dups += 1
            if record_richness(rec) > record_richness(prev):
                by_key[key] = rec
    deduped = list(by_key.values())
    deduped.sort(
        key=lambda r: (
            r.get("year") or 9999,
            r.get("month") or 99,
            r.get("day") or 99,
            r.get("utc_ms") or 0,
            r.get("source", ""),
            r.get("game_id", ""),
        )
    )
    return deduped, dups


def build_summary(records: list[dict[str, Any]], duplicates_removed: int, lichess_meta: dict[str, Any]) -> dict[str, Any]:
    by_source = Counter(r["source"] for r in records)
    by_era = Counter(r["era"] for r in records)
    by_result = Counter(r["carlsen_result"] for r in records)
    by_time_class = Counter(r["time_class"] for r in records)
    eval_count = sum(1 for r in records if r["has_evals"])
    clock_count = sum(1 for r in records if r["has_clocks"])

    dated = [r for r in records if r.get("year") is not None]
    earliest = dated[0] if dated else (records[0] if records else None)
    latest = dated[-1] if dated else (records[-1] if records else None)

    return {
        "total_games": len(records),
        "duplicates_removed": duplicates_removed,
        "by_source": dict(by_source),
        "by_era": dict(by_era),
        "by_result": dict(by_result),
        "by_time_class": dict(by_time_class),
        "with_evals": eval_count,
        "with_clocks": clock_count,
        "earliest_game": (
            {
                "date": earliest["date"],
                "event": earliest["event"],
                "opponent": earliest["opponent"],
                "carlsen_color": earliest["carlsen_color"],
                "carlsen_result": earliest["carlsen_result"],
                "source": earliest["source"],
            }
            if earliest
            else None
        ),
        "latest_game": (
            {
                "date": latest["date"],
                "event": latest["event"],
                "opponent": latest["opponent"],
                "carlsen_color": latest["carlsen_color"],
                "carlsen_result": latest["carlsen_result"],
                "source": latest["source"],
            }
            if latest
            else None
        ),
        "lichess_cursors": lichess_meta,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch and deduplicate Carlsen OTB and Lichess games.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--skip-otb", action="store_true")
    parser.add_argument("--skip-lichess", action="store_true")
    parser.add_argument("--force-otb", action="store_true")
    parser.add_argument("--resume-lichess", action="store_true", help="Resume Lichess fetch using saved oldest_utc_ms cursor")
    parser.add_argument("--lichess-seconds-per-user", type=int, default=75, help="Max stream seconds per Lichess account (total <= 180s)")
    parser.add_argument("--lichess-max-games", type=int, default=0, help="Optional max games per Lichess account (0 = time-capped)")
    parser.add_argument("--extra-pgn", type=Path, action="append", default=[])
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    raw_dir = out_dir / "raw"
    cursors_path = out_dir / "lichess_cursors.json"
    existing_cursors: dict[str, Any] = {}
    if cursors_path.exists():
        try:
            existing_cursors = json.loads(cursors_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing_cursors = {}

    jsonl_path = out_dir / "carlsen_all.jsonl"
    incremental_resume = bool(
        args.resume_lichess
        and jsonl_path.is_file()
        and not args.force_otb
        and not args.extra_pgn
    )

    all_records: list[dict[str, Any]] = []
    existing_count = 0
    lichess_meta: dict[str, Any] = dict(existing_cursors)

    if incremental_resume:
        existing_records = load_existing_jsonl(jsonl_path)
        existing_count = len(existing_records)
        existing_keys = {str(r["dedup_key"]) for r in existing_records}
        print(f"[corpus] Incremental resume: loaded {existing_count} existing games from {jsonl_path}")

        new_records: list[dict[str, Any]] = []
        if not args.skip_lichess:
            per_user_sec = min(90, max(10, args.lichess_seconds_per_user))
            chunks_dir = raw_dir / "chunks"
            for user in LICHESS_USERS:
                source_name = f"lichess_{user}"
                prev_meta = existing_cursors.get(user) if isinstance(existing_cursors.get(user), dict) else {}
                existing_oldest = prev_meta.get("oldest_utc_ms")
                existing_newest = prev_meta.get("newest_utc_ms")
                if existing_oldest is None or existing_newest is None:
                    user_existing_utcs = [
                        int(r["utc_ms"])
                        for r in existing_records
                        if r.get("source") == source_name and r.get("utc_ms") is not None
                    ]
                    if existing_oldest is None and user_existing_utcs:
                        existing_oldest = min(user_existing_utcs)
                    if existing_newest is None and user_existing_utcs:
                        existing_newest = max(user_existing_utcs)

                until_ms = int(existing_oldest) - 1 if existing_oldest is not None else None
                _, stream_info, chunk_text = stream_lichess_user(
                    user,
                    raw_dir,
                    max_seconds=per_user_sec,
                    max_games=args.lichess_max_games,
                    until_ms=until_ms,
                    write_raw=False,
                )
                fetch_direction = "backward"
                if (
                    stream_info["bytes_fetched"] == 0
                    and not stream_info.get("error")
                    and existing_newest is not None
                ):
                    forward_sec = min(20, per_user_sec)
                    _, fwd_info, fwd_text = stream_lichess_user(
                        user,
                        raw_dir,
                        max_seconds=forward_sec,
                        max_games=args.lichess_max_games,
                        since_ms=int(existing_newest) + 1,
                        write_raw=False,
                    )
                    stream_info = fwd_info
                    chunk_text = fwd_text
                    fetch_direction = "forward"
                    stream_info["backward_exhausted"] = True

                stream_info["fetch_direction"] = fetch_direction
                parsed = iter_parsed_games(chunk_text, source_name) if chunk_text.strip() else []
                new_for_user = [r for r in parsed if str(r["dedup_key"]) not in existing_keys]
                if parsed and new_for_user:
                    chunks_dir.mkdir(parents=True, exist_ok=True)
                    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
                    chunk_path = chunks_dir / f"lichess_{user}_{fetch_direction}_{stamp}.pgn"
                    atomic_write_text(chunk_path, chunk_text)
                    stream_info["pgn_path"] = str(chunk_path)

                chunk_utcs = [int(r["utc_ms"]) for r in parsed if r.get("utc_ms") is not None]
                oldest_candidates = [
                    int(v)
                    for v in (existing_oldest, min(chunk_utcs) if chunk_utcs else None)
                    if v is not None
                ]
                newest_candidates = [
                    int(v)
                    for v in (existing_newest, max(chunk_utcs) if chunk_utcs else None)
                    if v is not None
                ]
                stream_info["oldest_utc_ms"] = min(oldest_candidates) if oldest_candidates else None
                stream_info["newest_utc_ms"] = max(newest_candidates) if newest_candidates else None
                stream_info["chunk_parsed_games"] = len(parsed)
                stream_info["chunk_new_games"] = len(new_for_user)
                prev_parsed = int(prev_meta.get("parsed_standard_games") or 0)
                stream_info["parsed_standard_games"] = prev_parsed + len(new_for_user)
                lichess_meta[user] = stream_info
                print(
                    f"[lichess:{user}] Incremental ({fetch_direction}): "
                    f"parsed {len(parsed)} standard games ({len(new_for_user)} new)"
                )
                new_records.extend(parsed)
                for rec in new_for_user:
                    existing_keys.add(str(rec["dedup_key"]))

        all_records = existing_records + new_records
    else:
        if not args.skip_otb:
            zip_path = download_pgn_mentor(raw_dir, force=args.force_otb)
            for inner_name, text in extract_pgn_texts_from_zip(zip_path):
                parsed = iter_parsed_games(text, "pgn_mentor")
                print(f"[pgn_mentor] Parsed {len(parsed)} games from {inner_name}")
                all_records.extend(parsed)

        for extra_path in args.extra_pgn:
            if extra_path.exists():
                text = extra_path.read_text(encoding="utf-8", errors="replace")
                parsed = iter_parsed_games(text, f"extra_{extra_path.stem}")
                print(f"[extra] Parsed {len(parsed)} games from {extra_path}")
                all_records.extend(parsed)

        if not args.skip_lichess:
            per_user_sec = min(90, max(10, args.lichess_seconds_per_user))
            for user in LICHESS_USERS:
                until_ms = None
                append = False
                if args.resume_lichess and user in existing_cursors:
                    oldest = existing_cursors[user].get("oldest_utc_ms")
                    if oldest:
                        until_ms = int(oldest) - 1
                        append = True
                pgn_path, stream_info, _ = stream_lichess_user(
                    user,
                    raw_dir,
                    max_seconds=per_user_sec,
                    max_games=args.lichess_max_games,
                    until_ms=until_ms,
                    append=append,
                    write_raw=True,
                )
                assert pgn_path is not None
                text = pgn_path.read_text(encoding="utf-8", errors="replace")
                source_name = f"lichess_{user}"
                parsed = iter_parsed_games(text, source_name)
                utc_vals = [r["utc_ms"] for r in parsed if r.get("utc_ms") is not None]
                stream_info["parsed_standard_games"] = len(parsed)
                stream_info["oldest_utc_ms"] = min(utc_vals) if utc_vals else None
                stream_info["newest_utc_ms"] = max(utc_vals) if utc_vals else None
                lichess_meta[user] = stream_info
                print(f"[lichess:{user}] Parsed {len(parsed)} standard games")
                all_records.extend(parsed)
        else:
            for user in LICHESS_USERS:
                pgn_path = raw_dir / f"lichess_{user}.pgn"
                if pgn_path.exists():
                    text = pgn_path.read_text(encoding="utf-8", errors="replace")
                    parsed = iter_parsed_games(text, f"lichess_{user}")
                    print(f"[lichess:{user}] Loaded {len(parsed)} cached standard games")
                    all_records.extend(parsed)

    deduped, dups_removed = deduplicate_and_sort(all_records)
    if incremental_resume and len(deduped) < existing_count:
        print(
            f"[corpus] Refusing to shrink corpus from {existing_count} to {len(deduped)} games",
            file=sys.stderr,
        )
        return 1

    if incremental_resume:
        counts_by_source = Counter(r.get("source", "") for r in deduped)
        for user in LICHESS_USERS:
            meta_entry = lichess_meta.get(user)
            if isinstance(meta_entry, dict):
                meta_entry["parsed_standard_games"] = int(counts_by_source.get(f"lichess_{user}", 0))

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_jsonl = jsonl_path.with_suffix(".jsonl.tmp")
    with tmp_jsonl.open("w", encoding="utf-8") as fh:
        for rec in deduped:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
    tmp_jsonl.replace(jsonl_path)

    atomic_write_json(cursors_path, lichess_meta)
    summary = build_summary(deduped, dups_removed, lichess_meta)
    summary_path = out_dir / "corpus_summary.json"
    atomic_write_json(summary_path, summary)

    print(
        f"[corpus] Wrote {len(deduped)} unique games (removed {dups_removed} dups) -> {jsonl_path}\n"
        f"[corpus] Summary -> {summary_path}\n"
        f"[corpus] Eras: {summary['by_era']}\n"
        f"[corpus] Sources: {summary['by_source']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
