"""Self-improving round-robin calibration tournament runner for uci_natural_theory.

Runs local UCI matches (e.g. uci_natural_theory vs Playbook-chess vs Stockfish 19 D1/D2),
triggers PyTorch training after every uci_natural_theory game, logs weight/loss
progression, and writes viewer-compatible state.json + PGNs under --out-dir.

Never touches the live marvijo.com/ai-chess relay unless --relay-ingest is passed.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_FALLBACK = Path(r"C:\dev\chess-harness-codex")
ENGINE_DIR = ROOT / "engines" / "uci-natural-theory"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from torch_trainer import train_weights  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "natural-theory-tournament.json"
DEFAULT_OUT_DIR = ROOT / "out" / "uci-natural-theory-tournament"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for _ in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    path.write_text(text, encoding="utf-8")
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass


def resolve_engine_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p
    cand1 = ROOT / raw_path
    if cand1.exists():
        return cand1
    cand2 = MAIN_REPO_FALLBACK / raw_path
    if cand2.exists():
        return cand2
    # Also check SF19 pointer in main repo if stockfish is requested
    if "stockfish" in raw_path.lower():
        sf_ptr = MAIN_REPO_FALLBACK / "out" / "sf19" / "sf19-path.txt"
        if sf_ptr.exists():
            target = Path(sf_ptr.read_text(encoding="utf-8").strip())
            if target.exists():
                return target
    raise FileNotFoundError(f"Engine binary not found: {raw_path}")


class UciClient:
    def __init__(self, spec: dict[str, Any], thinking_file: Path | None = None) -> None:
        self.spec = spec
        self.name = str(spec["name"])
        self.path = resolve_engine_path(str(spec["path"]))
        self.depth = spec.get("depth")
        self.thinking_file = thinking_file
        self.options = dict(spec.get("options") or {})
        if thinking_file is not None and "theory" in self.name.lower():
            self.options["ThinkingFile"] = str(thinking_file)

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        argv = [str(self.path)]
        self.proc = subprocess.Popen(
            argv,
            cwd=str(self.path.parent),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.send("uci")
        self.read_until("uciok", 30.0)
        for k, v in self.options.items():
            self.send(f"setoption name {k} value {v}")
        self.send("isready")
        self.read_until("readyok", 30.0)

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def read_until(self, prefix: str, timeout: float = 30.0) -> list[str]:
        assert self.proc.stdout is not None
        deadline = time.monotonic() + timeout
        lines: list[str] = []
        while time.monotonic() < deadline:
            line = self.proc.stdout.readline()
            if line == "":
                raise RuntimeError(f"{self.name} exited unexpectedly; saw {lines[-5:]!r}")
            line = line.rstrip("\r\n")
            lines.append(line)
            if line.startswith(prefix):
                return lines
        raise TimeoutError(f"{self.name} timed out waiting for {prefix!r}")

    def new_game(self) -> None:
        self.send("ucinewgame")
        self.send("isready")
        self.read_until("readyok", 30.0)

    def record_result(self, outcome_token: str) -> None:
        self.send(f"recordresult {outcome_token}")
        self.send("isready")
        self.read_until("readyok", 30.0)

    def go(self, board: chess.Board, movetime_ms: int) -> tuple[chess.Move | None, list[str], int]:
        self.send(f"position fen {board.fen()}")
        if self.depth:
            self.send(f"go depth {int(self.depth)}")
        else:
            self.send(f"go movetime {int(movetime_ms)}")
        t0 = time.perf_counter()
        lines = self.read_until("bestmove ", max(30.0, movetime_ms / 1000.0 + 15.0))
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        best_line = lines[-1]
        parts = best_line.split()
        uci_str = parts[1] if len(parts) >= 2 else "0000"
        if uci_str == "0000":
            return None, lines, elapsed_ms
        mv = chess.Move.from_uci(uci_str)
        if mv not in board.legal_moves:
            raise RuntimeError(f"{self.name} returned illegal move {uci_str} on {board.fen()}")
        return mv, lines, elapsed_ms

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.send("quit")
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


def _extract_comment(lines: list[str]) -> str:
    for line in reversed(lines):
        if line.startswith("info string COMMENT "):
            return line[len("info string COMMENT "):].strip()
        if line.startswith("info string theory "):
            return line[len("info string "):].strip()
        if line.startswith("info string Depth "):
            return line[len("info string "):].strip()
    return ""


def _material_adjudicate(board: chess.Board) -> tuple[str, str]:
    values = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    w_mat = sum(v * chess.popcount(board.pieces_mask(pt, chess.WHITE)) for pt, v in values.items())
    b_mat = sum(v * chess.popcount(board.pieces_mask(pt, chess.BLACK)) for pt, v in values.items())
    diff = w_mat - b_mat
    if diff >= 3:
        return "1-0", f"max plies material adjudication (+{diff} pawns)"
    if diff <= -3:
        return "0-1", f"max plies material adjudication ({diff} pawns)"
    return "1/2-1/2", "max plies draw"


def _elo_update(r_w: float, r_b: float, s_w: float, k: float = 32.0) -> tuple[float, float]:
    exp_w = 1.0 / (1.0 + 10.0 ** ((r_b - r_w) / 400.0))
    delta = k * (s_w - exp_w)
    return r_w + delta, r_b - delta


def _push_relay_state(relay_ingest: str, token: str | None, state: dict[str, Any]) -> None:
    if not relay_ingest:
        return
    url = relay_ingest.rstrip("/") + "/ingest/state"
    body = gzip.compress(json.dumps(state).encode("utf-8"))
    headers = {"Content-Type": "application/json", "Content-Encoding": "gzip"}
    if token:
        headers["X-Ingest-Token"] = token
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=10):
        pass


def run_tournament(
    config_path: Path,
    out_dir: Path,
    games_per_pair: int | None = None,
    movetime_ms: int | None = None,
    max_plies: int | None = None,
    relay_ingest: str = "",
    relay_token: str | None = None,
    train_backend: str = "colab",
) -> dict[str, Any]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    players_spec: list[dict[str, Any]] = list(cfg["players"])
    gpp = int(games_per_pair if games_per_pair is not None else cfg.get("gamesPerPair", 2))
    mt_ms = int(movetime_ms if movetime_ms is not None else cfg.get("movetimeMs", 250))
    plies_cap = int(max_plies if max_plies is not None else cfg.get("maxPlies", 220))
    start_elo = float(cfg.get("startElo", 1500))
    elo_k = float(cfg.get("eloK", 32))
    train_each = bool(cfg.get("trainAfterEachGame", True))

    out_dir.mkdir(parents=True, exist_ok=True)
    thinking_path = out_dir / "theory_thinking.txt"
    state_path = out_dir / "state.json"
    pgn_path = out_dir / "games.pgn"
    summary_path = out_dir / "summary.json"
    weights_path = ENGINE_DIR / "weights.json"
    pt_path = ENGINE_DIR / "weights.pt"
    replay_path = ENGINE_DIR / "replay_buffer.jsonl"
    train_log_path = ENGINE_DIR / "training_log.jsonl"

    slug = f"natural-theory-cal-{time.strftime('%Y%m%d-%H%M%S')}"
    clients: dict[str, UciClient] = {}
    for p in players_spec:
        clients[p["name"]] = UciClient(p, thinking_file=thinking_path)

    # Build pairings (each pair plays gpp games with alternating colors)
    schedule: list[tuple[str, str]] = []
    pairs = list(itertools.combinations([p["name"] for p in players_spec], 2))
    for g_idx in range(gpp):
        for a, b in pairs:
            if g_idx % 2 == 0:
                schedule.append((a, b))
            else:
                schedule.append((b, a))

    elos: dict[str, float] = {p["name"]: start_elo for p in players_spec}
    stats: dict[str, dict[str, Any]] = {
        p["name"]: {
            "name": p["name"],
            "points": 0.0,
            "played": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "invalid_attempts": 0,
            "forfeits": 0,
            "flags": 0,
        }
        for p in players_spec
    }

    state_games: dict[str, dict[str, Any]] = {}
    rounds: list[dict[str, Any]] = []
    pgn_chunks: list[str] = []
    training_progression: list[dict[str, Any]] = []

    def build_and_save_state(current_round: int, finished_all: bool) -> dict[str, Any]:
        standings = []
        ranked = sorted(
            stats.values(),
            key=lambda r: (-r["points"], -r["wins"], -elos[r["name"]], r["name"]),
        )
        for rank, row in enumerate(ranked, start=1):
            e_now = elos[row["name"]]
            standings.append({
                **row,
                "rank": rank,
                "elo": round(e_now, 1),
                "elo_delta": round(e_now - start_elo, 1),
            })
        winner = standings[0]["name"] if finished_all and standings else None
        payload = {
            "id": slug,
            "title": cfg.get("title", "Natural Theory Calibration Round-Robin"),
            "games": state_games,
            "standings": standings,
            "players": [
                {"name": p["name"], "provider": p.get("provider", "uci"), "model": p.get("model", p["name"])}
                for p in players_spec
            ],
            "config": {
                "timeControlMs": int(cfg.get("baseTimeMs", 15000)),
                "incrementMs": int(cfg.get("incrementMs", 200)),
                "movetimeMs": mt_ms,
                "startElo": int(start_elo),
                "eloK": int(elo_k),
                "rounds": len(schedule),
            },
            "current_round": current_round,
            "rounds": rounds,
            "games_total": len(schedule),
            "finished": finished_all,
            "winner": winner,
            "training_progression": training_progression,
            "updated_epoch_ms": int(time.time() * 1000),
        }
        _atomic_write_text(state_path, json.dumps(payload, indent=2))
        if relay_ingest:
            try:
                _push_relay_state(relay_ingest, relay_token, payload)
            except Exception as exc:
                print(f"[warn] relay push failed: {exc}", flush=True)
        return payload

    try:
        for game_num, (white_name, black_name) in enumerate(schedule, start=1):
            gid = f"r{game_num}b1"
            w_cli = clients[white_name]
            b_cli = clients[black_name]
            w_cli.new_game()
            b_cli.new_game()

            board = chess.Board()
            moves_log: list[dict[str, Any]] = []
            pgn_game = chess.pgn.Game()
            pgn_game.headers["Event"] = cfg.get("title", "Natural Theory Calibration")
            pgn_game.headers["Site"] = "Local"
            pgn_game.headers["Date"] = time.strftime("%Y.%m.%d")
            pgn_game.headers["Round"] = str(game_num)
            pgn_game.headers["White"] = white_name
            pgn_game.headers["Black"] = black_name
            pgn_node = pgn_game

            state_games[gid] = {
                "id": gid,
                "board": 1,
                "round": game_num,
                "white": white_name,
                "black": black_name,
                "status": "live",
                "result": "*",
                "termination": "",
                "fen": board.fen(),
                "moves": moves_log,
                "clocks": {"white": 15000, "black": 15000},
            }
            rounds.append({
                "round": game_num,
                "status": "live",
                "pairings": [{"game_id": gid, "white": white_name, "black": black_name}],
            })
            build_and_save_state(game_num, False)

            result = "*"
            termination = ""
            while not board.is_game_over(claim_draw=True) and board.ply() < plies_cap:
                stm_cli = w_cli if board.turn == chess.WHITE else b_cli
                side_str = "white" if board.turn == chess.WHITE else "black"
                mv, raw_lines, elapsed_ms = stm_cli.go(board, mt_ms)
                if mv is None:
                    result = "0-1" if board.turn == chess.WHITE else "1-0"
                    termination = f"{stm_cli.name} forfeit (0000)"
                    stats[stm_cli.name]["forfeits"] += 1
                    break
                san = board.san(mv)
                comment = _extract_comment(raw_lines)
                board.push(mv)
                pgn_node = pgn_node.add_variation(mv, comment=comment)
                moves_log.append({
                    "ply": board.ply(),
                    "side": side_str,
                    "san": san,
                    "uci": mv.uci(),
                    "tries": 1,
                    "elapsed_ms": elapsed_ms,
                    "comment": comment,
                })
                state_games[gid]["fen"] = board.fen()
                if board.ply() % 8 == 0:
                    build_and_save_state(game_num, False)

            if result == "*":
                outcome = board.outcome(claim_draw=True)
                if outcome is not None:
                    result = outcome.result()
                    termination = outcome.termination.name.lower().replace("_", " ")
                else:
                    result, termination = _material_adjudicate(board)

            pgn_game.headers["Result"] = result
            pgn_game.headers["Termination"] = termination
            pgn_chunks.append(str(pgn_game) + "\n")
            _atomic_write_text(pgn_path, "\n".join(pgn_chunks))

            state_games[gid]["status"] = "finished"
            state_games[gid]["result"] = result
            state_games[gid]["termination"] = termination
            state_games[gid]["fen"] = board.fen()
            rounds[-1]["status"] = "finished"

            w_pts = 1.0 if result == "1-0" else (0.0 if result == "0-1" else 0.5)
            b_pts = 1.0 - w_pts
            for name, pts in ((white_name, w_pts), (black_name, b_pts)):
                stats[name]["played"] += 1
                stats[name]["points"] += pts
                if pts == 1.0:
                    stats[name]["wins"] += 1
                elif pts == 0.5:
                    stats[name]["draws"] += 1
                else:
                    stats[name]["losses"] += 1
            elos[white_name], elos[black_name] = _elo_update(
                elos[white_name], elos[black_name], w_pts, k=elo_k
            )

            # Record played game traces for uci_natural_theory (never train on laptop CPU)
            theory_played = ("uci_natural_theory" in (white_name, black_name))
            if theory_played:
                outcome_tok = "white" if result == "1-0" else ("black" if result == "0-1" else "draw")
                clients["uci_natural_theory"].record_result(outcome_tok)
                if train_each and train_backend == "local":
                    tr = train_weights(
                        weights_path=weights_path,
                        pt_path=pt_path,
                        replay_path=replay_path,
                        log_path=train_log_path,
                        epochs=20,
                    )
                    training_progression.append({
                        "game_num": game_num,
                        "match": f"{white_name} vs {black_name}",
                        "result": result,
                        **tr,
                    })
                    print(
                        f"[game {game_num}/{len(schedule)}] {white_name} vs {black_name}: {result} ({board.ply()} plies) | "
                        f"train v{tr.get('version')} loss {tr.get('loss_before')} -> {tr.get('loss_after')}",
                        flush=True,
                    )
                else:
                    print(
                        f"[game {game_num}/{len(schedule)}] {white_name} vs {black_name}: {result} ({board.ply()} plies) | "
                        f"theory trace queued for Colab GPU",
                        flush=True,
                    )
            else:
                print(f"[game {game_num}/{len(schedule)}] {white_name} vs {black_name}: {result} ({board.ply()} plies)", flush=True)

            build_and_save_state(game_num, game_num == len(schedule))

        if train_each and train_backend == "colab":
            try:
                from train_chess_colab import run_colab_training_cycle

                colab_res = run_colab_training_cycle(
                    targets=["theory"],
                    auto_push=False,
                    tracked_state_path=None,
                )
                training_progression.append({"game_num": len(schedule), "match": "Colab Pro+ GPU", **colab_res})
            except Exception as exc:
                training_progression.append({"game_num": len(schedule), "match": "Colab Pro+ GPU", "ok": False, "error": str(exc)})

        final_state = build_and_save_state(len(schedule), True)
        summary = {
            "slug": slug,
            "games_played": len(schedule),
            "movetime_ms": mt_ms,
            "standings": final_state["standings"],
            "training_progression": training_progression,
            "state_path": str(state_path),
            "pgn_path": str(pgn_path),
        }
        _atomic_write_text(summary_path, json.dumps(summary, indent=2))
        return summary
    finally:
        for cli in clients.values():
            cli.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--games-per-pair", type=int, default=None)
    parser.add_argument("--movetime-ms", type=int, default=None)
    parser.add_argument("--max-plies", type=int, default=None)
    parser.add_argument("--relay-ingest", type=str, default="")
    parser.add_argument("--relay-token-file", type=Path, default=None)
    parser.add_argument(
        "--train-backend",
        choices=["colab", "none", "local"],
        default="colab",
        help="Where PyTorch training runs (default: colab Pro+ GPU; never laptop CPU)",
    )
    args = parser.parse_args(argv)

    token = None
    if args.relay_token_file and args.relay_token_file.exists():
        token = args.relay_token_file.read_text(encoding="utf-8").strip()

    summary = run_tournament(
        config_path=args.config,
        out_dir=args.out_dir,
        games_per_pair=args.games_per_pair,
        movetime_ms=args.movetime_ms,
        max_plies=args.max_plies,
        relay_ingest=args.relay_ingest,
        relay_token=token,
        train_backend=args.train_backend,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
