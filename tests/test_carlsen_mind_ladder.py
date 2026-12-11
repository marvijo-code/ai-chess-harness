"""Focused tests for single dynamic-depth Stockfish 19, score/3 ladder, and canonical tournament trophies."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import run_carlsen_mind_forever as runner  # noqa: E402


class CarlsenMindLadderAndTrophiesTest(unittest.TestCase):
    def test_single_stockfish_player_default_and_config_collapse(self):
        players = runner.default_players("v0.9", sf_depth=1, include_sf_d2=True, include_playbook=True)
        sf_players = [p for p in players if "stockfish" in str(p.get("name", "")).lower()]
        self.assertEqual(len(sf_players), 1)
        self.assertEqual(sf_players[0]["key"], "sf19")
        self.assertEqual(sf_players[0]["name"], "Stockfish 19")
        self.assertEqual(sf_players[0]["model"], "stockfish-19")
        self.assertEqual(sf_players[0]["depth"], 1)
        self.assertFalse(any("(D1)" in p["name"] or "(D2)" in p["name"] for p in players))

        cfg_players = [
            {"key": "carlsen", "name": "uci_carlsen_mind v0.9", "provider": "uci", "model": "carlsen", "path": "c"},
            {"key": "sf_d1", "name": "Stockfish 19 (D1)", "provider": "uci", "model": "stockfish-19-d1", "depth": 1, "path": "sf"},
            {"key": "sf_d2", "name": "Stockfish 19 (D2)", "provider": "uci", "model": "stockfish-19-d2", "depth": 2, "path": "sf"},
        ]
        norm = runner._normalize_players_spec(cfg_players, sf_depth=1)
        self.assertEqual([p["name"] for p in norm], ["uci_carlsen_mind v0.9", "Stockfish 19"])
        self.assertEqual(norm[1]["key"], "sf19")
        self.assertEqual(norm[1]["model"], "stockfish-19")

    def test_canonical_names_score3_promotion_and_unwinnable_reset(self):
        self.assertEqual(runner.canonical_player_name("uci_carlsen_mind v0.9"), "uci_carlsen_mind")
        self.assertEqual(runner.canonical_player_name("uci_carlsen_mind v0.10"), "uci_carlsen_mind")
        self.assertEqual(runner.canonical_player_name("Stockfish 19 (D1)"), "Stockfish 19")
        self.assertEqual(runner.canonical_player_name("Stockfish 19 (D2)"), "Stockfish 19")
        self.assertEqual(runner.canonical_player_name("uci_natural_theory"), "uci_natural_theory")

        with tempfile.TemporaryDirectory() as td:
            ladder_path = Path(td) / "ladder.json"
            lad = runner.load_ladder(ladder_path, start_depth=1)

            # Challenger A wins 1, draws 1, wins 1 -> 2.5/3 > 1.5 -> promotes to depth 2 and resets
            e = runner.prepare_ladder_game(lad, "uci_carlsen_mind v0.9", 1)
            self.assertEqual(e["depth"], 1)
            e, promoted = runner.record_ladder_game(lad, "uci_carlsen_mind v0.9", 1.0, 1, "t1", "r1b1")
            self.assertFalse(promoted)
            self.assertEqual((e["depth"], e["score"], e["games"], e["streak"]), (1, 1.0, 1, 1))

            e, promoted = runner.record_ladder_game(lad, "uci_carlsen_mind v0.9", 0.5, 1, "t1", "r2b1")
            self.assertFalse(promoted)
            self.assertEqual((e["depth"], e["score"], e["games"], e["streak"]), (1, 1.5, 2, 1))

            e, promoted = runner.record_ladder_game(lad, "uci_carlsen_mind v0.9", 1.0, 1, "t1", "r3b1")
            self.assertTrue(promoted)
            self.assertEqual((e["depth"], e["score"], e["games"], e["wins"], e["draws"], e["losses"], e["streak"]),
                             (2, 0.0, 0, 0, 0, 0, 0))
            self.assertEqual(len(e["steps"]), 1)
            self.assertEqual((e["steps"][0]["from"], e["steps"][0]["to"], e["steps"][0]["score"]), (1, 2, 2.5))

            runner.save_ladder(ladder_path, lad)
            reloaded = runner.load_ladder(ladder_path, start_depth=1)
            # Version bump to v0.10 preserves depth 2
            view = runner.build_ladder_view(
                reloaded,
                [{"name": "uci_carlsen_mind v0.10"}, {"name": "uci_natural_theory"}, {"name": "Stockfish 19"}],
                1,
            )
            self.assertEqual(view["players"]["uci_carlsen_mind v0.10"]["depth"], 2)
            self.assertEqual(view["players"]["uci_natural_theory"]["depth"], 1)
            self.assertNotIn("Stockfish 19", view["players"])

            # Challenger B loses -> SF beat it so count resets immediately to 0;
            # subsequent draw carries over to the next tournament.
            runner.record_ladder_game(reloaded, "uci_natural_theory", 1.0, 1, "t1", "r4b1")
            self.assertEqual(reloaded["players"]["uci_natural_theory"]["score"], 1.0)
            runner.record_ladder_game(reloaded, "uci_natural_theory", 0.0, 1, "t1", "r5b1")
            self.assertEqual(
                (
                    reloaded["players"]["uci_natural_theory"]["depth"],
                    reloaded["players"]["uci_natural_theory"]["score"],
                    reloaded["players"]["uci_natural_theory"]["games"],
                    reloaded["players"]["uci_natural_theory"]["losses"],
                ),
                (1, 0.0, 0, 0),
            )

            # 3 unbeaten draws (1.5/3) carry over across tournaments because SF never beat it
            runner.record_ladder_game(reloaded, "uci_natural_theory", 0.5, 1, "t2", "r1b1")
            runner.record_ladder_game(reloaded, "uci_natural_theory", 0.5, 1, "t2", "r2b1")
            runner.record_ladder_game(reloaded, "uci_natural_theory", 0.5, 1, "t2", "r3b1")
            kept_e = runner.prepare_ladder_game(reloaded, "uci_natural_theory", 1)
            self.assertEqual((kept_e["depth"], kept_e["score"], kept_e["games"]), (1, 1.5, 3))
            # Next draw or win promotes to depth 2
            prom_e, promoted = runner.record_ladder_game(reloaded, "uci_natural_theory", 0.5, 1, "t3", "r1b1")
            self.assertTrue(promoted)
            self.assertEqual((prom_e["depth"], prom_e["score"], prom_e["games"]), (2, 0.0, 0))

    def test_persisted_tournament_wins_aggregates_canonical_versions(self):
        history = [
            {
                "id": "t1",
                "number": 1,
                "finished": True,
                "champion": "uci_carlsen_mind v0.6",
                "runner_up": "Stockfish 19 (D1)",
                "players": ["uci_carlsen_mind v0.6", "uci_natural_theory", "Stockfish 19 (D1)"],
            },
            {
                "id": "t2",
                "number": 2,
                "finished": True,
                "champion": "uci_carlsen_mind v0.7",
                "runner_up": "uci_natural_theory",
                "players": ["uci_carlsen_mind v0.7", "uci_natural_theory", "Stockfish 19 (D2)"],
            },
        ]
        current = {
            "id": "t3",
            "number": 3,
            "finished": True,
            "champion": "Stockfish 19",
            "runner_up": "uci_carlsen_mind v0.9",
            "players": ["uci_carlsen_mind v0.9", "uci_natural_theory", "Stockfish 19"],
        }
        tw = runner.compute_tournament_wins(
            history,
            current,
            [{"name": "uci_carlsen_mind v0.9"}, {"name": "uci_natural_theory"}, {"name": "Stockfish 19"}],
        )
        self.assertEqual(tw["completed"], 3)
        by_name = {p["name"]: p for p in tw["players"]}
        self.assertEqual(by_name["uci_carlsen_mind"], {"name": "uci_carlsen_mind", "wins": 2, "runners_up": 1})
        self.assertEqual(by_name["Stockfish 19"], {"name": "Stockfish 19", "wins": 1, "runners_up": 1})
        self.assertEqual(by_name["uci_natural_theory"], {"name": "uci_natural_theory", "wins": 0, "runners_up": 1})
        self.assertEqual([p["name"] for p in tw["players"]], ["uci_carlsen_mind", "Stockfish 19", "uci_natural_theory"])

    def test_run_single_tournament_sets_sf_depth_and_persists_ladder_and_history(self):
        observed_sf_depths: list[tuple[str, int]] = []

        class FakeClient:
            def __init__(self, spec, thinking_file=None):
                self.spec = spec
                self.name = str(spec["name"])
                self.depth = spec.get("depth")
                self.thinking_file = thinking_file

            def new_game(self):
                pass

            def record_result(self, _tok):
                pass

            def go(self, board, _movetime_ms, wtime_ms=None, btime_ms=None):
                # Record Stockfish depth actually used on move 1; resign immediately for SF so challengers win fast
                if self.name == "Stockfish 19":
                    observed_sf_depths.append((self.name, int(self.depth or 0)))
                    return None, ["bestmove 0000"], 5
                mv = next(iter(board.legal_moves))
                return mv, [f"bestmove {mv.uci()}"], 5

            def close(self):
                pass

        class FakeTrainer:
            @staticmethod
            def train_weights(**_kw):
                return {"trained": False}

        class FakeBumper:
            @staticmethod
            def bump_version(**_kw):
                return None

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            runner.save_ladder(
                out_dir / "ladder.json",
                {
                    "player": "Stockfish 19",
                    "start_depth": 1,
                    "wins_to_step": 2,
                    "series_games": 3,
                    "players": {
                        "uci_carlsen_mind": {
                            "depth": 3,
                            "score": 1.0,
                            "games": 1,
                            "series_games": 3,
                            "wins": 1,
                            "draws": 0,
                            "losses": 0,
                            "streak": 1,
                            "steps": [],
                        },
                        "uci_natural_theory": {
                            "depth": 1,
                            "score": 0.0,
                            "games": 0,
                            "series_games": 3,
                            "wins": 0,
                            "draws": 0,
                            "losses": 0,
                            "streak": 0,
                            "steps": [],
                        },
                    },
                },
            )
            runner.save_tournaments_history(
                out_dir / "tournaments_history.json",
                [
                    {
                        "id": "prev-t1",
                        "number": 5,
                        "finished": True,
                        "champion": "uci_carlsen_mind v0.8",
                        "runner_up": "uci_natural_theory",
                        "players": ["uci_carlsen_mind v0.8", "uci_natural_theory", "Stockfish 19 (D1)"],
                        "updated_epoch_ms": 1000,
                    }
                ],
            )
            relay = runner.RelayStreamer(ingest_url="", token=None)
            with mock.patch.object(runner, "UciClient", FakeClient), mock.patch.object(
                runner, "read_carlsen_version", return_value="v0.9"
            ):
                summary = runner.run_single_tournament(
                    cycle_idx=1,
                    out_dir=out_dir,
                    games_per_pair=1,
                    movetime_ms=50,
                    max_plies=4,
                    sf_depth=1,
                    include_sf_d2=True,
                    relay=relay,
                    carlsen_trainer=FakeTrainer(),
                    theory_trainer=FakeTrainer(),
                    version_bumper=FakeBumper(),
                    auto_push_version=False,
                    eval_depth=0,
                    no_playbook=True,
                )

            state = json.loads((out_dir / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["number"], 6)
            self.assertEqual(summary["number"], 6)
            self.assertIsNotNone(state["runner_up"])
            self.assertEqual(summary["runner_up"], state["runner_up"])

            # Verify SF games recorded distinct per-challenger depths (3 vs carlsen, 1 vs theory)
            sf_games = [g for g in state["games"].values() if "Stockfish 19" in (g["white"], g["black"])]
            self.assertEqual(len(sf_games), 2)
            depth_by_opp = {}
            for g in sf_games:
                opp = g["black"] if g["white"] == "Stockfish 19" else g["white"]
                depth_by_opp[opp] = g["stockfish_depth"]
            self.assertEqual(depth_by_opp["uci_carlsen_mind v0.9"], 3)
            self.assertEqual(depth_by_opp["uci_natural_theory"], 1)
            self.assertEqual(sorted(d for _, d in observed_sf_depths), [1, 3])

            # Carlsen was at 1.0/3 depth 3 and won vs SF -> 2.0/3 > 1.5 -> promoted to depth 4 and reset
            self.assertEqual(state["ladder"]["players"]["uci_carlsen_mind v0.9"]["depth"], 4)
            self.assertEqual(state["ladder"]["players"]["uci_carlsen_mind v0.9"]["score"], 0.0)
            # Theory won 1 game -> 1.0/3 at depth 1
            self.assertEqual(state["ladder"]["players"]["uci_natural_theory"]["depth"], 1)
            self.assertEqual(state["ladder"]["players"]["uci_natural_theory"]["score"], 1.0)

            # History persisted with tournament #6 and canonical tournament_wins includes prev-t1 + new tournament
            hist = json.loads((out_dir / "tournaments_history.json").read_text(encoding="utf-8"))
            self.assertEqual(len(hist), 2)
            self.assertEqual(hist[-1]["number"], 6)
            self.assertEqual(state["tournament_wins"]["completed"], 2)


if __name__ == "__main__":
    unittest.main()
