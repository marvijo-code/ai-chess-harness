#!/usr/bin/env python3
"""Verify bit-for-bit Python <-> C++ integer forward-pass parity for .vnnue v1 networks.

Compiles a tiny standalone C++20 reference evaluator in /tmp (testing both exact int64
and AVX2-equivalent signed int16 v*w multiplication order) and compares its output
against format.eval_vnnue_int across positions from a vijo_datagen binary shard.
Asserts exact file size == 789,538 bytes and max_abs_diff_cp == 0.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import format as vfmt  # noqa: E402

CPP_REF_SOURCE = r"""
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

namespace {

constexpr uint32_t INPUT_SIZE = 768;
constexpr uint32_t HIDDEN_SIZE = 512;
constexpr int32_t QA = 255;
constexpr int32_t QB = 64;
constexpr int32_t EVAL_SCALE = 400;
constexpr size_t EXPECTED_FILE_SIZE = 789538;

#pragma pack(push, 1)
struct VnnueHeader {
    char magic[8];
    uint32_t version;
    uint32_t input_size;
    uint32_t hidden_size;
    uint32_t qa;
    uint32_t qb;
    uint32_t eval_scale;
};

struct VijoTrainSample {
    uint64_t occ;
    uint8_t pieces[16];
    int16_t score;
    uint8_t wdl;
    uint8_t stm;
    uint8_t ply;
    uint8_t flags;
    uint16_t extra;
};
#pragma pack(pop)

static_assert(sizeof(VnnueHeader) == 32, "VnnueHeader must be 32 bytes");
static_assert(sizeof(VijoTrainSample) == 32, "VijoTrainSample must be 32 bytes");

struct Net {
    std::vector<int16_t> ft_weights;   // [768 * 512]
    std::array<int16_t, HIDDEN_SIZE> ft_biases{};
    std::array<int16_t, 2 * HIDDEN_SIZE> out_weights{};
    int16_t out_bias = 0;
};

bool load_net(const char* path, Net& net) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        std::cerr << "Error: cannot open net: " << path << "\n";
        return false;
    }
    const auto fsize = static_cast<size_t>(in.tellg());
    if (fsize != EXPECTED_FILE_SIZE) {
        std::cerr << "Error: net size " << fsize << " != " << EXPECTED_FILE_SIZE << "\n";
        return false;
    }
    in.seekg(0, std::ios::beg);

    VnnueHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (std::memcmp(hdr.magic, "VNNUE01\0", 8) != 0 ||
        hdr.version != 1 ||
        hdr.input_size != INPUT_SIZE ||
        hdr.hidden_size != HIDDEN_SIZE ||
        hdr.qa != static_cast<uint32_t>(QA) ||
        hdr.qb != static_cast<uint32_t>(QB) ||
        hdr.eval_scale != static_cast<uint32_t>(EVAL_SCALE)) {
        std::cerr << "Error: invalid .vnnue v1 header\n";
        return false;
    }

    net.ft_weights.resize(static_cast<size_t>(INPUT_SIZE) * HIDDEN_SIZE);
    in.read(reinterpret_cast<char*>(net.ft_weights.data()),
            static_cast<std::streamsize>(net.ft_weights.size() * sizeof(int16_t)));
    in.read(reinterpret_cast<char*>(net.ft_biases.data()),
            static_cast<std::streamsize>(net.ft_biases.size() * sizeof(int16_t)));
    in.read(reinterpret_cast<char*>(net.out_weights.data()),
            static_cast<std::streamsize>(net.out_weights.size() * sizeof(int16_t)));
    in.read(reinterpret_cast<char*>(&net.out_bias), sizeof(int16_t));

    if (!in.good()) {
        std::cerr << "Error: short read on net file\n";
        return false;
    }

    for (size_t i = 0; i < net.out_weights.size(); ++i) {
        if (net.out_weights[i] < -127 || net.out_weights[i] > 127) {
            std::cerr << "Error: out_weights[" << i << "]=" << net.out_weights[i]
                      << " exceeds [-127, 127]\n";
            return false;
        }
    }
    return true;
}

inline int feature_index(int piece_color, int pt_idx, int sq, int persp) {
    int rel_color = (piece_color == persp) ? 0 : 1;
    int rel_sq = (persp == 0) ? sq : (sq ^ 56);
    return rel_color * 384 + pt_idx * 64 + rel_sq;
}

int eval_sample(const Net& net, const VijoTrainSample& s) {
    std::array<int16_t, HIDDEN_SIZE> acc_us = net.ft_biases;
    std::array<int16_t, HIDDEN_SIZE> acc_them = net.ft_biases;

    const int stm = static_cast<int>(s.stm);
    const int opp = stm ^ 1;

    uint64_t bb = s.occ;
    int idx = 0;
    while (bb && idx < 32) {
        int sq = std::countr_zero(bb);
        bb &= bb - 1;
        uint8_t byte_val = s.pieces[idx >> 1];
        int nib = ((idx & 1) == 0) ? (byte_val & 0x0F) : ((byte_val >> 4) & 0x0F);
        int piece_color = (nib < 6) ? 0 : 1;
        int pt_idx = nib % 6;

        int f_us = feature_index(piece_color, pt_idx, sq, stm);
        int f_them = feature_index(piece_color, pt_idx, sq, opp);

        const int16_t* row_us = &net.ft_weights[static_cast<size_t>(f_us) * HIDDEN_SIZE];
        const int16_t* row_them = &net.ft_weights[static_cast<size_t>(f_them) * HIDDEN_SIZE];
        for (uint32_t i = 0; i < HIDDEN_SIZE; ++i) {
            acc_us[i] = static_cast<int16_t>(acc_us[i] + row_us[i]);
            acc_them[i] = static_cast<int16_t>(acc_them[i] + row_them[i]);
        }
        ++idx;
    }

    int64_t sum_us = 0;
    int64_t sum_them = 0;
    int64_t sum_avx2_emu = 0;

    for (uint32_t i = 0; i < HIDDEN_SIZE; ++i) {
        int16_t vu = std::clamp<int16_t>(acc_us[i], 0, static_cast<int16_t>(QA));
        int16_t vt = std::clamp<int16_t>(acc_them[i], 0, static_cast<int16_t>(QA));
        int16_t wu = net.out_weights[i];
        int16_t wt = net.out_weights[HIDDEN_SIZE + i];

        sum_us += static_cast<int64_t>(vu) * static_cast<int64_t>(vu) * static_cast<int64_t>(wu);
        sum_them += static_cast<int64_t>(vt) * static_cast<int64_t>(vt) * static_cast<int64_t>(wt);

        // AVX2-equivalent signed int16 product (v * w) followed by int32 madd with v
        int16_t vu_wu = static_cast<int16_t>(vu * wu);
        int16_t vt_wt = static_cast<int16_t>(vt * wt);
        sum_avx2_emu += static_cast<int32_t>(vu) * static_cast<int32_t>(vu_wu);
        sum_avx2_emu += static_cast<int32_t>(vt) * static_cast<int32_t>(vt_wt);
    }

    if (sum_us + sum_them != sum_avx2_emu) {
        std::cerr << "Error: AVX2 int16 product mismatch (" << (sum_us + sum_them)
                  << " vs " << sum_avx2_emu << ")\n";
        std::exit(3);
    }

    int64_t total = sum_us + sum_them + static_cast<int64_t>(net.out_bias) * QA;
    int64_t denom = static_cast<int64_t>(QA) * QA * QB;
    return static_cast<int>((total * EVAL_SCALE) / denom);
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: vijo_ref_eval <net.vnnue> <data.bin> [limit]\n";
        return 2;
    }
    const char* net_path = argv[1];
    const char* data_path = argv[2];
    size_t limit = (argc >= 4) ? static_cast<size_t>(std::strtoull(argv[3], nullptr, 10)) : 1000;

    Net net;
    if (!load_net(net_path, net)) return 1;

    std::ifstream din(data_path, std::ios::binary);
    if (!din.is_open()) {
        std::cerr << "Error: cannot open data file: " << data_path << "\n";
        return 1;
    }

    VijoTrainSample s{};
    size_t count = 0;
    while (count < limit && din.read(reinterpret_cast<char*>(&s), sizeof(s))) {
        std::cout << eval_sample(net, s) << "\n";
        ++count;
    }
    return 0;
}
"""


def run_parity_check(
    net_path: Path | None,
    data_path: Path,
    limit: int = 1000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Run Python <-> C++ reference parity check and return structured metrics."""
    with tempfile.TemporaryDirectory(prefix="vijo_parity_") as tmp_raw:
        tmp_dir = Path(tmp_raw)
        if net_path is None:
            actual_net = tmp_dir / "random_parity.vnnue"
            weights = vfmt.make_random_weights(seed=seed)
            write_info = vfmt.write_vnnue_v1(actual_net, weights)
            file_size = write_info["file_size"]
            sha256 = write_info["sha256"]
        else:
            actual_net = Path(net_path)
            file_size = actual_net.stat().st_size
            if file_size != vfmt.EXPECTED_FILE_SIZE:
                raise ValueError(
                    f"Net {actual_net} size {file_size} != expected {vfmt.EXPECTED_FILE_SIZE}"
                )
            weights = vfmt.read_vnnue_v1(actual_net)
            sha256 = vfmt.sha256_file(actual_net)

        cpp_src = tmp_dir / "vijo_ref_eval.cpp"
        cpp_bin = tmp_dir / "vijo_ref_eval"
        cpp_src.write_text(CPP_REF_SOURCE, encoding="utf-8")

        compile_cmd = [
            "g++",
            "-O3",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(cpp_src),
            "-o",
            str(cpp_bin),
        ]
        cproc = subprocess.run(compile_cmd, capture_output=True, text=True)
        if cproc.returncode != 0:
            raise RuntimeError(
                f"Failed to compile C++ reference evaluator (rc={cproc.returncode}):\n"
                f"{cproc.stderr}"
            )

        records = vfmt.load_samples_raw([data_path], max_samples=limit)
        n_pos = len(records)
        if n_pos == 0:
            raise ValueError(f"No samples found in {data_path}")

        rproc = subprocess.run(
            [str(cpp_bin), str(actual_net), str(data_path), str(n_pos)],
            capture_output=True,
            text=True,
        )
        if rproc.returncode != 0:
            raise RuntimeError(
                f"C++ reference evaluator failed (rc={rproc.returncode}):\n{rproc.stderr}"
            )

        cpp_scores = [int(ln.strip()) for ln in rproc.stdout.splitlines() if ln.strip()]
        if len(cpp_scores) != n_pos:
            raise RuntimeError(
                f"C++ reference output count {len(cpp_scores)} != loaded samples {n_pos}"
            )

        py_scores: list[int] = []
        diffs: list[int] = []
        first_mismatch: dict[str, Any] | None = None

        for i in range(n_pos):
            rec = records[i]
            stm_feats, opp_feats = vfmt.decode_sample_features(
                int(rec["occ"]), rec["pieces"], int(rec["stm"])
            )
            py_cp = vfmt.eval_vnnue_int(weights, stm_feats, opp_feats)
            cpp_cp = cpp_scores[i]
            py_scores.append(py_cp)
            d = abs(py_cp - cpp_cp)
            diffs.append(d)
            if d > 0 and first_mismatch is None:
                first_mismatch = {
                    "index": i,
                    "py_cp": py_cp,
                    "cpp_cp": cpp_cp,
                    "diff_cp": d,
                }

        max_diff = max(diffs)
        mean_diff = float(np.mean(diffs))
        ok = (file_size == vfmt.EXPECTED_FILE_SIZE) and (max_diff == 0)

        return {
            "ok": ok,
            "net_path": str(actual_net) if net_path is not None else "<generated-random>",
            "data_path": str(data_path),
            "file_size": file_size,
            "expected_file_size": vfmt.EXPECTED_FILE_SIZE,
            "sha256": sha256,
            "positions_checked": n_pos,
            "max_abs_diff_cp": max_diff,
            "mean_abs_diff_cp": round(mean_diff, 6),
            "min_cp": min(py_scores),
            "max_cp": max(py_scores),
            "first_mismatch": first_mismatch,
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Verify exact Python <-> C++ integer forward-pass parity for .vnnue v1"
    )
    p.add_argument(
        "--net",
        type=Path,
        default=None,
        help="Path to .vnnue v1 network (if omitted, generates a random quantized .vnnue)",
    )
    p.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Path to 32-byte VijoTrainSample .bin file from vijo_datagen",
    )
    p.add_argument("--limit", type=int, default=1000, help="Positions to check (default: 1000)")
    p.add_argument("--seed", type=int, default=12345, help="Seed when generating a random net")
    p.add_argument("--json", action="store_true", help="Print JSON summary")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_parity_check(
        net_path=args.net,
        data_path=args.data,
        limit=args.limit,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"[verify_parity] ok={report['ok']} positions={report['positions_checked']} "
            f"file_size={report['file_size']} max_abs_diff_cp={report['max_abs_diff_cp']} "
            f"mean_abs_diff_cp={report['mean_abs_diff_cp']:.6f} "
            f"cp_range=[{report['min_cp']}, {report['max_cp']}] "
            f"sha256={report['sha256'][:16]}"
        )
    if not report["ok"]:
        print(f"PARITY FAILURE: {report['first_mismatch']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
