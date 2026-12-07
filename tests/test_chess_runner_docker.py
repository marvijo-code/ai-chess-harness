"""Unit tests for the pre-built GHCR chess runner Dockerfile and workflow."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "docker" / "chess-runner" / "Dockerfile"
WORKFLOW = ROOT / ".github" / "workflows" / "chess-runner-image.yml"


def test_dockerfile_is_multistage_with_pinned_engines_and_weights():
    text = DOCKERFILE.read_text(encoding="utf-8")

    # Multi-stage ubuntu:24.04 build
    from_lines = [line.strip() for line in text.splitlines() if line.strip().startswith("FROM ")]
    assert len(from_lines) == 2
    assert from_lines[0] == "FROM ubuntu:24.04 AS lc0-builder"
    assert from_lines[1] == "FROM ubuntu:24.04"

    # Leela v0.32.1 OpenBLAS portable x86-64-v3 meson/ninja build (no -march=native / AVX-512)
    assert "LeelaChessZero/lc0" in text
    assert "v0.32.1" in text
    assert "-Dblas=true" in text
    assert "-Dopenblas=true" in text
    assert "-Dgtest=false" in text
    assert "-Dnative_arch=false" in text
    assert '-Dc_args="-march=x86-64-v3"' in text
    assert '-Dcpp_args="-march=x86-64-v3"' in text
    assert "-march=native" not in text
    assert "meson" in text and "ninja" in text

    # Stockfish 19 release binary
    assert "sf_19" in text
    assert "/usr/local/bin/stockfish19" in text

    # Leela LD2 weights verified with gzip -t
    assert "https://storage.lczero.org/files/networks-contrib/LD2.pb.gz" in text
    assert "/opt/chess/weights/LD2.pb.gz" in text
    assert "gzip -t /opt/chess/weights/LD2.pb.gz" in text

    # Venv with python-chess, requests, CPU torch, maia2 + rapid & blitz pre-cache
    assert "/opt/chess/venv" in text
    assert "https://download.pytorch.org/whl/cpu" in text
    assert "python-chess" in text
    assert "requests" in text
    assert "maia2" in text
    assert 'save_root="/opt/chess/maia2_models"' in text
    assert 'type="rapid"' in text
    assert 'type="blitz"' in text

    # Required environment variables
    for env_var in ("PATH=", "LC0_BIN=", "SF19_BIN=", "LC0_LD2_WEIGHTS=", "MAIA2_SAVE_ROOT="):
        assert env_var in text


def test_workflow_targets_ghcr_with_smoke_test_and_no_secrets():
    text = WORKFLOW.read_text(encoding="utf-8")

    # Triggers & permissions
    assert "workflow_dispatch:" in text
    assert "docker/chess-runner/**" in text
    assert ".github/workflows/chess-runner-image.yml" in text
    assert "contents: read" in text
    assert "packages: write" in text

    # GHCR target and auth
    assert "ghcr.io/marvijo-code/ai-chess-runner:latest" in text
    assert "ghcr.io/marvijo-code/ai-chess-runner:${{ steps.meta.outputs.short_sha }}" in text
    assert "${{ github.actor }}" in text
    assert "${{ secrets.GITHUB_TOKEN }}" in text
    assert "type=gha" in text

    # In-container offline smoke test + AVX-512 zmm instruction guard
    assert "--network none" in text
    assert "objdump -d" in text
    assert "zmm" in text
    assert "lc0 --version" in text
    assert "stockfish19" in text
    assert "gzip -t /opt/chess/weights/LD2.pb.gz" in text
    assert "maia2" in text
    assert "/opt/chess/maia2_models" in text

    # No hardcoded tokens or secrets
    assert not re.search(r"(ghp_|github_pat_|sk-[A-Za-z0-9]{16,})", text)
