"""score_agreement.py's log check reads draw-time and current-state exclusions together.

Docket item 46 in the vault: the phase-2 log check failed on four pairs logged after
the draw (q042's three and q032 / 2023-28384) because it read EXCLUDED alone. These tests
run the real check against the real log and sheet, which only reads files; `join`, which
writes, is never called.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import score_agreement as sa  # noqa: E402

LOGGED_AFTER_DRAW = {("q032", "2023-28384"), ("q042", "2024-00763"),
                     ("q042", "2024-00872"), ("q042", "2024-05400")}


def test_phase2_state_is_seven_at_draw_and_four_since():
    assert sa.PHASE == "phase2"
    assert len(sa.EXCLUDED) == 7
    assert set(sa.EXCLUDED_AS_OF) == LOGGED_AFTER_DRAW


def test_the_log_check_passes_on_the_real_log():
    sa.assert_excluded_matches_log()


def test_without_the_split_the_check_fails_on_exactly_the_four_rows(monkeypatch):
    monkeypatch.setattr(sa, "EXCLUDED_AS_OF", frozenset())
    with pytest.raises(SystemExit) as exc:
        sa.assert_excluded_matches_log()
    msg = str(exc.value)
    assert all(f"{q}/{d}" in msg for q, d in LOGGED_AFTER_DRAW)


def test_a_pair_in_both_constants_is_refused(monkeypatch):
    monkeypatch.setattr(sa, "EXCLUDED_AS_OF", sa.EXCLUDED_AS_OF | {next(iter(sa.EXCLUDED))})
    with pytest.raises(SystemExit, match="in both EXCLUDED and EXCLUDED_AS_OF"):
        sa.assert_excluded_matches_log()


def test_a_pair_the_log_does_not_carry_is_refused(monkeypatch):
    monkeypatch.setattr(sa, "EXCLUDED_AS_OF", sa.EXCLUDED_AS_OF | {("q999", "2099-00000")})
    with pytest.raises(SystemExit, match="with no entry"):
        sa.assert_excluded_matches_log()
