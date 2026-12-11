"""Tests for the closed-loop replay of the LP-core event logic."""

from __future__ import annotations

import numpy as np
import pytest

from odorclf.closed_loop import event_metrics, simulate_session
from odorclf.lp_enose import parse_log_lines


def _line(seq: int, label: str, gas: int, valid: int = 1) -> str:
    return f"seq={seq} label={label} T=21.00C H=40.00% P=1000.00hPa " + " ".join(
        f"gas{i}={gas}ohm(target={t}C range=5 valid={valid} stab=1)" for i, t in enumerate((200, 300, 400))
    )


def _session(pattern: str) -> list[str]:
    """'.' clean air (1000 ohm), 'o' odor (500 ohm), 'x' invalid; labels follow the pattern."""
    lines = []
    for seq, c in enumerate(pattern):
        if c == "x":
            lines.append(_line(seq, "fresh", 0, valid=0))
        else:
            lines.append(_line(seq, "toilet" if c == "o" else "fresh", 1000 if c == "." else 500))
    return lines


def _threshold(feats: np.ndarray) -> int:
    return int(feats[0] < 80)  # odor lowers the resistance ratio


def test_single_wake_per_event_and_hysteresis() -> None:
    # odor, one clean scan inside the episode, odor again: with release=3 the
    # event stays active, so only one wake-up
    raw = parse_log_lines(_session("....ooooo.ooooo......"))
    sim = simulate_session(raw, _threshold, release=3)
    assert sim["wake"].sum() == 1
    assert sim.loc[sim["wake"], "seq"].tolist() == [6]  # third consecutive positive
    # release=1 re-arms after the single clean scan -> duplicate wake-up
    sim1 = simulate_session(raw, _threshold, release=1)
    assert sim1["wake"].sum() == 2


def test_invalid_cycles_are_skipped() -> None:
    raw = parse_log_lines(_session("x...ooxoo...."))
    sim = simulate_session(raw, _threshold)
    assert sim["pred"].tolist()[0] == -1 and sim["pred"].tolist()[6] == -1
    # the invalid scan neither counts as positive nor resets the activation counter
    assert sim.loc[sim["wake"], "seq"].tolist() == [7]


def test_baseline_not_learned_during_event() -> None:
    # a long odor episode: with prediction gating the baseline stays at 1000,
    # so the odor keeps being detected until it ends
    raw = parse_log_lines(_session("...." + "o" * 40 + "...."))
    sim = simulate_session(raw, _threshold)
    assert (sim["pred"].iloc[4:44] == 1).all()


def test_event_metrics_and_latency() -> None:
    raw = parse_log_lines(_session("......ooooo........ooooo......"))
    m = event_metrics([simulate_session(raw, _threshold)], period_s=5.75)
    assert (m.events, m.detected, m.false_alarms, m.duplicate_wakeups) == (2, 2, 0, 0)
    assert m.first_positive_to_wake_s_median == pytest.approx(11.5)
    assert m.sensitivity == 1.0 and m.precision == 1.0


def test_bad_gate_rejected() -> None:
    with pytest.raises(ValueError, match="baseline_gate"):
        simulate_session(parse_log_lines(_session("..")), _threshold, baseline_gate="sometimes")
