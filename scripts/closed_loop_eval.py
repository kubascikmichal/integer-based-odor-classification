#!/usr/bin/env python3
"""Closed-loop evaluation of the three LP-enose firmware classifiers.

  python scripts/closed_loop_eval.py [--logs DIR] [--out reports/closed_loop]

Without ``--logs`` it runs on SYNTHETIC sessions from :mod:`odorclf.synthetic`
(with confounder events), so the numbers characterise the pipeline, not the
sensor. With ``--logs`` it uses real LOGGING-mode captures (one file per
session).

Sessions are split by session (never by scan) into training and test sets.
Each model is trained on label-gated features (as ``odorclf parse-logs`` does)
and evaluated on the held-out sessions twice:

* open loop: baseline gated by the recorded label (what training assumes),
* closed loop: baseline gated by the model's own prediction plus activation /
  release hysteresis, exactly as ``lp_cycle()`` runs on the LP core.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from odorclf.closed_loop import event_metrics, simulate_session
from odorclf.firmware_models import IntegerCentroidClassifier, IntegerKNNClassifier, TinyRandomForestClassifier
from odorclf.lp_enose import FEATURE_NAMES, compute_firmware_features, parse_log_file
from odorclf.synthetic import simulate_session as synth_session


def synthetic_logs(out: Path, n: int, cycles: int, seed: int) -> list[Path]:
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for s in range(n):
        p = out / f"synthetic_{s:02d}.log"
        p.write_text("\n".join(synth_session(rng, cycles, event_rate=0.004, confounder_rate=0.003)) + "\n")
        paths.append(p)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=Path, help="directory with real *.log captures (default: synthetic)")
    ap.add_argument("--out", type=Path, default=Path("reports/closed_loop"))
    ap.add_argument("--sessions", type=int, default=16)
    ap.add_argument("--cycles", type=int, default=1500)
    ap.add_argument("--test-fraction", type=float, default=0.375)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--repeats", type=int, default=1, help="synthetic only: repeat with seed, seed+1, ...")
    ap.add_argument("--release-sweep", default="1,3,5", help="release thresholds evaluated in closed loop")
    a = ap.parse_args()
    if a.repeats > 1 and not a.logs:
        all_runs = []
        for r in range(a.repeats):
            all_runs.append(run_once(a, a.seed + r, a.out / f"seed_{a.seed + r}"))
        summarise(all_runs, a.out)
        return
    res = run_once(a, a.seed, a.out)
    summarise([res], a.out)


def run_once(a: argparse.Namespace, seed: int, out: Path) -> dict:

    if a.logs:
        paths = sorted(a.logs.glob("*.log"))
        source = f"real captures in {a.logs}"
    else:
        paths = synthetic_logs(out / "synthetic_logs", a.sessions, a.cycles, seed)
        source = "synthetic sessions with confounders"
    raws = [parse_log_file(p) for p in paths]
    raws = [r for r in raws if not r.empty]
    n_test = max(1, int(round(len(raws) * a.test_fraction)))
    order = np.random.default_rng(seed).permutation(len(raws))
    test_idx, train_idx = set(order[:n_test].tolist()), order[n_test:].tolist()
    train = pd.concat([raws[i] for i in train_idx], ignore_index=True)
    feats = compute_firmware_features(train, baseline_update="label")
    x = feats[list(FEATURE_NAMES)].to_numpy(dtype=np.int64)
    y = (feats["label"] == "toilet").astype(int).to_numpy()

    models = {
        "centroid": IntegerCentroidClassifier().fit(x, y),
        "knn": IntegerKNNClassifier(random_state=seed).fit(x, y),
        "rf": TinyRandomForestClassifier(random_state=seed).fit(x, y),
    }
    results: dict[str, dict] = {"source": source, "sessions_train": len(train_idx), "sessions_test": n_test,
                                "cycles_train": int(len(train)),
                                "cycles_test": int(sum(len(raws[i]) for i in test_idx))}  # fmt: skip
    for name, model in models.items():
        predict = (lambda f, m=model: int(m._decide(f.reshape(1, -1))[0][0]))  # firmware-exact decision
        for gate in ("label", "prediction"):
            sims = [simulate_session(raws[i], predict, baseline_gate=gate) for i in sorted(test_idx)]
            results[f"{name}/{'open' if gate == 'label' else 'closed'}"] = event_metrics(sims).to_dict()
        if name == "rf":
            for rel in [int(v) for v in a.release_sweep.split(",") if v]:
                sims = [simulate_session(raws[i], predict, release=rel) for i in sorted(test_idx)]
                results[f"rf/closed/release={rel}"] = event_metrics(sims).to_dict()
    out.mkdir(parents=True, exist_ok=True)
    (out / "closed_loop_metrics.json").write_text(json.dumps(results, indent=2))
    return results


COLS = ["events", "detected", "missed", "wakeups", "false_alarms", "duplicate_wakeups", "sensitivity",
        "precision", "false_alarms_per_hour", "onset_to_first_positive_s_median",
        "first_positive_to_wake_s_median", "onset_to_wake_s_median", "scan_sensitivity", "scan_specificity",
        "clean_air_hours"]  # fmt: skip


def summarise(runs: list[dict], out: Path) -> None:
    keys = [k for k, v in runs[0].items() if isinstance(v, dict)]
    mean = {k: {c: float(np.nanmean([r[k][c] for r in runs])) for c in COLS} for k in keys}
    std = {k: {c: float(np.nanstd([r[k][c] for r in runs])) for c in COLS} for k in keys}
    totals = {k: {c: float(np.nansum([r[k][c] for r in runs])) for c in
                  ("events", "detected", "missed", "wakeups", "false_alarms", "duplicate_wakeups", "clean_air_hours")}
              for k in keys}  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"runs": len(runs), "source": runs[0]["source"],
                                                  "mean": mean, "std": std, "totals": totals}, indent=2))  # fmt: skip
    print(f"source: {runs[0]['source']}; {len(runs)} run(s); "
          f"per run train {runs[0]['sessions_train']} / test {runs[0]['sessions_test']} sessions")
    print(pd.DataFrame(mean).T.round(3).to_string())
    if len(runs) > 1:
        print("std:")
        print(pd.DataFrame(std).T[["sensitivity", "precision", "false_alarms_per_hour"]].round(3).to_string())
        print("totals:")
        print(pd.DataFrame(totals).T.to_string())


if __name__ == "__main__":
    main()
