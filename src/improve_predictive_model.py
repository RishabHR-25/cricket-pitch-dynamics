"""A stronger out-of-sample model for the wear validation.

The published validation baseline is deliberately simple: six linear state
terms, a gender flag, and phase/venue main effects.  That specification is
easy to defend but it is not a strong predictive model, so the age-by-spin
term is being judged against a weak competitor.

This script keeps the expanding-window protocol and the match-clustered
bootstrap exactly as in ``validate_wear.py`` but replaces the baseline with a
flexible one:

* cubic splines in ball age and in the two match-state variables,
* phase-specific age slopes and phase-specific spin effects,
* venue-by-phase effects,
* a log transform of batter experience.

Crucially the baseline contains no age-by-spin interaction.  The wear term is
therefore still the single marginal term whose value is being tested, but it
is now tested against a model that already knows how the age slope differs by
phase.  If the term is a real signal it should survive; if it is a mixture
artefact the gain should fall towards zero.

Usage::

    python src\\improve_predictive_model.py
    python src\\improve_predictive_model.py --outcomes dot_share runs_per_ball
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from validate_wear import make_folds, weighted_mse


def _block(values: np.ndarray) -> sparse.csr_matrix:
    return sparse.csr_matrix(np.asarray(values, dtype=float))


class FlexibleDesign:
    """Sparse flexible design fitted on the training fold only."""

    def __init__(self, train: pd.DataFrame) -> None:
        from sklearn.preprocessing import OneHotEncoder, SplineTransformer

        self.age_spline = SplineTransformer(
            n_knots=5, degree=3, include_bias=False
        ).fit(train[["age"]])
        self.state_spline = SplineTransformer(
            n_knots=5, degree=3, include_bias=False
        ).fit(train[["run_rate_before"]])
        self.wicket_spline = SplineTransformer(
            n_knots=5, degree=3, include_bias=False
        ).fit(train[["wickets_before"]])

        phase = train["phase"].astype(str)
        self.phases = sorted(phase.unique())
        self.encoder = OneHotEncoder(
            handle_unknown="ignore", min_frequency=20, sparse_output=True
        )
        key = train["venue_id"].astype(str) + "|" + phase
        self.encoder.fit(key.to_frame("venue_phase"))
        self.phase_index = {name: index for index, name in enumerate(self.phases)}

    def _phase_matrix(self, frame: pd.DataFrame) -> np.ndarray:
        phase = frame["phase"].astype(str).to_numpy()
        matrix = np.zeros((len(frame), len(self.phases)))
        for index, name in enumerate(self.phases):
            matrix[:, index] = (phase == name).astype(float)
        return matrix

    def matrix(self, frame: pd.DataFrame, add_wear: bool) -> sparse.csr_matrix:
        age = frame["age"].to_numpy(dtype=float)
        spin = frame["spin"].to_numpy(dtype=float)
        phase = self._phase_matrix(frame)
        age_basis = self.age_spline.transform(frame[["age"]])
        state_basis = self.state_spline.transform(frame[["run_rate_before"]])
        wicket_basis = self.wicket_spline.transform(frame[["wickets_before"]])

        numeric = np.column_stack(
            [
                age,
                spin,
                frame["wickets_before"].to_numpy(dtype=float),
                frame["run_rate_before"].to_numpy(dtype=float),
                np.log1p(frame["batter_balls"].to_numpy(dtype=float)),
                frame["innings"].to_numpy(dtype=float),
                frame["match_overs"].to_numpy(dtype=float),
                frame["gender"].eq("male").to_numpy(dtype=float),
            ]
        )

        # Phase-specific age slopes and phase-specific spin effects.
        age_by_phase = age_basis[:, :, None] * phase[:, None, :]
        spin_by_phase = spin[:, None] * phase
        columns = [
            _block(numeric),
            _block(age_basis),
            _block(state_basis),
            _block(wicket_basis),
            _block(age_by_phase.reshape(len(frame), -1)),
            _block(spin_by_phase),
            self.encoder.transform(
                (frame["venue_id"].astype(str) + "|" + frame["phase"].astype(str))
                .to_frame("venue_phase")
            ),
        ]
        if add_wear:
            columns.append(_block((age * spin)[:, None]))
        return sparse.hstack(columns).tocsr()


def fit_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    outcome: str,
    add_wear: bool,
) -> np.ndarray:
    from sklearn.linear_model import Ridge

    design = FlexibleDesign(train)
    x_train = design.matrix(train, add_wear)
    x_test = design.matrix(test, add_wear)
    scale = np.sqrt(
        np.asarray(x_train.multiply(x_train).mean(axis=0)).ravel()
    )
    scale[scale == 0] = 1.0
    x_train = x_train.multiply(1.0 / scale).tocsr()
    x_test = x_test.multiply(1.0 / scale).tocsr()

    model = Ridge(alpha=1.0, solver="lsqr")
    model.fit(
        x_train,
        train[outcome].to_numpy(dtype=float),
        sample_weight=train["balls"].to_numpy(dtype=float),
    )
    return model.predict(x_test)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel",
        type=Path,
        default=root / "models/pitch_dynamics/over_panel.parquet",
    )
    parser.add_argument(
        "--linear-gain",
        type=Path,
        default=root / "models/pitch_dynamics/wear_predictive_gain.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "models/pitch_dynamics/wear_predictive_gain_flexible.csv",
    )
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--outcomes",
        nargs="+",
        default=["dot_share"],
        help="Outcomes to evaluate; the full grid is slow.",
    )
    args = parser.parse_args()

    panel = pd.read_parquet(args.panel)
    panel["date"] = pd.to_datetime(panel["date"])
    linear = pd.read_csv(args.linear_gain).set_index(["match_type", "outcome"])
    rng = np.random.default_rng(args.seed)
    rows = []

    for match_type, subset in panel.groupby("match_type", sort=False):
        edges = make_folds(
            pd.to_datetime(subset["date"]).to_numpy(), args.folds, 0.5
        )
        for outcome in args.outcomes:
            test_frames: list[pd.DataFrame] = []
            base_predictions: list[np.ndarray] = []
            wear_predictions: list[np.ndarray] = []
            for start, end in edges:
                start = pd.Timestamp(start)
                end = pd.Timestamp(end)
                train = subset[pd.to_datetime(subset["date"]) < start]
                test = subset[
                    (pd.to_datetime(subset["date"]) >= start)
                    & (pd.to_datetime(subset["date"]) <= end)
                ]
                if train.empty or test.empty:
                    continue
                test_frames.append(test)
                base_predictions.append(
                    fit_predict(train, test, outcome, add_wear=False)
                )
                wear_predictions.append(
                    fit_predict(train, test, outcome, add_wear=True)
                )

            frame = pd.concat(test_frames, ignore_index=True)
            frame["outcome"] = frame[outcome]
            base = np.concatenate(base_predictions)
            wear = np.concatenate(wear_predictions)
            base_mse, base_by_match = weighted_mse(frame, base)
            wear_mse, wear_by_match = weighted_mse(frame, wear)
            delta = base_by_match - wear_by_match
            boot = np.array(
                [
                    rng.choice(delta, size=len(delta), replace=True).mean()
                    for _ in range(1000)
                ]
            )
            try:
                linear_mse = float(linear.loc[(match_type, outcome), "baseline_weighted_mse"])
            except KeyError:
                linear_mse = float("nan")

            rows.append(
                {
                    "match_type": match_type,
                    "outcome": outcome,
                    "test_cells": int(len(frame)),
                    "linear_baseline_mse": round(linear_mse, 6),
                    "flexible_baseline_mse": round(base_mse, 6),
                    "flexible_wear_mse": round(wear_mse, 6),
                    "mse_reduction_vs_linear": round(
                        (linear_mse - base_mse) / linear_mse, 6
                    ),
                    "wear_improvement": round(base_mse - wear_mse, 6),
                    "wear_relative_improvement": round(
                        (base_mse - wear_mse) / base_mse, 6
                    ),
                    "ci_low": round(float(np.percentile(boot, 2.5)), 6),
                    "ci_high": round(float(np.percentile(boot, 97.5)), 6),
                    "p_wear_positive": round(float(np.mean(boot > 0)), 4),
                }
            )
            print(rows[-1], flush=True)

    result = pd.DataFrame(rows)
    result.to_csv(args.output, index=False)
    print(f"\nwrote {args.output}")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
