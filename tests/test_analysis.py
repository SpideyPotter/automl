"""Convergence heuristics, comparison, and report findings.

The report's value rests on it refusing to overclaim, so most of these assert
what it must NOT say as much as what it must.
"""

from __future__ import annotations

import json

import pytest
from sqlmodel import select

from automl.analysis import report as report_mod
from automl.analysis import tools
from automl.core.db import Dataset, Run, RunState, session
from tests.test_scheduler import db, seed  # noqa: F401


def _write_curve(run_id: int, values: list[float]) -> None:
    with session() as s:
        run = s.get(Run, run_id)
        run.dir().mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps({"kind": "epoch", "epoch": i + 1, "map50_95": v})
            for i, v in enumerate(values)
        ]
        run.events_path.write_text("\n".join(lines) + "\n")


def _finish(run_id: int, **fields) -> None:
    with session() as s:
        run = s.get(Run, run_id)
        run.state = RunState.succeeded
        for k, v in fields.items():
            setattr(run, k, v)
        s.add(run)
        s.commit()


class TestConvergence:
    def test_rising_to_the_last_epoch_is_still_improving(self, db):
        seed()
        _write_curve(1, [0.1, 0.2, 0.3, 0.4, 0.5, 0.62])
        c = tools.convergence(1)
        assert c.verdict == "still_improving"
        assert c.best_epoch == 6

    def test_a_flat_tail_is_plateaued(self, db):
        seed()
        _write_curve(1, [0.1, 0.3, 0.5, 0.60, 0.601, 0.602, 0.6015, 0.602])
        assert tools.convergence(1).verdict == "plateaued"

    def test_peak_then_decline_is_overfitting(self, db):
        seed()
        _write_curve(1, [0.2, 0.5, 0.70, 0.69, 0.66, 0.62, 0.58, 0.55, 0.52])
        c = tools.convergence(1)
        assert c.verdict == "overfitting"
        assert c.best_epoch == 3
        assert c.epochs_past_best == 6

    def test_a_two_epoch_curve_is_not_interpreted(self, db):
        """Refusing to read a curve this short matters more than guessing."""
        seed()
        _write_curve(1, [0.1, 0.2])
        c = tools.convergence(1)
        assert c.verdict == "too_short"

    def test_short_runs_are_flagged_as_noisy(self, db):
        seed()
        _write_curve(1, [0.1, 0.3, 0.5, 0.7])
        assert any("noisy" in n for n in tools.convergence(1).notes)

    def test_a_missing_event_log_does_not_raise(self, db):
        seed()
        assert tools.convergence(1).verdict == "too_short"


class TestCompare:
    def test_model_and_seed_appear_in_the_diff(self, db, tmp_path):
        """These were once filtered out as noise, which emptied the diff for
        the most common comparison there is: two architectures."""
        seed(models=("a.pt", "b.pt"))
        import yaml

        with session() as s:
            runs = s.exec(select(Run).order_by(Run.position)).all()
            for run, model, sd in ((runs[0], "yolo11n.pt", 0), (runs[1], "yolo11s.pt", 7)):
                d = run.dir() / "ultralytics" / run.name
                d.mkdir(parents=True, exist_ok=True)
                (d / "args.yaml").write_text(
                    yaml.safe_dump(
                        {"model": model, "seed": sd, "epochs": 10, "name": run.name,
                         "project": "/p", "lr0": 0.01}
                    )
                )
            ids = [r.id for r in runs]

        diff = tools.compare_runs(ids[0], ids[1])["args_diff"]
        assert "model" in diff and "seed" in diff
        assert "name" not in diff and "project" not in diff, "path noise must stay out"
        assert "epochs" not in diff and "lr0" not in diff, "identical args must stay out"

    def test_comparing_a_missing_run_raises(self, db):
        seed()
        with pytest.raises(ValueError):
            tools.compare_runs(1, 999)


class TestReport:
    def test_an_empty_study_says_so_without_inventing_findings(self, db):
        study_id = seed()
        rep = report_mod.build(study_id)
        assert rep.of("headline")
        assert not rep.of("finding")

    def test_a_single_run_refuses_to_draw_a_comparison(self, db):
        study_id = seed()
        _finish(1, map50_95=0.5, gflops=6.5, params=2_600_000, epochs_done=50)
        _write_curve(1, [0.1 + 0.008 * i for i in range(50)])
        rep = report_mod.build(study_id)
        headline = rep.of("headline")[0]
        assert "no comparison" in headline.detail.lower()

    def test_a_small_gap_between_short_runs_is_called_noise(self, db):
        study_id = seed(models=("a.pt", "b.pt"))
        _finish(1, map50_95=0.760, gflops=6.5, epochs_done=12)
        _finish(2, map50_95=0.757, gflops=8.2, epochs_done=12)
        _write_curve(1, [0.7, 0.73, 0.75, 0.760])
        _write_curve(2, [0.7, 0.72, 0.74, 0.757])
        rep = report_mod.build(study_id)
        assert any("noise" in f.title.lower() for f in rep.of("caution"))

    def test_under_trained_runs_make_the_ranking_provisional(self, db):
        """If nothing converged, the order shows learning speed, not quality -
        and a steeper laggard may overtake the leader."""
        study_id = seed(models=("a.pt", "b.pt"))
        _finish(1, map50_95=0.76, gflops=6.5, epochs_done=12)
        _finish(2, map50_95=0.74, gflops=21.3, epochs_done=12)
        _write_curve(1, [0.60, 0.68, 0.72, 0.76])   # +0.04 tail
        _write_curve(2, [0.40, 0.55, 0.66, 0.74])   # +0.08 tail, steeper
        rep = report_mod.build(study_id)
        provisional = [f for f in rep.of("caution") if "provisional" in f.title]
        assert provisional, "must warn that nothing converged"
        assert "may overtake" in provisional[0].detail

    def test_converged_runs_are_not_called_provisional(self, db):
        study_id = seed(models=("a.pt", "b.pt"))
        _finish(1, map50_95=0.76, gflops=6.5, epochs_done=40)
        _finish(2, map50_95=0.70, gflops=8.2, epochs_done=40)
        flat = [0.70, 0.74, 0.755, 0.758, 0.7595, 0.76, 0.7598, 0.76]
        _write_curve(1, flat)
        _write_curve(2, [v - 0.06 for v in flat])
        rep = report_mod.build(study_id)
        assert not [f for f in rep.of("caution") if "provisional" in f.title]

    def test_a_weak_class_with_few_examples_is_called_a_data_problem(self, db):
        study_id = seed()
        _finish(1, map50_95=0.6, gflops=6.5, epochs_done=50)
        _write_curve(1, [0.1 + 0.01 * i for i in range(50)])
        with session() as s:
            run = s.get(Run, 1)
            run.summary_path.write_text(
                json.dumps(
                    {
                        "per_class": [
                            {"class": "rare", "map50_95": 0.30, "instances": 20},
                            {"class": "common", "map50_95": 0.80, "instances": 400},
                        ]
                    }
                )
            )
        rep = report_mod.build(study_id)
        weak = [f for f in rep.of("finding") if "rare" in f.title]
        assert weak and "data problem" in weak[0].detail

    def test_a_weak_class_with_equal_examples_is_called_a_hard_class(self, db):
        study_id = seed()
        _finish(1, map50_95=0.6, gflops=6.5, epochs_done=50)
        _write_curve(1, [0.1 + 0.01 * i for i in range(50)])
        with session() as s:
            run = s.get(Run, 1)
            run.summary_path.write_text(
                json.dumps(
                    {
                        "per_class": [
                            {"class": "hard", "map50_95": 0.60, "instances": 95},
                            {"class": "easy", "map50_95": 0.85, "instances": 90},
                        ]
                    }
                )
            )
        rep = report_mod.build(study_id)
        weak = [f for f in rep.of("finding") if "hard" in f.title]
        assert weak and "harder class" in weak[0].detail

    def test_placeholder_class_names_are_flagged(self, db):
        study_id = seed()
        with session() as s:
            ds = s.exec(select(Dataset)).first()
            ds.class_names_json = Dataset.dumps(["class_0", "class_1"])
            ds.n_classes = 2
            s.add(ds)
            s.commit()
        rep = report_mod.build(study_id)
        assert any("placeholder" in f.title.lower() for f in rep.of("caution"))

    def test_imbalance_is_flagged_with_the_ratio(self, db):
        study_id = seed()
        with session() as s:
            ds = s.exec(select(Dataset)).first()
            ds.stats_json = Dataset.dumps({"imbalance_ratio": 7.4, "splits": {}})
            s.add(ds)
            s.commit()
        rep = report_mod.build(study_id)
        assert any("7.4" in f.title for f in rep.of("caution"))

    def test_next_steps_are_concrete(self, db):
        study_id = seed(models=("a.pt", "b.pt"))
        _finish(1, map50_95=0.76, gflops=6.5, epochs_done=12)
        _finish(2, map50_95=0.74, gflops=8.2, epochs_done=12)
        _write_curve(1, [0.60, 0.68, 0.72, 0.76])
        _write_curve(2, [0.55, 0.64, 0.70, 0.74])
        steps = report_mod.build(study_id).of("next")
        assert steps
        assert any("epochs=" in s.title for s in steps), "a next step must name a parameter"
