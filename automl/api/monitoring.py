"""Scrape-time database gauges; no run IDs, URLs, or error text in labels."""

from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.core import GaugeMetricFamily
from sqlalchemy import func
from sqlmodel import select

from automl.core.db import Dataset, DatasetStatus, Run, RunState, Study, StudyStatus, session


class SystemCollector:
    def __init__(self, scheduler):
        self.scheduler = scheduler

    def collect(self):
        with session() as db:
            for table, field, states, name in (
                (Run, Run.state, RunState, "automl_runs"),
                (Dataset, Dataset.status, DatasetStatus, "automl_datasets"),
                (Study, Study.status, StudyStatus, "automl_studies"),
            ):
                counts = dict(db.exec(select(field, func.count()).group_by(field)).all())
                metric = GaugeMetricFamily(
                    name, "Current database records by state", labels=["state"]
                )
                for state in states:
                    metric.add_metric([state.value], counts.get(state, 0))
                yield metric

        sched = self.scheduler
        for name, help_text, value in (
            ("automl_scheduler_available", "Scheduler has started", int(sched is not None)),
            (
                "automl_scheduler_error",
                "Last scheduler tick reported an error",
                int(sched is not None and sched.last_error is not None),
            ),
            (
                "automl_capacity_known",
                "Scheduler has observed backend capacity",
                int(sched is not None and sched.last_capacity is not None),
            ),
        ):
            yield GaugeMetricFamily(name, help_text, value=value)
        if sched is not None and sched.last_capacity is not None:
            cap = sched.last_capacity
            yield GaugeMetricFamily(
                "automl_slots_free", "Last observed free training slots", value=cap.free_slots
            )
            yield GaugeMetricFamily(
                "automl_slots_total", "Last observed total training slots", value=cap.total_slots
            )


def render_metrics(scheduler):
    registry = CollectorRegistry()
    registry.register(SystemCollector(scheduler))
    return generate_latest(registry)
