"""Tests for `bores.simulation.ensemble.executors.base`."""

import pickle
from pathlib import Path

import bores
from bores.simulation.ensemble.executors.base import MemberJob
from bores.simulation.ensemble.members import Member
from bores.simulation.monitoring.metrics import Metric
from tests.simulation.factories import build_case, compute_step


class TestMemberJobPickles:
    """A job can be sent to a worker process."""

    def test_a_job_with_a_function_and_metrics_comes_back(self, tmp_path: Path) -> None:
        job = MemberJob(
            member_id="a",
            run_id="sweep/a",
            member=Member(id="a", case=build_case, parameters={"days": 3.0}),
            directory=tmp_path,
            metrics=(bores.process_rss, Metric(name="step", compute=compute_step)),
        )
        copy = pickle.loads(pickle.dumps(job))
        assert copy.metrics == job.metrics
        assert (copy.member.case, copy.member.parameters) == (build_case, {"days": 3.0})
        assert (copy.run_id, copy.directory) == (job.run_id, job.directory)
