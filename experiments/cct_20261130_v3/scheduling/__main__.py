"""Run the official CCT CLI with a three-worker limit per physical GPU."""

from .. import cli, supervisor


def main(argv=None):
    admission = supervisor.admission

    def capped_admission(gpu, measurement, active, *, capacity=None, workload=None):
        action, tracked = admission(gpu, measurement, active, capacity=capacity, workload=workload)
        if sum(row["uuid"] == gpu["uuid"] for row in active) >= 3:
            return None, tracked
        return action, tracked

    supervisor.admission = capped_admission
    try:
        return cli.main(argv)
    finally:
        supervisor.admission = admission


if __name__ == "__main__":
    raise SystemExit(main())
