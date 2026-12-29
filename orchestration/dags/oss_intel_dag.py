"""Daily pipeline: GH Archive -> Bronze -> Silver -> dbt marts -> incremental pgvector sync.

    download_gh_archive ─► stream_to_bronze ─► spark_bronze_to_silver ─┐
    fetch_release_notes ───────────────────────────────────────────────┴─► dbt_build ─► sync_vectors

Every task runs one of the project's own commands from the repo root with the project's .venv,
so Airflow (installed in its own .venv-airflow) never shares packages with the pipeline.
Each task is idempotent for its day: re-running a day or backfilling a range is safe.

Run day: the day the run covers ({{ ds }}): the run for 2025-01-06 starts on 2025-01-07 at
03:00 UTC, after GH Archive has published the last hours. Trigger by hand with the `day` param.
Backfill a range in date order (one run at a time, see max_active_runs):
    airflow backfill create --dag-id oss_intel_daily --from-date 2025-01-06 --to-date 2025-01-19
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param
from airflow.timetables.interval import CronDataIntervalTimetable

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_DAY = "{{ params.day or ds }}"
DBT = ".venv/bin/dbt build --project-dir dbt_project --profiles-dir dbt_project"


def only_if(param: str, command: str) -> str:
    """Run command when a boolean DAG param is on, otherwise log that the step was skipped."""
    return (
        f'if [ "{{{{ params.{param} }}}}" = "True" ]; then {command}; '
        f'else echo "skipped: params.{param} is off"; fi'
    )


with DAG(
    dag_id="oss_intel_daily",
    description="GH Archive lakehouse + incremental vector sync",
    # Interval timetable: each run covers one whole day and {{ ds }} is that day.
    schedule=CronDataIntervalTimetable("0 3 * * *", timezone="UTC"),
    start_date=pendulum.datetime(2025, 1, 6, 3, tz="UTC"),
    catchup=False,  # backfill explicitly (see above) instead of on first start
    max_active_runs=1,  # Spark, DuckDB and the SCD2 snapshot need one day at a time, in order
    doc_md=__doc__,
    tags=["lakehouse", "rag"],
    params={
        "day": Param("", type="string", description="YYYY-MM-DD; empty = logical date"),
        "replay_stream": Param(
            False, type="boolean", description="Also replay the day through Redpanda (make up)"
        ),
        "refresh_releases": Param(
            True, type="boolean", description="Re-fetch release notes from the GitHub API"
        ),
    },
    default_args={
        "cwd": str(REPO_ROOT),
        "env": {"DAY": RUN_DAY},
        "append_env": True,  # keep PATH, DATA_DIR, JAVA_HOME, ...
        "retries": 0,
    },
) as dag:
    download = BashOperator(
        task_id="download_gh_archive",
        bash_command='make download START="$DAY" DAYS=1',
        retries=2,  # the archive is occasionally slow; finished hours are skipped on retry
        retry_delay=timedelta(minutes=5),
    )
    stream = BashOperator(
        task_id="stream_to_bronze",
        bash_command=only_if("replay_stream", 'make stream STREAM_DATE="$DAY"'),
    )
    releases = BashOperator(
        task_id="fetch_release_notes",
        bash_command=only_if("refresh_releases", "make releases"),
        retries=2,
        retry_delay=timedelta(minutes=5),
    )
    silver = BashOperator(
        task_id="spark_bronze_to_silver",
        bash_command='make silver START="$DAY" DAYS=1',
    )
    dbt_build = BashOperator(
        task_id="dbt_build",
        # as_of_date pins the SCD2 snapshot to this day, so a backfill records history in order.
        bash_command=f"{DBT} --vars \"{{as_of_date: '$DAY'}}\"",
        depends_on_past=True,  # never snapshot day N before day N-1 succeeded
    )
    vectors = BashOperator(
        task_id="sync_vectors",
        bash_command=".venv/bin/python -m rag.sync_vectors",
    )

    download >> stream >> silver
    [silver, releases] >> dbt_build >> vectors
