from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HDFS_ROOT = "/resume_matching"


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)


def mkdirs() -> None:
    for path in [f"{HDFS_ROOT}/raw_data", f"{HDFS_ROOT}/cleaned_data", f"{HDFS_ROOT}/results"]:
        run(["hdfs", "dfs", "-mkdir", "-p", path])


def upload_raw() -> None:
    mkdirs()
    run(["hdfs", "dfs", "-put", "-f", str(ROOT / "data" / "raw_resumes_dirty.csv"), f"{HDFS_ROOT}/raw_data/resumes.csv"])
    run(["hdfs", "dfs", "-put", "-f", str(ROOT / "data" / "raw_jobs_dirty.csv"), f"{HDFS_ROOT}/raw_data/jobs.csv"])
    run(["hdfs", "dfs", "-ls", f"{HDFS_ROOT}/raw_data"])


def upload_results() -> None:
    mkdirs()
    for file in (ROOT / "outputs").glob("*.csv"):
        run(["hdfs", "dfs", "-put", "-f", str(file), f"{HDFS_ROOT}/results/{file.name}"])
    run(["hdfs", "dfs", "-ls", f"{HDFS_ROOT}/results"])


if __name__ == "__main__":
    upload_raw()
    upload_results()

