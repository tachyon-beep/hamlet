"""Read a stopped run's episode accounting rows through the production reader."""

from pathlib import Path

from townlet.training.episode_accounting import EpisodeAccounting, read_run_accounting


def read_accounting_rows(run_dir: Path) -> list[EpisodeAccounting]:
    with read_run_accounting(run_dir) as (_, rows):
        return list(rows)
