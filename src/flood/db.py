"""DuckDB connection helpers and batched reads."""
from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import duckdb
import pandas as pd


def connect(db_path: Path, read_only: bool = False, memory_limit: str | None = None,
            threads: int | None = None) -> duckdb.DuckDBPyConnection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path), read_only=read_only)
    # Spill to disk instead of failing when an aggregation outgrows RAM.
    if not read_only:
        tmp = db_path.parent / "duckdb_tmp"
        tmp.mkdir(exist_ok=True)
        con.execute(f"SET temp_directory = '{tmp.as_posix()}'")
    con.execute("SET preserve_insertion_order = false")
    if memory_limit:
        con.execute(f"SET memory_limit = '{memory_limit}'")
    if threads:
        con.execute(f"SET threads = {int(threads)}")
    return con


def n_batches_for(con, table: str, where: str, batch_rows: int) -> int:
    n = con.execute(f"SELECT count(*) FROM {table} WHERE {where}").fetchone()[0]
    return max(1, math.ceil(n / batch_rows))


def iter_batches(con, table: str, columns: list[str], where: str, key: str,
                 batch_rows: int, seed: int = 0) -> Iterator[tuple[int, int, pd.DataFrame]]:
    """
    Yield (batch_index, n_batches, frame) covering every row matching `where`
    exactly once. Rows go to batches by hash(key, seed), so each batch is a
    random cross-section of the data rather than one state or one year.
    """
    nb = n_batches_for(con, table, where, batch_rows)
    cols = ", ".join(dict.fromkeys(columns))
    for b in range(nb):
        q = (f"SELECT {cols} FROM {table} WHERE ({where}) "
             f"AND hash(CAST({key} AS VARCHAR) || '{seed}') % {nb} = {b}")
        yield b, nb, con.execute(q).df()


def sample(con, table: str, columns: list[str], where: str, n: int, seed: int) -> pd.DataFrame:
    cols = ", ".join(dict.fromkeys(columns))
    return con.execute(
        f"SELECT {cols} FROM {table} WHERE {where} USING SAMPLE reservoir({int(n)} ROWS) "
        f"REPEATABLE ({int(seed)})").df()
