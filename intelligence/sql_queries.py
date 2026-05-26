"""All DuckDB SQL queries as named constants, plus a query logger and run helper."""
from __future__ import annotations

import threading
from collections import deque

import duckdb
import pandas as pd

GET_ROUTES = """
SELECT DISTINCT route
FROM price_time_series
ORDER BY route
"""

GET_PRICE_SERIES = """
SELECT date, price, carrier, day_of_week, month
FROM price_time_series
WHERE route = ?
ORDER BY date
"""

GET_30D_STATS = """
SELECT
    route,
    AVG(price) AS mean_price,
    STDDEV_POP(price) AS std_price,
    MIN(price) AS min_price,
    MAX(price) AS max_price
FROM price_time_series
WHERE route = ?
  AND date >= (SELECT MAX(date) FROM price_time_series WHERE route = ?) - INTERVAL 30 DAY
GROUP BY route
"""

GET_7D_PRICES = """
SELECT date, price, carrier
FROM price_time_series
WHERE route = ?
  AND date >= (SELECT MAX(date) FROM price_time_series WHERE route = ?) - INTERVAL 7 DAY
ORDER BY date
"""

GET_CARRIER_PRICES = """
SELECT carrier, AVG(price) AS avg_price, COUNT(*) AS n
FROM price_time_series
WHERE route = ?
GROUP BY carrier
ORDER BY avg_price
"""


class QueryLogger:
    def __init__(self, maxlen: int = 50):
        self._log: deque[str] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def log(self, sql: str, params: list | None = None) -> None:
        entry = sql.strip()
        if params:
            entry += f"\n-- params: {params}"
        with self._lock:
            self._log.append(entry)

    def get_log(self) -> list[str]:
        with self._lock:
            return list(self._log)

    def clear(self) -> None:
        with self._lock:
            self._log.clear()


query_logger = QueryLogger()


def run_query(
    conn: duckdb.DuckDBPyConnection,
    sql: str,
    params: list | None = None,
) -> pd.DataFrame:
    query_logger.log(sql, params)
    if params:
        return conn.execute(sql, params).df()
    return conn.execute(sql).df()
