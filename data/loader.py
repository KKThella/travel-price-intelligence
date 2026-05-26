from pathlib import Path

import duckdb

_conn: duckdb.DuckDBPyConnection | None = None


def init_db(db_path: str = "data/flights.db") -> duckdb.DuckDBPyConnection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(db_path)


def ingest_csv(conn: duckdb.DuckDBPyConnection, csv_path: str) -> None:
    conn.execute("DROP TABLE IF EXISTS raw_flights")
    conn.execute(f"""
        CREATE TABLE raw_flights AS
        SELECT
            origin::VARCHAR AS origin,
            destination::VARCHAR AS destination,
            date::DATE AS date,
            price::DOUBLE AS price,
            carrier::VARCHAR AS carrier
        FROM read_csv_auto('{csv_path}')
    """)


def build_views(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("DROP VIEW IF EXISTS price_time_series")
    conn.execute("""
        CREATE VIEW price_time_series AS
        SELECT
            origin,
            destination,
            date,
            price,
            carrier,
            EXTRACT(DOW FROM date) AS day_of_week,
            EXTRACT(MONTH FROM date) AS month,
            EXTRACT(YEAR FROM date) AS year,
            origin || '-' || destination AS route
        FROM raw_flights
        ORDER BY origin, destination, carrier, date
    """)


def get_connection(db_path: str = "data/flights.db") -> duckdb.DuckDBPyConnection:
    global _conn
    if _conn is None:
        _conn = init_db(db_path)
    return _conn


def setup_database(
    csv_path: str = "data/flight_prices.csv",
    db_path: str = "data/flights.db",
) -> duckdb.DuckDBPyConnection:
    conn = init_db(db_path)
    ingest_csv(conn, csv_path)
    build_views(conn)
    return conn
