"""Postgres adapter for the existing account and health-record queries."""

from psycopg import connect
from psycopg.rows import dict_row


class PostgresConnection:
    def __init__(self, dsn: str):
        # Supabase transaction pooling requires unprepared queries and transaction-local search_path.
        self.connection = connect(dsn, connect_timeout=5, prepare_threshold=None, row_factory=dict_row)
        self.in_transaction = False

    def execute(self, query: str, params=()):
        if not self.in_transaction:
            self.connection.execute("SET LOCAL search_path = curanex_private, pg_catalog")
            self.in_transaction = True
        return self.connection.execute(query.replace("?", "%s"), params)

    def commit(self) -> None:
        self.connection.commit()
        self.in_transaction = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, _exc, _traceback):
        if exc_type is None:
            self.commit()
        else:
            self.connection.rollback()
            self.in_transaction = False

    def close(self) -> None:
        self.connection.close()
