"""
DuckDB storage backend for Portfolio Predict.

Manages schema creation, upserts, and queries for all data types:
prices, polymarket data, features, forecasts, and weights.
"""

from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

import duckdb
import numpy as np
import pandas as pd


class DuckDBStore:
    """DuckDB-based storage for portfolio data."""

    SCHEMA_VERSION = 1

    # Table schemas
    TABLES = {
        "prices": """
            CREATE TABLE IF NOT EXISTS prices (
                ticker VARCHAR NOT NULL,
                date DATE NOT NULL,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                adj_close DOUBLE,
                volume BIGINT,
                source VARCHAR DEFAULT 'yfinance',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (ticker, date)
            )
        """,
        "polymarket_prices": """
            CREATE TABLE IF NOT EXISTS polymarket_prices (
                market_id VARCHAR NOT NULL,
                timestamp TIMESTAMP NOT NULL,
                outcome VARCHAR NOT NULL,
                price DOUBLE,
                volume DOUBLE,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (market_id, timestamp, outcome)
            )
        """,
        "polymarket_markets": """
            CREATE TABLE IF NOT EXISTS polymarket_markets (
                market_id VARCHAR PRIMARY KEY,
                title VARCHAR,
                description TEXT,
                category VARCHAR,
                resolution_date DATE,
                total_volume DOUBLE,
                is_active BOOLEAN DEFAULT TRUE,
                mapped_sector VARCHAR,
                mapping_confidence DOUBLE,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """,
        "features": """
            CREATE TABLE IF NOT EXISTS features (
                date DATE NOT NULL,
                ticker VARCHAR NOT NULL,
                feature_name VARCHAR NOT NULL,
                value DOUBLE,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (date, ticker, feature_name)
            )
        """,
        "forecasts": """
            CREATE TABLE IF NOT EXISTS forecasts (
                run_id VARCHAR NOT NULL,
                date DATE NOT NULL,
                ticker VARCHAR NOT NULL,
                expected_return DOUBLE,
                uncertainty DOUBLE,
                confidence_lower DOUBLE,
                confidence_upper DOUBLE,
                model_name VARCHAR,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (run_id, date, ticker)
            )
        """,
        "covariance": """
            CREATE TABLE IF NOT EXISTS covariance (
                run_id VARCHAR NOT NULL,
                date DATE NOT NULL,
                ticker_i VARCHAR NOT NULL,
                ticker_j VARCHAR NOT NULL,
                value DOUBLE,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (run_id, date, ticker_i, ticker_j)
            )
        """,
        "weights": """
            CREATE TABLE IF NOT EXISTS weights (
                run_id VARCHAR NOT NULL,
                date DATE NOT NULL,
                ticker VARCHAR NOT NULL,
                weight DOUBLE,
                prev_weight DOUBLE,
                turnover DOUBLE,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (run_id, date, ticker)
            )
        """,
        "metadata": """
            CREATE TABLE IF NOT EXISTS metadata (
                key VARCHAR PRIMARY KEY,
                value VARCHAR,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """,
    }

    def __init__(self, db_path: Union[str, Path]):
        """Initialize DuckDB store.

        Args:
            db_path: Path to DuckDB database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection: Optional[duckdb.DuckDBPyConnection] = None

    @contextmanager
    def connection(self) -> Generator[duckdb.DuckDBPyConnection, None, None]:
        """Context manager for database connections.

        Yields:
            DuckDB connection
        """
        conn = duckdb.connect(str(self.db_path))
        try:
            yield conn
        finally:
            conn.close()

    def initialize(self) -> None:
        """Initialize database schema."""
        with self.connection() as conn:
            for table_name, schema in self.TABLES.items():
                conn.execute(schema)

            # Store schema version
            conn.execute(
                """
                INSERT OR REPLACE INTO metadata (key, value, updated_at)
                VALUES ('schema_version', ?, CURRENT_TIMESTAMP)
                """,
                [str(self.SCHEMA_VERSION)],
            )

            # Create indexes for common queries
            self._create_indexes(conn)

    def _create_indexes(self, conn: duckdb.DuckDBPyConnection) -> None:
        """Create indexes for performance."""
        indexes = [
            "CREATE INDEX IF NOT EXISTS idx_prices_date ON prices(date)",
            "CREATE INDEX IF NOT EXISTS idx_prices_ticker ON prices(ticker)",
            "CREATE INDEX IF NOT EXISTS idx_features_date ON features(date)",
            "CREATE INDEX IF NOT EXISTS idx_features_ticker ON features(ticker)",
            "CREATE INDEX IF NOT EXISTS idx_forecasts_run ON forecasts(run_id)",
            "CREATE INDEX IF NOT EXISTS idx_weights_run ON weights(run_id)",
            "CREATE INDEX IF NOT EXISTS idx_polymarket_market ON polymarket_prices(market_id)",
        ]
        for idx in indexes:
            conn.execute(idx)

    # Price operations
    def upsert_prices(self, df: pd.DataFrame, source: str = "yfinance") -> int:
        """Upsert price data.

        Args:
            df: DataFrame with columns: ticker, date, open, high, low, close, adj_close, volume
            source: Data source identifier

        Returns:
            Number of rows upserted
        """
        if df.empty:
            return 0

        df = df.copy()
        df["source"] = source
        df["updated_at"] = datetime.now()

        with self.connection() as conn:
            # Use INSERT OR REPLACE for upsert
            conn.execute(
                """
                INSERT OR REPLACE INTO prices
                (ticker, date, open, high, low, close, adj_close, volume, source, updated_at)
                SELECT * FROM df
                """
            )
            return len(df)

    def get_prices(
        self,
        tickers: Optional[List[str]] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
    ) -> pd.DataFrame:
        """Query price data.

        Args:
            tickers: Filter by tickers (None for all)
            start_date: Start date filter
            end_date: End date filter

        Returns:
            DataFrame with price data
        """
        conditions = []
        params: List[Any] = []

        if tickers:
            placeholders = ", ".join(["?" for _ in tickers])
            conditions.append(f"ticker IN ({placeholders})")
            params.extend(tickers)

        if start_date:
            conditions.append("date >= ?")
            params.append(start_date)

        if end_date:
            conditions.append("date <= ?")
            params.append(end_date)

        where_clause = " AND ".join(conditions) if conditions else "1=1"

        query = f"""
            SELECT ticker, date, open, high, low, close, adj_close, volume
            FROM prices
            WHERE {where_clause}
            ORDER BY ticker, date
        """

        with self.connection() as conn:
            return conn.execute(query, params).fetchdf()

    def get_last_price_date(self, ticker: str) -> Optional[date]:
        """Get the last date with price data for a ticker.

        Args:
            ticker: Ticker symbol

        Returns:
            Last date or None if no data
        """
        with self.connection() as conn:
            result = conn.execute(
                "SELECT MAX(date) FROM prices WHERE ticker = ?", [ticker]
            ).fetchone()
            return result[0] if result and result[0] else None

    # Polymarket operations
    def upsert_polymarket_prices(self, df: pd.DataFrame) -> int:
        """Upsert Polymarket price data.

        Args:
            df: DataFrame with columns: market_id, timestamp, outcome, price, volume

        Returns:
            Number of rows upserted
        """
        if df.empty:
            return 0

        df = df.copy()
        df["updated_at"] = datetime.now()

        with self.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO polymarket_prices
                (market_id, timestamp, outcome, price, volume, updated_at)
                SELECT * FROM df
                """
            )
            return len(df)

    def upsert_polymarket_market(
        self, market_id: str, metadata: Dict[str, Any]
    ) -> None:
        """Upsert Polymarket market metadata.

        Args:
            market_id: Market identifier
            metadata: Market metadata dict
        """
        with self.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO polymarket_markets
                (market_id, title, description, category, resolution_date,
                 total_volume, is_active, mapped_sector, mapping_confidence, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                [
                    market_id,
                    metadata.get("title"),
                    metadata.get("description"),
                    metadata.get("category"),
                    metadata.get("resolution_date"),
                    metadata.get("total_volume"),
                    metadata.get("is_active", True),
                    metadata.get("mapped_sector"),
                    metadata.get("mapping_confidence"),
                ],
            )

    def get_polymarket_prices(
        self,
        market_ids: Optional[List[str]] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        outcome: str = "YES",
    ) -> pd.DataFrame:
        """Query Polymarket price data.

        Args:
            market_ids: Filter by market IDs
            start_date: Start date filter
            end_date: End date filter
            outcome: Outcome to filter (YES/NO)

        Returns:
            DataFrame with Polymarket prices
        """
        conditions = ["outcome = ?"]
        params: List[Any] = [outcome]

        if market_ids:
            placeholders = ", ".join(["?" for _ in market_ids])
            conditions.append(f"market_id IN ({placeholders})")
            params.extend(market_ids)

        if start_date:
            conditions.append("DATE(timestamp) >= ?")
            params.append(start_date)

        if end_date:
            conditions.append("DATE(timestamp) <= ?")
            params.append(end_date)

        where_clause = " AND ".join(conditions)

        query = f"""
            SELECT market_id, timestamp, outcome, price, volume
            FROM polymarket_prices
            WHERE {where_clause}
            ORDER BY market_id, timestamp
        """

        with self.connection() as conn:
            return conn.execute(query, params).fetchdf()

    # Feature operations
    def upsert_features(self, df: pd.DataFrame) -> int:
        """Upsert feature data.

        Args:
            df: DataFrame with columns: date, ticker, feature_name, value

        Returns:
            Number of rows upserted
        """
        if df.empty:
            return 0

        df = df.copy()
        df["updated_at"] = datetime.now()

        with self.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO features
                (date, ticker, feature_name, value, updated_at)
                SELECT * FROM df
                """
            )
            return len(df)

    def get_features(
        self,
        tickers: Optional[List[str]] = None,
        feature_names: Optional[List[str]] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        as_wide: bool = False,
    ) -> pd.DataFrame:
        """Query feature data.

        Args:
            tickers: Filter by tickers
            feature_names: Filter by feature names
            start_date: Start date filter
            end_date: End date filter
            as_wide: Pivot to wide format (features as columns)

        Returns:
            DataFrame with feature data
        """
        conditions = []
        params: List[Any] = []

        if tickers:
            placeholders = ", ".join(["?" for _ in tickers])
            conditions.append(f"ticker IN ({placeholders})")
            params.extend(tickers)

        if feature_names:
            placeholders = ", ".join(["?" for _ in feature_names])
            conditions.append(f"feature_name IN ({placeholders})")
            params.extend(feature_names)

        if start_date:
            conditions.append("date >= ?")
            params.append(start_date)

        if end_date:
            conditions.append("date <= ?")
            params.append(end_date)

        where_clause = " AND ".join(conditions) if conditions else "1=1"

        query = f"""
            SELECT date, ticker, feature_name, value
            FROM features
            WHERE {where_clause}
            ORDER BY date, ticker, feature_name
        """

        with self.connection() as conn:
            df = conn.execute(query, params).fetchdf()

        if as_wide and not df.empty:
            df = df.pivot(
                index=["date", "ticker"], columns="feature_name", values="value"
            ).reset_index()

        return df

    # Forecast operations
    def upsert_forecasts(self, df: pd.DataFrame, run_id: str) -> int:
        """Upsert forecast data.

        Args:
            df: DataFrame with columns: date, ticker, expected_return, uncertainty, etc.
            run_id: Run identifier

        Returns:
            Number of rows upserted
        """
        if df.empty:
            return 0

        df = df.copy()
        df["run_id"] = run_id
        df["updated_at"] = datetime.now()

        with self.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO forecasts
                (run_id, date, ticker, expected_return, uncertainty,
                 confidence_lower, confidence_upper, model_name, updated_at)
                SELECT run_id, date, ticker, expected_return, uncertainty,
                       confidence_lower, confidence_upper, model_name, updated_at
                FROM df
                """
            )
            return len(df)

    def get_forecasts(
        self,
        run_id: str,
        date_filter: Optional[date] = None,
    ) -> pd.DataFrame:
        """Query forecast data for a run.

        Args:
            run_id: Run identifier
            date_filter: Optional date filter

        Returns:
            DataFrame with forecasts
        """
        conditions = ["run_id = ?"]
        params: List[Any] = [run_id]

        if date_filter:
            conditions.append("date = ?")
            params.append(date_filter)

        where_clause = " AND ".join(conditions)

        query = f"""
            SELECT date, ticker, expected_return, uncertainty,
                   confidence_lower, confidence_upper, model_name
            FROM forecasts
            WHERE {where_clause}
            ORDER BY date, ticker
        """

        with self.connection() as conn:
            return conn.execute(query, params).fetchdf()

    # Covariance operations
    def upsert_covariance(
        self, cov_matrix: np.ndarray, tickers: List[str], run_id: str, as_of_date: date
    ) -> int:
        """Store covariance matrix.

        Args:
            cov_matrix: N x N covariance matrix
            tickers: Ticker symbols (order matches matrix)
            run_id: Run identifier
            as_of_date: As-of date

        Returns:
            Number of rows upserted
        """
        rows = []
        for i, ticker_i in enumerate(tickers):
            for j, ticker_j in enumerate(tickers):
                rows.append(
                    {
                        "run_id": run_id,
                        "date": as_of_date,
                        "ticker_i": ticker_i,
                        "ticker_j": ticker_j,
                        "value": cov_matrix[i, j],
                    }
                )

        df = pd.DataFrame(rows)
        df["updated_at"] = datetime.now()

        with self.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO covariance
                (run_id, date, ticker_i, ticker_j, value, updated_at)
                SELECT * FROM df
                """
            )
            return len(df)

    def get_covariance(
        self, run_id: str, as_of_date: date, tickers: List[str]
    ) -> np.ndarray:
        """Retrieve covariance matrix.

        Args:
            run_id: Run identifier
            as_of_date: As-of date
            tickers: Ticker symbols (determines order)

        Returns:
            Covariance matrix as numpy array
        """
        with self.connection() as conn:
            df = conn.execute(
                """
                SELECT ticker_i, ticker_j, value
                FROM covariance
                WHERE run_id = ? AND date = ?
                """,
                [run_id, as_of_date],
            ).fetchdf()

        n = len(tickers)
        cov_matrix = np.zeros((n, n))

        if df.empty:
            return cov_matrix

        ticker_idx = {t: i for i, t in enumerate(tickers)}

        for _, row in df.iterrows():
            i = ticker_idx.get(row["ticker_i"])
            j = ticker_idx.get(row["ticker_j"])
            if i is not None and j is not None:
                cov_matrix[i, j] = row["value"]

        return cov_matrix

    # Weight operations
    def upsert_weights(self, df: pd.DataFrame, run_id: str) -> int:
        """Upsert portfolio weights.

        Args:
            df: DataFrame with columns: date, ticker, weight, prev_weight, turnover
            run_id: Run identifier

        Returns:
            Number of rows upserted
        """
        if df.empty:
            return 0

        df = df.copy()
        df["run_id"] = run_id
        df["updated_at"] = datetime.now()

        with self.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO weights
                (run_id, date, ticker, weight, prev_weight, turnover, updated_at)
                SELECT run_id, date, ticker, weight, prev_weight, turnover, updated_at
                FROM df
                """
            )
            return len(df)

    def get_weights(
        self,
        run_id: str,
        date_filter: Optional[date] = None,
    ) -> pd.DataFrame:
        """Query portfolio weights.

        Args:
            run_id: Run identifier
            date_filter: Optional date filter

        Returns:
            DataFrame with weights
        """
        conditions = ["run_id = ?"]
        params: List[Any] = [run_id]

        if date_filter:
            conditions.append("date = ?")
            params.append(date_filter)

        where_clause = " AND ".join(conditions)

        query = f"""
            SELECT date, ticker, weight, prev_weight, turnover
            FROM weights
            WHERE {where_clause}
            ORDER BY date, ticker
        """

        with self.connection() as conn:
            return conn.execute(query, params).fetchdf()

    def get_latest_weights(self, run_id: str) -> pd.DataFrame:
        """Get the most recent weights for a run.

        Args:
            run_id: Run identifier

        Returns:
            DataFrame with latest weights
        """
        with self.connection() as conn:
            return conn.execute(
                """
                SELECT ticker, weight
                FROM weights
                WHERE run_id = ? AND date = (
                    SELECT MAX(date) FROM weights WHERE run_id = ?
                )
                ORDER BY ticker
                """,
                [run_id, run_id],
            ).fetchdf()

    # Utility methods
    def get_date_range(self, table: str) -> Tuple[Optional[date], Optional[date]]:
        """Get date range for a table.

        Args:
            table: Table name

        Returns:
            Tuple of (min_date, max_date)
        """
        if table not in self.TABLES:
            raise ValueError(f"Unknown table: {table}")

        with self.connection() as conn:
            result = conn.execute(
                f"SELECT MIN(date), MAX(date) FROM {table}"
            ).fetchone()
            return (result[0], result[1]) if result else (None, None)

    def vacuum(self) -> None:
        """Vacuum the database to reclaim space."""
        with self.connection() as conn:
            conn.execute("VACUUM")

    def export_to_parquet(self, table: str, output_path: Path) -> None:
        """Export a table to Parquet format.

        Args:
            table: Table name
            output_path: Output file path
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with self.connection() as conn:
            conn.execute(
                f"COPY {table} TO '{output_path}' (FORMAT PARQUET)"
            )
