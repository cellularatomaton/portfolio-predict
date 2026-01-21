"""
Parquet storage backend for Portfolio Predict.

Provides partitioned Parquet storage for time-series data with
efficient date range queries and incremental updates.
"""

from datetime import date
from pathlib import Path
from typing import List, Optional, Union

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


class ParquetStore:
    """Parquet-based storage with partition support."""

    # Schema definitions for different data types
    SCHEMAS = {
        "prices": pa.schema(
            [
                ("ticker", pa.string()),
                ("date", pa.date32()),
                ("open", pa.float64()),
                ("high", pa.float64()),
                ("low", pa.float64()),
                ("close", pa.float64()),
                ("adj_close", pa.float64()),
                ("volume", pa.int64()),
                ("source", pa.string()),
            ]
        ),
        "polymarket": pa.schema(
            [
                ("market_id", pa.string()),
                ("timestamp", pa.timestamp("us")),
                ("outcome", pa.string()),
                ("price", pa.float64()),
                ("volume", pa.float64()),
            ]
        ),
        "features": pa.schema(
            [
                ("date", pa.date32()),
                ("ticker", pa.string()),
                ("feature_name", pa.string()),
                ("value", pa.float64()),
            ]
        ),
        "forecasts": pa.schema(
            [
                ("run_id", pa.string()),
                ("date", pa.date32()),
                ("ticker", pa.string()),
                ("expected_return", pa.float64()),
                ("uncertainty", pa.float64()),
                ("model_name", pa.string()),
            ]
        ),
        "weights": pa.schema(
            [
                ("run_id", pa.string()),
                ("date", pa.date32()),
                ("ticker", pa.string()),
                ("weight", pa.float64()),
            ]
        ),
    }

    def __init__(self, base_dir: Union[str, Path]):
        """Initialize Parquet store.

        Args:
            base_dir: Base directory for Parquet files
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _get_partition_path(
        self, data_type: str, ticker: Optional[str] = None, year: Optional[int] = None
    ) -> Path:
        """Get path for partitioned data.

        Partition structure: {base_dir}/{data_type}/{ticker}/{year}.parquet

        Args:
            data_type: Type of data (prices, features, etc.)
            ticker: Ticker symbol (optional)
            year: Year for partition (optional)

        Returns:
            Path to partition file or directory
        """
        path = self.base_dir / data_type
        if ticker:
            path = path / ticker
        if year:
            path = path / f"{year}.parquet"
        return path

    def write_prices(
        self,
        df: pd.DataFrame,
        mode: str = "append",
    ) -> int:
        """Write price data to partitioned Parquet files.

        Args:
            df: DataFrame with price data
            mode: 'append' or 'overwrite'

        Returns:
            Number of rows written
        """
        if df.empty:
            return 0

        rows_written = 0

        # Ensure date column is proper type
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.date

        # Group by ticker and year
        df["_year"] = pd.to_datetime(df["date"]).dt.year

        for (ticker, year), group in df.groupby(["ticker", "_year"]):
            partition_path = self._get_partition_path("prices", ticker, year)
            partition_path.parent.mkdir(parents=True, exist_ok=True)

            # Remove temporary column
            group = group.drop(columns=["_year"])

            if mode == "append" and partition_path.exists():
                existing = pd.read_parquet(partition_path)
                # Deduplicate by date
                combined = pd.concat([existing, group], ignore_index=True)
                combined = combined.drop_duplicates(
                    subset=["ticker", "date"], keep="last"
                )
                combined = combined.sort_values("date")
                group = combined

            # Convert to Arrow table with schema
            table = pa.Table.from_pandas(group, schema=self.SCHEMAS["prices"])
            pq.write_table(table, partition_path, compression="snappy")

            rows_written += len(group)

        return rows_written

    def read_prices(
        self,
        tickers: Optional[List[str]] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
    ) -> pd.DataFrame:
        """Read price data from Parquet files.

        Args:
            tickers: Filter by tickers (None for all)
            start_date: Start date filter
            end_date: End date filter

        Returns:
            DataFrame with price data
        """
        prices_dir = self.base_dir / "prices"

        if not prices_dir.exists():
            return pd.DataFrame(columns=self.SCHEMAS["prices"].names)

        dfs = []

        # Determine which ticker directories to read
        if tickers:
            ticker_dirs = [prices_dir / t for t in tickers if (prices_dir / t).exists()]
        else:
            ticker_dirs = [d for d in prices_dir.iterdir() if d.is_dir()]

        # Determine year range
        if start_date and end_date:
            years = range(start_date.year, end_date.year + 1)
        else:
            years = None

        for ticker_dir in ticker_dirs:
            parquet_files = list(ticker_dir.glob("*.parquet"))

            # Filter by year if specified
            if years:
                parquet_files = [
                    f for f in parquet_files if int(f.stem) in years
                ]

            for pq_file in parquet_files:
                df = pd.read_parquet(pq_file)
                dfs.append(df)

        if not dfs:
            return pd.DataFrame(columns=self.SCHEMAS["prices"].names)

        result = pd.concat(dfs, ignore_index=True)

        # Apply date filters
        if start_date:
            result = result[result["date"] >= start_date]
        if end_date:
            result = result[result["date"] <= end_date]

        return result.sort_values(["ticker", "date"]).reset_index(drop=True)

    def write_features(
        self,
        df: pd.DataFrame,
        mode: str = "append",
    ) -> int:
        """Write feature data to Parquet.

        Args:
            df: DataFrame with feature data
            mode: 'append' or 'overwrite'

        Returns:
            Number of rows written
        """
        if df.empty:
            return 0

        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.date
        df["_year"] = pd.to_datetime(df["date"]).dt.year

        rows_written = 0

        for year, group in df.groupby("_year"):
            partition_path = self._get_partition_path("features", year=year)
            partition_path.parent.mkdir(parents=True, exist_ok=True)

            group = group.drop(columns=["_year"])

            if mode == "append" and partition_path.exists():
                existing = pd.read_parquet(partition_path)
                combined = pd.concat([existing, group], ignore_index=True)
                combined = combined.drop_duplicates(
                    subset=["date", "ticker", "feature_name"], keep="last"
                )
                group = combined

            table = pa.Table.from_pandas(group, schema=self.SCHEMAS["features"])
            pq.write_table(table, partition_path, compression="snappy")

            rows_written += len(group)

        return rows_written

    def read_features(
        self,
        tickers: Optional[List[str]] = None,
        feature_names: Optional[List[str]] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        as_wide: bool = False,
    ) -> pd.DataFrame:
        """Read feature data from Parquet.

        Args:
            tickers: Filter by tickers
            feature_names: Filter by feature names
            start_date: Start date filter
            end_date: End date filter
            as_wide: Pivot to wide format

        Returns:
            DataFrame with feature data
        """
        features_dir = self.base_dir / "features"

        if not features_dir.exists():
            return pd.DataFrame(columns=self.SCHEMAS["features"].names)

        parquet_files = list(features_dir.glob("*.parquet"))

        if not parquet_files:
            return pd.DataFrame(columns=self.SCHEMAS["features"].names)

        # Filter by year if date range specified
        if start_date and end_date:
            years = range(start_date.year, end_date.year + 1)
            parquet_files = [f for f in parquet_files if int(f.stem) in years]

        dfs = [pd.read_parquet(f) for f in parquet_files]

        if not dfs:
            return pd.DataFrame(columns=self.SCHEMAS["features"].names)

        result = pd.concat(dfs, ignore_index=True)

        # Apply filters
        if tickers:
            result = result[result["ticker"].isin(tickers)]
        if feature_names:
            result = result[result["feature_name"].isin(feature_names)]
        if start_date:
            result = result[result["date"] >= start_date]
        if end_date:
            result = result[result["date"] <= end_date]

        if as_wide and not result.empty:
            result = result.pivot(
                index=["date", "ticker"], columns="feature_name", values="value"
            ).reset_index()

        return result.sort_values(["date", "ticker"]).reset_index(drop=True)

    def write_forecasts(self, df: pd.DataFrame, run_id: str) -> int:
        """Write forecast data to Parquet.

        Args:
            df: DataFrame with forecast data
            run_id: Run identifier

        Returns:
            Number of rows written
        """
        if df.empty:
            return 0

        df = df.copy()
        df["run_id"] = run_id

        partition_path = self.base_dir / "forecasts" / f"{run_id}.parquet"
        partition_path.parent.mkdir(parents=True, exist_ok=True)

        table = pa.Table.from_pandas(df, schema=self.SCHEMAS["forecasts"])
        pq.write_table(table, partition_path, compression="snappy")

        return len(df)

    def read_forecasts(self, run_id: str) -> pd.DataFrame:
        """Read forecast data for a run.

        Args:
            run_id: Run identifier

        Returns:
            DataFrame with forecasts
        """
        partition_path = self.base_dir / "forecasts" / f"{run_id}.parquet"

        if not partition_path.exists():
            return pd.DataFrame(columns=self.SCHEMAS["forecasts"].names)

        return pd.read_parquet(partition_path)

    def write_weights(self, df: pd.DataFrame, run_id: str) -> int:
        """Write portfolio weights to Parquet.

        Args:
            df: DataFrame with weight data
            run_id: Run identifier

        Returns:
            Number of rows written
        """
        if df.empty:
            return 0

        df = df.copy()
        df["run_id"] = run_id

        partition_path = self.base_dir / "weights" / f"{run_id}.parquet"
        partition_path.parent.mkdir(parents=True, exist_ok=True)

        table = pa.Table.from_pandas(df, schema=self.SCHEMAS["weights"])
        pq.write_table(table, partition_path, compression="snappy")

        return len(df)

    def read_weights(self, run_id: str) -> pd.DataFrame:
        """Read portfolio weights for a run.

        Args:
            run_id: Run identifier

        Returns:
            DataFrame with weights
        """
        partition_path = self.base_dir / "weights" / f"{run_id}.parquet"

        if not partition_path.exists():
            return pd.DataFrame(columns=self.SCHEMAS["weights"].names)

        return pd.read_parquet(partition_path)

    def list_runs(self) -> List[str]:
        """List all run IDs with stored data.

        Returns:
            List of run IDs
        """
        runs = set()

        for subdir in ["forecasts", "weights"]:
            dir_path = self.base_dir / subdir
            if dir_path.exists():
                for f in dir_path.glob("*.parquet"):
                    runs.add(f.stem)

        return sorted(runs)

    def delete_run(self, run_id: str) -> None:
        """Delete all data for a run.

        Args:
            run_id: Run identifier
        """
        for subdir in ["forecasts", "weights"]:
            path = self.base_dir / subdir / f"{run_id}.parquet"
            if path.exists():
                path.unlink()

    def get_storage_stats(self) -> dict:
        """Get storage statistics.

        Returns:
            Dictionary with storage statistics
        """
        stats = {
            "total_size_mb": 0,
            "files": {},
        }

        for path in self.base_dir.rglob("*.parquet"):
            size_mb = path.stat().st_size / (1024 * 1024)
            stats["total_size_mb"] += size_mb

            relative_path = path.relative_to(self.base_dir)
            data_type = relative_path.parts[0]

            if data_type not in stats["files"]:
                stats["files"][data_type] = {"count": 0, "size_mb": 0}

            stats["files"][data_type]["count"] += 1
            stats["files"][data_type]["size_mb"] += size_mb

        return stats
