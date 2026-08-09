from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.adapters.market_data.base import (
    DailyBarsRequest,
    MarketDataProviderStatus,
    MinuteBarsRequest,
)


class FoundationDailyAdapter:
    """Read a release pinned by the foundation's atomic current.json pointer."""

    provider_code = "ashare-foundation"

    def __init__(self, root: Path):
        self.root = Path(root).expanduser().resolve()
        self._pinned_release: dict[str, Any] | None = None

    def _read_current_release(self) -> dict[str, Any]:
        pointer = self.root / "current.json"
        if not pointer.is_file():
            raise FileNotFoundError(f"A-share foundation pointer is missing: {pointer}")
        value = json.loads(pointer.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or not value.get("release_id"):
            raise ValueError(f"invalid A-share foundation pointer: {pointer}")
        return value

    def _release(self) -> dict[str, Any]:
        if self._pinned_release is None:
            self._pinned_release = self._read_current_release()
        return self._pinned_release

    def _dataset_path(self, dataset: str, release: dict[str, Any] | None = None) -> Path:
        selected = release or self._release()
        source_release = (selected.get("dataset_sources") or {}).get(dataset) or selected[
            "release_id"
        ]
        path = self.root / "warehouse" / dataset / f"release_id={source_release}"
        if dataset not in selected.get("datasets", []) or not path.is_dir():
            raise FileNotFoundError(f"foundation dataset is unavailable: {dataset} at {path}")
        return path

    def status(self) -> MarketDataProviderStatus:
        try:
            release = self._release()
            latest = date.fromisoformat(str(release["as_of"]))
            instrument_count = len(self.fetch_cross_section(latest, columns=["symbol"]))
            return MarketDataProviderStatus(
                provider_code=self.provider_code,
                configured=True,
                reachable=True,
                endpoint=str(self.root),
                read_only=True,
                daily_latest_date=latest,
                daily_instrument_count=instrument_count,
                capabilities=("daily_ohlcv", "qfq", "release_pinning", "quality_status"),
                limitations=("daily_only", "minute_data_unavailable"),
                checked_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                metadata={"release_id": release["release_id"], "as_of": release["as_of"]},
            )
        except (FileNotFoundError, KeyError, TypeError, ValueError, OSError) as error:
            return MarketDataProviderStatus(
                provider_code=self.provider_code,
                configured=(self.root / "current.json").is_file(),
                reachable=False,
                endpoint=str(self.root),
                read_only=True,
                capabilities=("daily_ohlcv", "qfq", "release_pinning"),
                limitations=("foundation_unavailable",),
                checked_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                error=str(error),
            )

    def fetch_daily(self, request: DailyBarsRequest) -> pd.DataFrame:
        return self._fetch(request, "daily_raw")

    def fetch_adjusted(self, request: DailyBarsRequest) -> pd.DataFrame:
        return self._fetch(request, "daily_adjusted")

    def fetch_minute(self, request: MinuteBarsRequest) -> dict[str, pd.DataFrame]:
        del request
        return {}

    def fetch_cross_section(self, as_of: date, *, columns: list[str] | None = None) -> pd.DataFrame:
        path = self._dataset_path("daily_raw")
        selected = columns or None
        return pd.read_parquet(
            path,
            columns=selected,
            filters=[("trade_date", "==", pd.Timestamp(as_of))],
        )

    def _fetch(self, request: DailyBarsRequest, dataset: str) -> pd.DataFrame:
        if request.start_date > request.end_date:
            raise ValueError("daily request start_date must not be after end_date")
        foundation_symbols = [_foundation_symbol(symbol) for symbol in request.symbols]
        filters: list[tuple[str, str, object]] = [
            ("trade_date", ">=", pd.Timestamp(request.start_date)),
            ("trade_date", "<=", pd.Timestamp(request.end_date)),
        ]
        if foundation_symbols:
            filters.append(("symbol", "in", foundation_symbols))
        frame = pd.read_parquet(self._dataset_path(dataset), filters=filters)
        if frame.empty:
            return pd.DataFrame(
                columns=["date", "symbol", "open", "high", "low", "close", "volume", "amount"]
            )
        output = frame.rename(
            columns={"trade_date": "date", "adjustment_factor": "adj_factor"}
        ).copy()
        output["date"] = pd.to_datetime(output["date"])
        output["foundation_symbol"] = output["symbol"].astype(str)
        output["symbol"] = output["foundation_symbol"].str.split(".").str[0]
        output["source"] = "ashare-data-foundation"
        output["foundation_release_id"] = str(self._release()["release_id"])
        output["volume_unit"] = "shares"
        output["limit_down"] = False
        output["one_word_limit_up"] = False
        output["one_word_limit_down"] = False
        if "adj_factor" not in output:
            output["adj_factor"] = 1.0
        return (
            output.sort_values(["symbol", "date"])
            .drop_duplicates(["symbol", "date"])
            .reset_index(drop=True)
        )


def _foundation_symbol(symbol: str) -> str:
    value = str(symbol).strip().upper()
    if "." in value:
        return value
    if not value.isdigit() or len(value) != 6:
        raise ValueError(f"invalid A-share symbol: {symbol}")
    if value.startswith(("4", "8", "9")):
        exchange = "BJ"
    elif value.startswith(("5", "6", "688")):
        exchange = "SH"
    else:
        exchange = "SZ"
    return f"{value}.{exchange}"
