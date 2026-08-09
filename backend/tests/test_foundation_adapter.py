from __future__ import annotations

import json
from datetime import date

import pandas as pd
from app.adapters.market_data.base import DailyBarsRequest
from app.adapters.market_data.foundation import FoundationDailyAdapter
from app.core.config import Settings
from app.db.repositories import MarketDataSnapshotRepository, decode_json
from app.db.session import create_session_factory, initialize_database
from app.services.market_data import MarketDataSnapshotService


def _foundation_fixture(root) -> None:
    release_id = "fixture-release"
    pointer = {
        "release_id": release_id,
        "as_of": "2026-08-07",
        "datasets": ["daily_raw", "daily_adjusted"],
        "dataset_sources": {"daily_raw": release_id, "daily_adjusted": release_id},
    }
    root.mkdir(parents=True)
    (root / "current.json").write_text(json.dumps(pointer), encoding="utf-8")
    rows = [
        {
            "symbol": "000001.SZ",
            "trade_date": pd.Timestamp("2026-08-06"),
            "open": 10.0,
            "high": 11.0,
            "low": 9.5,
            "close": 10.5,
            "pre_close": 10.0,
            "volume": 100.0,
            "amount": 1000.0,
            "suspended": False,
            "limit_up": False,
            "quality_status": "passing",
        },
        {
            "symbol": "000001.SZ",
            "trade_date": pd.Timestamp("2026-08-07"),
            "open": 10.5,
            "high": 11.5,
            "low": 10.0,
            "close": 11.0,
            "pre_close": 10.5,
            "volume": 120.0,
            "amount": 1250.0,
            "suspended": False,
            "limit_up": False,
            "quality_status": "passing",
        },
    ]
    for dataset in ("daily_raw", "daily_adjusted"):
        destination = root / "warehouse" / dataset / f"release_id={release_id}"
        destination.mkdir(parents=True)
        frame = pd.DataFrame(rows)
        if dataset == "daily_adjusted":
            frame["adjustment_factor"] = [2.0, 2.0]
            frame[["open", "high", "low", "close", "pre_close"]] *= 0.5
        frame.to_parquet(destination / "part-000.parquet", index=False)


def test_foundation_adapter_reads_current_release_without_writing_it(tmp_path) -> None:
    root = tmp_path / "foundation"
    _foundation_fixture(root)
    adapter = FoundationDailyAdapter(root)

    status = adapter.status()
    daily = adapter.fetch_daily(DailyBarsRequest(date(2026, 8, 6), date(2026, 8, 7), ("000001",)))

    assert status.reachable is True
    assert status.metadata["release_id"] == "fixture-release"
    assert daily["symbol"].tolist() == ["000001", "000001"]
    assert daily["source"].unique().tolist() == ["ashare-data-foundation"]


def test_foundation_adapter_pins_one_release_for_its_lifetime(tmp_path) -> None:
    root = tmp_path / "foundation"
    _foundation_fixture(root)
    adapter = FoundationDailyAdapter(root)
    status = adapter.status()

    pointer = json.loads((root / "current.json").read_text(encoding="utf-8"))
    pointer["release_id"] = "newer-release"
    pointer["as_of"] = "2026-08-08"
    (root / "current.json").write_text(json.dumps(pointer), encoding="utf-8")

    daily = adapter.fetch_daily(
        DailyBarsRequest(date(2026, 8, 6), date(2026, 8, 7), ("000001",))
    )

    assert status.metadata["release_id"] == "fixture-release"
    assert daily["foundation_release_id"].unique().tolist() == ["fixture-release"]


def test_snapshot_materializes_a_pinned_read_only_foundation_view(tmp_path) -> None:
    foundation = tmp_path / "foundation"
    _foundation_fixture(foundation)
    database_url = f"sqlite:///{(tmp_path / 'selection.db').as_posix()}"
    initialize_database(database_url)
    settings = Settings(
        _env_file=None,
        database_url=database_url,
        data_root=tmp_path / "data",
        artifact_root=tmp_path / "artifacts",
        foundation_enabled=True,
        foundation_root=foundation,
        freestockdb_enabled=False,
    )
    factory = create_session_factory(database_url)
    with factory() as session:
        record = MarketDataSnapshotService(settings).create_snapshot(
            repository=MarketDataSnapshotRepository(session),
            start_date=date(2026, 8, 6),
            end_date=date(2026, 8, 7),
            provider_code="ashare-foundation",
        )

    output = pd.read_parquet(record.daily_path)
    metadata = decode_json(record.metadata_json)
    assert record.provider_code == "ashare-foundation"
    assert record.status == "ready"
    assert metadata["foundation_release_id"] == "fixture-release"
    assert output["qfq_close"].tolist() == [5.25, 5.5]
    assert output["adj_factor"].tolist() == [2.0, 2.0]
