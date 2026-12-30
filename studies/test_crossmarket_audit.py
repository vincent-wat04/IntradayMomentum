"""Regression checks for Phase-0 cross-market data and baseline audits."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from studies import cross_market_data_audit as audit

HERE = Path(__file__).resolve().parent
TAB = HERE.parent / "outputs" / "tables"


def test_data_availability_does_not_conflate_qqq_with_tqqq_or_nq():
    data = pd.read_csv(TAB / "cross_market_data_availability.csv").set_index("symbol")
    assert bool(data.loc["QQQ", "historical_ohlcv_ready"])
    assert bool(data.loc["TQQQ", "historical_ohlcv_ready"])
    assert not bool(data.loc["NQ", "historical_ohlcv_ready"])
    assert not bool(data.loc["MNQ", "historical_ohlcv_ready"])
    assert not bool(data.loc["NQ", "cross_market_data_gate_passed"])
    assert not bool(data.loc["MNQ", "cross_market_data_gate_passed"])
    assert not bool(data.loc["NQ", "contract_inventory_valid"])
    assert data.loc["NQ", "futures_gate_reason"] == "missing_symbol_manifest"
    assert not bool(data.loc["QQQ", "etf_sync_gate_passed"])
    assert not bool(data.loc["QQQ", "nq_qqq_tqqq_sync_gate_passed"])


def test_v5_reproduction_records_fresh_tolerance_failure_and_manifest_state_explicitly():
    data = pd.read_csv(TAB / "cross_market_v5_baseline_reproduction.csv").set_index("period")
    assert (data.difference.abs() <= data.tolerance).equals(data.reproduction_passed)
    assert bool(data.loc["全 19-26", "reproduction_passed"])
    assert bool(data.loc["dev 19-22", "reproduction_passed"])
    assert not bool(data.loc["test 23-26", "reproduction_passed"])
    assert "manifest_passed" in data and "overall_gate_passed" in data
    assert data.fresh_run.all()
    assert not data.manifest_passed.any()
    assert not data.overall_gate_passed.any()


def _csv(root: Path, relative: str, rows: list[dict]) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _minute_rows(start: str, end: str, first_close: float, last_close: float, session: str) -> list[dict]:
    midpoint = (pd.Timestamp(start) + pd.Timedelta(minutes=1)).isoformat()
    return [
        {"ts": start, "o": first_close, "h": first_close + 1, "l": first_close - 1, "c": first_close, "v": 10, "session": session},
        {"ts": midpoint, "o": first_close + 0.5, "h": first_close + 1.5, "l": first_close - 0.5, "c": first_close + 0.5, "v": 11, "session": session},
        {"ts": end, "o": last_close, "h": last_close + 1, "l": last_close - 1, "c": last_close, "v": 12, "session": session},
    ]


def _valid_futures_entry(root: Path) -> dict:
    """Create a two-contract, continuous fixture with audited additive roll adjustment."""
    _csv(root, "futures/NQF26.csv", _minute_rows(
        "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z", 100.0, 101.0, "2026-01-01",
    ))
    _csv(root, "futures/NQG26.csv", _minute_rows(
        "2026-01-02T00:00:00Z", "2026-01-03T00:00:00Z", 102.0, 103.0, "2026-01-02",
    ))
    _csv(root, "futures/rolls.csv", [{
        "roll_date": "2026-01-02T00:00:00Z", "old_contract": "NQF26", "new_contract": "NQG26", "adjustment": 1.0,
    }])
    _csv(root, "futures/continuity.csv", [{
        "roll_date": "2026-01-02T00:00:00Z", "old_contract": "NQF26", "new_contract": "NQG26",
        "old_observation_timestamp": "2026-01-02T00:00:00Z", "new_observation_timestamp": "2026-01-02T00:00:00Z",
        "old_close": 101.0, "new_close": 102.0, "adjusted_old_close": 102.0,
        "adjusted_new_close": 102.0, "adjusted_gap_bps": 0.0,
    }])
    _csv(root, "futures/minute_calendar.csv", [
        {"ts": "2026-01-01T00:00:00Z", "session": "2026-01-01"},
        {"ts": "2026-01-01T00:01:00Z", "session": "2026-01-01"},
        {"ts": "2026-01-02T00:00:00Z", "session": "2026-01-02"},
        {"ts": "2026-01-02T00:01:00Z", "session": "2026-01-02"},
    ])
    calendar_path = root / "futures/minute_calendar.csv"
    columns = {"timestamp": "ts", "open": "o", "high": "h", "low": "l", "close": "c", "volume": "v", "session": "session"}
    return {
        "provider": "fixture", "symbol_convention": "NQ<month><year>",
        "fields": {
            "contract_specific": True, "exchange_timestamp": True, "trade_price_size": True,
            "bid_ask_mid": True, "depth_levels": True, "roll_metadata": True, "timezone": "UTC",
            "timestamp_encoding": "iso8601_offset",
        },
        "contracts": [
            {"symbol": "NQF26", "path": "futures/NQF26.csv", "start": "2026-01-01T00:00:00Z", "end": "2026-01-02T00:00:00Z", "columns": columns},
            {"symbol": "NQG26", "path": "futures/NQG26.csv", "start": "2026-01-02T00:00:00Z", "end": "2026-01-03T00:00:00Z", "columns": columns},
        ],
        "active_contract_schedule": [
            {"start": "2026-01-01T00:00:00Z", "end": "2026-01-02T00:00:00Z", "contract": "NQF26"},
            {"start": "2026-01-02T00:00:00Z", "end": "2026-01-03T00:00:00Z", "contract": "NQG26"},
        ],
        "roll_file": "futures/rolls.csv", "roll_continuity_file": "futures/continuity.csv",
        "minute_calendar_file": "futures/minute_calendar.csv",
        "minute_calendar_columns": {"timestamp": "ts", "session": "session"},
        "minute_calendar_source": "fixture exchange minute grid",
        "minute_calendar_version": "fixture-v1",
        "minute_calendar_sha256": audit._file_sha256(calendar_path),
        "minute_bar_interval_seconds": 60,
        "max_roll_gap_bps": 10.0, "max_roll_observation_offset_seconds": 0.0,
    }


def _use_temp_root(monkeypatch, root: Path) -> None:
    monkeypatch.setattr(audit, "ROOT", root)
    monkeypatch.setattr(audit, "HF", root / "hf")


def test_contract_audit_accepts_complete_contiguous_and_reconciled_roll(monkeypatch, tmp_path):
    _use_temp_root(monkeypatch, tmp_path)
    entry = _valid_futures_entry(tmp_path)
    assert audit.contract_evidence(entry) == (True, True, True, "ok")


def test_contract_audit_rejects_shared_raw_file_across_contracts(monkeypatch, tmp_path):
    _use_temp_root(monkeypatch, tmp_path)
    entry = _valid_futures_entry(tmp_path)
    entry["contracts"][1]["path"] = entry["contracts"][0]["path"]
    contract_ok, _, roll_ok, _ = audit.contract_evidence(entry)
    assert not contract_ok
    assert not roll_ok


def test_contract_audit_rejects_schedule_gap(monkeypatch, tmp_path):
    _use_temp_root(monkeypatch, tmp_path)
    entry = _valid_futures_entry(tmp_path)
    entry["active_contract_schedule"][1]["start"] = "2026-01-02T01:00:00Z"
    contract_ok, _, roll_ok, _ = audit.contract_evidence(entry)
    assert not contract_ok
    assert not roll_ok


def test_contract_audit_rejects_schedule_overlap(monkeypatch, tmp_path):
    _use_temp_root(monkeypatch, tmp_path)
    entry = _valid_futures_entry(tmp_path)
    entry["active_contract_schedule"][1]["start"] = "2026-01-01T23:00:00Z"
    contract_ok, _, roll_ok, _ = audit.contract_evidence(entry)
    assert not contract_ok
    assert not roll_ok


def test_contract_audit_rejects_missing_minute_grid_timestamp(monkeypatch, tmp_path):
    _use_temp_root(monkeypatch, tmp_path)
    entry = _valid_futures_entry(tmp_path)
    _csv(tmp_path, "futures/minute_calendar.csv", [
        {"ts": "2026-01-01T00:00:00Z", "session": "2026-01-01"},
        {"ts": "2026-01-01T00:01:00Z", "session": "2026-01-01"},
        {"ts": "2026-01-01T00:02:00Z", "session": "2026-01-01"},
        {"ts": "2026-01-02T00:00:00Z", "session": "2026-01-02"},
        {"ts": "2026-01-02T00:01:00Z", "session": "2026-01-02"},
    ])
    entry["minute_calendar_sha256"] = audit._file_sha256(tmp_path / "futures/minute_calendar.csv")
    contract_ok, _, roll_ok, _ = audit.contract_evidence(entry)
    assert not contract_ok
    assert not roll_ok


def test_contract_audit_rejects_undocumented_naive_raw_timestamps(monkeypatch, tmp_path):
    _use_temp_root(monkeypatch, tmp_path)
    entry = _valid_futures_entry(tmp_path)
    for relative in ("futures/NQF26.csv", "futures/NQG26.csv"):
        frame = pd.read_csv(tmp_path / relative)
        frame["ts"] = frame["ts"].str.replace("Z", "", regex=False).str.replace("+00:00", "", regex=False)
        frame.to_csv(tmp_path / relative, index=False)
    contract_ok, _, roll_ok, _ = audit.contract_evidence(entry)
    assert not contract_ok
    assert not roll_ok


def test_contract_audit_rejects_empty_roll_evidence(monkeypatch, tmp_path):
    _use_temp_root(monkeypatch, tmp_path)
    entry = _valid_futures_entry(tmp_path)
    _csv(tmp_path, "futures/rolls.csv", [])
    # Preserve the required headers while making the evidence table empty.
    pd.DataFrame(columns=["roll_date", "old_contract", "new_contract", "adjustment"]).to_csv(tmp_path / "futures/rolls.csv", index=False)
    _, _, roll_ok, _ = audit.contract_evidence(entry)
    assert not roll_ok


def test_contract_audit_rejects_tenfold_continuity_jump(monkeypatch, tmp_path):
    _use_temp_root(monkeypatch, tmp_path)
    entry = _valid_futures_entry(tmp_path)
    _csv(tmp_path, "futures/NQG26.csv", _minute_rows(
        "2026-01-02T00:00:00Z", "2026-01-03T00:00:00Z", 1020.0, 1030.0, "2026-01-02",
    ))
    _csv(tmp_path, "futures/continuity.csv", [{
        "roll_date": "2026-01-02T00:00:00Z", "old_contract": "NQF26", "new_contract": "NQG26",
        "old_observation_timestamp": "2026-01-02T00:00:00Z", "new_observation_timestamp": "2026-01-02T00:00:00Z",
        "old_close": 101.0, "new_close": 1020.0, "adjusted_old_close": 102.0,
        "adjusted_new_close": 1020.0, "adjusted_gap_bps": 90000.0,
    }])
    _, _, roll_ok, _ = audit.contract_evidence(entry)
    assert not roll_ok


def _add_valid_trade_book(root: Path, entry: dict) -> None:
    datasets = {
        "trades": ("trade", {"timestamp": "ts", "session": "session", "sequence": "seq", "price": "price", "size": "size", "aggressor_side": "side"}),
        "quotes": ("quote", {"timestamp": "ts", "session": "session", "sequence": "seq", "bid": "bid", "ask": "ask", "bid_size": "bid_size", "ask_size": "ask_size"}),
        "depth": ("depth", {"timestamp": "ts", "session": "session", "sequence": "seq", "side": "side", "price": "price", "size": "size", "level": "level", "event_type": "event"}),
    }
    entry["trade_quote_depth"] = {name: [] for name in datasets}
    for dataset_name, (prefix, columns) in datasets.items():
        for contract in entry["contracts"]:
            start, end = contract["start"], contract["end"]
            session = start[:10]
            if dataset_name == "trades":
                rows = [{"ts": start, "session": session, "seq": 1, "price": 100, "size": 1, "side": "buy"}, {"ts": end, "session": session, "seq": 2, "price": 101, "size": 2, "side": "sell"}]
            elif dataset_name == "quotes":
                rows = [{"ts": start, "session": session, "seq": 1, "bid": 99, "ask": 101, "bid_size": 1, "ask_size": 2}, {"ts": end, "session": session, "seq": 2, "bid": 100, "ask": 102, "bid_size": 2, "ask_size": 3}]
            else:
                rows = [{"ts": start, "session": session, "seq": 1, "side": "bid", "price": 99, "size": 1, "level": 1, "event": "add"}, {"ts": end, "session": session, "seq": 2, "side": "ask", "price": 101, "size": 2, "level": 1, "event": "add"}]
            relative = f"futures/{prefix}_{contract['symbol']}.csv"
            _csv(root, relative, rows)
            entry["trade_quote_depth"][dataset_name].append({
                "contract": contract["symbol"], "path": relative, "start": start, "end": end,
                "source_clock": "exchange_timestamp", "columns": columns,
            })


def test_trade_book_gate_rejects_bad_quote_and_sequence_semantics(monkeypatch, tmp_path):
    _use_temp_root(monkeypatch, tmp_path)
    entry = _valid_futures_entry(tmp_path)
    _add_valid_trade_book(tmp_path, entry)
    assert audit.trade_book_evidence(entry, audit._contract_evidence_detail(entry)["active_contract_intervals"]) == (True, "ok")
    _csv(tmp_path, "futures/quote_NQF26.csv", [
        {"ts": "2026-01-01T00:00:00Z", "session": "2026-01-01", "seq": 1, "bid": 100, "ask": 100, "bid_size": 1, "ask_size": 1},
        {"ts": "2026-01-02T00:00:00Z", "session": "2026-01-01", "seq": 1, "bid": 101, "ask": 102, "bid_size": 1, "ask_size": 1},
    ])
    passed, reason = audit.trade_book_evidence(entry, audit._contract_evidence_detail(entry)["active_contract_intervals"])
    assert not passed
    assert reason == "invalid_quotes_file_or_schema"


def test_trade_book_gate_requires_full_active_contract_coverage(monkeypatch, tmp_path):
    _use_temp_root(monkeypatch, tmp_path)
    entry = _valid_futures_entry(tmp_path)
    _add_valid_trade_book(tmp_path, entry)
    for dataset in entry["trade_quote_depth"].values():
        item = next(row for row in dataset if row["contract"] == "NQG26")
        item["end"] = "2026-01-02T00:01:00Z"
    passed, reason = audit.trade_book_evidence(entry, audit._contract_evidence_detail(entry)["active_contract_intervals"])
    assert not passed
    assert reason == "incomplete_trades_active_contract_coverage"


def test_trade_book_gate_rejects_collector_receive_timestamps(monkeypatch, tmp_path):
    _use_temp_root(monkeypatch, tmp_path)
    entry = _valid_futures_entry(tmp_path)
    _add_valid_trade_book(tmp_path, entry)
    entry["trade_quote_depth"]["trades"][0]["source_clock"] = "collector_receive_timestamp"
    passed, reason = audit.trade_book_evidence(entry, audit._contract_evidence_detail(entry)["active_contract_intervals"])
    assert not passed
    assert reason == "unsupported_trades_clock"


def test_etf_true_flow_gate_rejects_boolean_claim_without_mapped_files(monkeypatch, tmp_path):
    _use_temp_root(monkeypatch, tmp_path)
    entry = _etf_sync_entry()
    entry["fields"] = {"trade_price_size": True, "bid_ask_mid": True, "depth_levels": True}
    passed, reason = audit.etf_trade_book_evidence(entry, "QQQ")
    assert not passed
    assert reason == "missing_trade_book_contract"


def _etf_sync_entry() -> dict:
    return {
        "sync": {
            "source_clock": "exchange_timestamp", "timezone": "UTC", "timestamp_encoding": "iso8601_offset", "dst_policy": "IANA",
            "bar_label": "bar-end", "availability_semantics": "available at bar close",
            "session_calendar": "fixture", "timestamp_path": "etf/timestamps.csv",
            "timestamp_column": "ts", "session_column": "session", "price_path": "etf/timestamps.csv",
            "price_columns": {"timestamp": "ts", "close": "close", "session": "session"},
            "offset_audit_file": "etf/audit.csv",
            "max_offset_ms": 5, "max_out_of_order_rate": 0.01,
            "max_missing_interval_seconds": 60, "min_session_overlap_minutes": 300,
        }
    }


def test_etf_sync_gate_rejects_detached_timestamp_sidecar(monkeypatch, tmp_path):
    _use_temp_root(monkeypatch, tmp_path)
    entry = _etf_sync_entry()
    entry["sync"]["price_path"] = "etf/research_prices.csv"
    passed, reason = audit.etf_sync_evidence(entry, minute_exists=True)
    assert not passed
    assert reason == "etf_timestamp_not_bound_to_research_price_path"


def test_etf_sync_gate_rejects_audit_missing_used_sessions(monkeypatch, tmp_path):
    _use_temp_root(monkeypatch, tmp_path)
    _csv(tmp_path, "etf/timestamps.csv", [
        {"ts": "2026-01-01T00:00:00Z", "close": 100, "session": "2026-01-01"},
        {"ts": "2026-01-02T00:00:00Z", "close": 101, "session": "2026-01-02"},
    ])
    source_hash = audit._file_sha256(tmp_path / "etf/timestamps.csv")
    _csv(tmp_path, "etf/audit.csv", [{
        "session": "2026-01-01", "offset_ms_p99": 0, "out_of_order_rate": 0,
        "max_missing_interval_seconds": 0, "session_overlap_minutes": 360,
        "source_sha256": source_hash, "source_session_rows": 1,
    }])
    passed, reason = audit.etf_sync_evidence(_etf_sync_entry(), minute_exists=True)
    assert not passed
    assert reason == "etf_offset_audit_missing_used_sessions"


def test_etf_sync_counts_minute_buckets_not_high_frequency_events(monkeypatch, tmp_path):
    _use_temp_root(monkeypatch, tmp_path)
    _csv(tmp_path, "etf/timestamps.csv", [
        {"ts": "2026-01-01T00:00:00Z", "close": 100, "session": "2026-01-01"},
        {"ts": "2026-01-01T00:00:01Z", "close": 100, "session": "2026-01-01"},
        {"ts": "2026-01-01T00:00:02Z", "close": 100, "session": "2026-01-01"},
    ])
    _csv(tmp_path, "etf/audit.csv", [{
        "session": "2026-01-01", "offset_ms_p99": 0, "out_of_order_rate": 0,
        "max_missing_interval_seconds": 1, "session_overlap_minutes": 3,
        "source_sha256": audit._file_sha256(tmp_path / "etf/timestamps.csv"), "source_session_rows": 3,
    }])
    passed, reason = audit.etf_sync_evidence(_etf_sync_entry(), minute_exists=True)
    assert not passed
    assert reason == "etf_offset_audit_not_bound_to_price_input"


def test_etf_sync_gate_rejects_audit_not_bound_to_price_input(monkeypatch, tmp_path):
    _use_temp_root(monkeypatch, tmp_path)
    _csv(tmp_path, "etf/timestamps.csv", [
        {"ts": "2026-01-01T00:00:00Z", "close": 100, "session": "2026-01-01"},
        {"ts": "2026-01-01T00:01:00Z", "close": 101, "session": "2026-01-01"},
    ])
    _csv(tmp_path, "etf/audit.csv", [{
        "session": "2026-01-01", "offset_ms_p99": 0, "out_of_order_rate": 0,
        "max_missing_interval_seconds": 60, "session_overlap_minutes": 360,
        "source_sha256": "not-the-price-file", "source_session_rows": 2,
    }])
    passed, reason = audit.etf_sync_evidence(_etf_sync_entry(), minute_exists=True)
    assert not passed
    assert reason == "etf_offset_audit_source_hash_mismatch"


def test_three_market_sync_rejects_missing_common_session(monkeypatch, tmp_path):
    _use_temp_root(monkeypatch, tmp_path)
    columns = sorted(audit.COMBINED_SYNC_AUDIT_FIELDS)
    row = {column: 0 for column in columns}
    row.update({
        "session": "2026-01-01", "common_overlap_minutes": 360,
        "nq_source_sha256": "nq", "qqq_source_sha256": "qqq", "tqqq_source_sha256": "tqqq",
    })
    _csv(tmp_path, "sync/three_market.csv", [row])
    manifest = {"cross_market_sync": {
        "audit_file": "sync/three_market.csv", "required_markets": ["NQ", "QQQ", "TQQQ"],
        "max_pairwise_offset_ms": 5, "max_out_of_order_rate": 0.01,
        "max_missing_interval_seconds": 60, "min_common_overlap_minutes": 300,
    }}
    frame = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"]),
        "session": ["2026-01-01", "2026-01-02"],
    })
    nq = {"market_evidence": {"frame": frame, "source_sha256": "nq"}}
    ready = {"passed": True, "sessions": {"2026-01-01", "2026-01-02"}, "market_evidence": {"frame": frame, "source_sha256": "qqq"}}
    tqqq_ready = {"passed": True, "sessions": {"2026-01-01", "2026-01-02"}, "market_evidence": {"frame": frame, "source_sha256": "tqqq"}}
    passed, reason, required, audited = audit.combined_sync_evidence(manifest, nq, ready, tqqq_ready)
    assert not passed
    assert reason == "three_market_audit_missing_common_sessions"
    assert (required, audited) == (2, 1)
