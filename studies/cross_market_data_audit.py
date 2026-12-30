"""Fail-closed NQ–QQQ–TQQQ data-contract audit; it never constructs factors."""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TAB = REPO / "outputs" / "tables"
ROOT = Path(os.environ.get("ETFT_DATA", "/projects/sandbox/data"))
HF = Path(os.environ.get("HF_DATA", "/projects/sandbox/data_hf"))
CONTRACT_MANIFEST = REPO / "data" / "cross_market_contract_manifest.json"

MINUTE_FIELDS = {"timestamp", "open", "high", "low", "close", "volume", "session"}
ETF_SYNC_FIELDS = {
    "source_clock", "timezone", "timestamp_encoding", "dst_policy", "bar_label", "availability_semantics",
    "session_calendar", "timestamp_path", "timestamp_column", "session_column", "price_path",
    "price_columns", "offset_audit_file", "max_offset_ms", "max_out_of_order_rate",
    "max_missing_interval_seconds", "min_session_overlap_minutes",
}
MINUTE_CALENDAR_FIELDS = {"timestamp", "session"}
TRADE_BOOK_FIELDS = {
    "trades": {"timestamp", "session", "sequence", "price", "size", "aggressor_side"},
    "quotes": {"timestamp", "session", "sequence", "bid", "ask", "bid_size", "ask_size"},
    "depth": {"timestamp", "session", "sequence", "side", "price", "size", "level", "event_type"},
}
COMBINED_SYNC_AUDIT_FIELDS = {
    "session", "nq_qqq_offset_ms_p99", "nq_tqqq_offset_ms_p99", "qqq_tqqq_offset_ms_p99",
    "common_overlap_minutes", "nq_out_of_order_rate", "qqq_out_of_order_rate",
    "tqqq_out_of_order_rate", "nq_max_missing_interval_seconds",
    "qqq_max_missing_interval_seconds", "tqqq_max_missing_interval_seconds",
    "nq_source_sha256", "qqq_source_sha256", "tqqq_source_sha256",
    "nq_session_rows", "qqq_session_rows", "tqqq_session_rows", "common_minute_bucket_count",
}


def contract_like_files(symbol: str) -> list[Path]:
    """Inventory dated-contract-like names. This never grants readiness by itself."""
    token = re.compile(rf"(^|[_\-.]){re.escape(symbol.upper())}(?:[FGHJKMNQUVXZ]\d{{1,2}}|[_\-.])", re.I)
    matches: list[Path] = []
    for base in (ROOT, HF):
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if path.is_file() and token.search(path.name):
                matches.append(path)
    return sorted(set(matches))


def minute_summary(symbol: str) -> dict[str, Any]:
    path = ROOT / "raw" / "min1" / f"{symbol}.csv"
    if not path.exists():
        return {"minute_file": "", "minute_exists": False, "minute_rows": 0, "minute_columns": ""}
    data = pd.read_csv(path, nrows=5)
    return {
        "minute_file": str(path.relative_to(ROOT.parent)),
        "minute_exists": True,
        "minute_rows": sum(1 for _ in path.open()) - 1,
        "minute_columns": ";".join(data.columns),
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _composite_source_sha256(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(set(paths)):
        digest.update(str(path.relative_to(ROOT.resolve())).encode())
        digest.update(_file_sha256(path).encode())
    return digest.hexdigest()


def _data_path(relative: Any) -> Path:
    """Resolve a manifest path only if it stays within the configured data root."""
    if not isinstance(relative, str) or not relative:
        raise ValueError("missing data path")
    root = ROOT.resolve()
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("manifest path escapes ETFT_DATA")
    return path


def _read_table(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path, columns=columns)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, usecols=columns)
    raise ValueError(f"unsupported data extension: {path.suffix}")


def _parse_series(values: pd.Series, timezone: str, *, allow_naive: bool = False) -> pd.Series:
    """Parse timestamps to UTC and reject undocumented naive source values."""
    ZoneInfo(timezone)
    parsed = pd.to_datetime(values, errors="coerce")
    try:
        if parsed.dt.tz is None:
            if not allow_naive:
                return pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]")
            parsed = parsed.dt.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT")
        return parsed.dt.tz_convert("UTC")
    except (AttributeError, TypeError, ValueError):
        # Mixed-offset/object input cannot establish a reliable common clock.
        return pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]")


def _parse_scalar(value: Any, timezone: str, *, allow_naive: bool = False) -> pd.Timestamp:
    ZoneInfo(timezone)
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError("invalid timestamp")
    if timestamp.tzinfo is None:
        if not allow_naive:
            raise ValueError("undocumented naive timestamp")
        timestamp = timestamp.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
    return timestamp.tz_convert("UTC")


def _as_finite(values: pd.Series) -> pd.Series | None:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.empty or not np.isfinite(numeric).all():
        return None
    return numeric.astype(float)


def _mapped_file(
    *, path_value: Any, mapping: Any, required_fields: set[str], timezone: str,
    numeric_fields: set[str], session_field: str | None = None, allow_naive: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """Read a mapped file and prove nonempty schema, clock and value evidence."""
    if not isinstance(mapping, dict) or not required_fields.issubset(mapping):
        return False, "missing_column_mapping", {}
    if not all(isinstance(mapping[key], str) and mapping[key] for key in required_fields):
        return False, "invalid_column_mapping", {}
    if len({mapping[key] for key in required_fields}) != len(required_fields):
        return False, "non_distinct_column_mapping", {}
    try:
        path = _data_path(path_value)
        if not path.exists():
            return False, "missing_mapped_file", {}
        selected = list(dict.fromkeys(mapping[key] for key in required_fields))
        frame = _read_table(path, selected)
        if frame.empty or not set(selected).issubset(frame.columns):
            return False, "empty_or_invalid_mapped_file", {}
        timestamps = _parse_series(frame[mapping["timestamp"]], timezone, allow_naive=allow_naive)
        if timestamps.isna().any():
            return False, "invalid_timestamp_values", {}
        for field in numeric_fields:
            if _as_finite(frame[mapping[field]]) is None:
                return False, f"invalid_{field}_values", {}
        for field in required_fields - numeric_fields - {"timestamp"}:
            if frame[mapping[field]].isna().any() or (frame[mapping[field]].astype(str).str.len() == 0).any():
                return False, f"invalid_{field}_values", {}
        sessions: set[str] = set()
        if session_field:
            session_values = frame[mapping[session_field]]
            if session_values.isna().any():
                return False, "invalid_session_values", {}
            sessions = set(session_values.astype(str))
            if not sessions:
                return False, "missing_sessions", {}
        return True, "ok", {
            "path": path,
            "source_sha256": _file_sha256(path),
            "frame": frame,
            "timestamps": timestamps,
            "sessions": sessions,
            "mapping": mapping,
            "min_timestamp": timestamps.min(),
            "max_timestamp": timestamps.max(),
        }
    except Exception:
        return False, "unreadable_mapped_file", {}


def _market_evidence_from_records(records: dict[str, dict[str, Any]],
                                  schedule_rows: list[tuple[pd.Timestamp, pd.Timestamp, str]]) -> dict[str, Any] | None:
    parts: list[pd.DataFrame] = []
    paths: list[Path] = []
    for start, end, contract in schedule_rows:
        record = records[contract]
        frame = pd.DataFrame({
            "timestamp": record["timestamps"].to_numpy(),
            "session": record["frame"][record["mapping"]["session"]].astype(str).to_numpy(),
        })
        parts.append(frame[(frame["timestamp"] >= start) & (frame["timestamp"] < end)])
        paths.append(record["path"])
    if not parts:
        return None
    frame = pd.concat(parts, ignore_index=True)
    if frame.empty:
        return None
    return {"frame": frame, "source_sha256": _composite_source_sha256(paths)}


def _session_metrics(market: dict[str, Any], session: str) -> tuple[int, float, float]:
    frame = market["frame"]
    values = frame[frame["session"] == session]["timestamp"]
    if values.empty:
        return 0, float("inf"), float("inf")
    differences = values.diff().dropna().dt.total_seconds()
    out_of_order_rate = float((differences < 0).sum() / max(len(differences), 1))
    ordered = values.drop_duplicates().sort_values()
    missing_interval = float(ordered.diff().dropna().dt.total_seconds().max()) if len(ordered) > 1 else 0.0
    return len(values), out_of_order_rate, missing_interval


def _pairwise_offset_ms_p99(left: dict[str, Any], right: dict[str, Any], session: str) -> float:
    left_values = left["frame"].loc[left["frame"]["session"] == session, "timestamp"].drop_duplicates().sort_values()
    right_values = right["frame"].loc[right["frame"]["session"] == session, "timestamp"].drop_duplicates().sort_values()
    if left_values.empty or right_values.empty:
        return float("inf")
    aligned = pd.merge_asof(
        pd.DataFrame({"left": left_values.to_numpy()}).sort_values("left"),
        pd.DataFrame({"right": right_values.to_numpy()}).sort_values("right"),
        left_on="left", right_on="right", direction="nearest",
    )
    if aligned["right"].isna().any():
        return float("inf")
    offsets = (aligned["left"] - aligned["right"]).dt.total_seconds().abs() * 1000.0
    return float(offsets.quantile(0.99))


def _minute_bucket_count(market: dict[str, Any], session: str) -> int:
    values = market["frame"].loc[market["frame"]["session"] == session, "timestamp"]
    return len(set(values.dt.floor("min")))


def _common_minute_bucket_count(markets: list[dict[str, Any]], session: str) -> int:
    buckets = [
        set(market["frame"].loc[market["frame"]["session"] == session, "timestamp"].dt.floor("min"))
        for market in markets
    ]
    return len(set.intersection(*buckets)) if buckets else 0


def _true_book_semantics(dataset_name: str, evidence: dict[str, Any]) -> bool:
    """Reject syntactically valid but economically impossible trade/book records."""
    frame = evidence["frame"]
    mapping = evidence["mapping"]
    session = frame[mapping["session"]].astype(str)
    sequence = pd.to_numeric(frame[mapping["sequence"]], errors="coerce")
    if sequence.isna().any() or not np.isfinite(sequence).all() or (sequence <= 0).any() or (sequence % 1 != 0).any():
        return False
    sequence_frame = pd.DataFrame({"session": session, "sequence": sequence})
    if sequence_frame.duplicated(["session", "sequence"]).any() or not all(
        values.is_monotonic_increasing for _, values in sequence_frame.groupby("session", sort=False)["sequence"]
    ):
        return False
    if dataset_name == "trades":
        price = pd.to_numeric(frame[mapping["price"]], errors="coerce")
        size = pd.to_numeric(frame[mapping["size"]], errors="coerce")
        side = set(frame[mapping["aggressor_side"]].astype(str).str.lower())
        return bool((price > 0).all() and (size > 0).all() and side.issubset({"buy", "sell"}))
    if dataset_name == "quotes":
        bid = pd.to_numeric(frame[mapping["bid"]], errors="coerce")
        ask = pd.to_numeric(frame[mapping["ask"]], errors="coerce")
        bid_size = pd.to_numeric(frame[mapping["bid_size"]], errors="coerce")
        ask_size = pd.to_numeric(frame[mapping["ask_size"]], errors="coerce")
        return bool((bid > 0).all() and (ask > bid).all() and (bid_size > 0).all() and (ask_size > 0).all())
    price = pd.to_numeric(frame[mapping["price"]], errors="coerce")
    size = pd.to_numeric(frame[mapping["size"]], errors="coerce")
    level = pd.to_numeric(frame[mapping["level"]], errors="coerce")
    side = set(frame[mapping["side"]].astype(str).str.lower())
    event_type = set(frame[mapping["event_type"]].astype(str).str.lower())
    return bool(
        (price > 0).all() and (size > 0).all() and (level >= 1).all() and (level % 1 == 0).all() and
        side.issubset({"bid", "ask"}) and event_type.issubset({"add", "modify", "delete", "trade", "clear"})
    )


def _minute_calendar_evidence(entry: dict[str, Any], schedule_rows: list[tuple[pd.Timestamp, pd.Timestamp, str]],
                              records: dict[str, dict[str, Any]], timezone: str) -> bool:
    """Compare every active minute bar with an exchange/vendor calendar grid."""
    calendar_path = entry.get("minute_calendar_file")
    calendar_columns = entry.get("minute_calendar_columns")
    calendar_hash = entry.get("minute_calendar_sha256")
    calendar_version = entry.get("minute_calendar_version")
    interval_seconds = entry.get("minute_bar_interval_seconds")
    if (not isinstance(entry.get("minute_calendar_source"), str) or not entry["minute_calendar_source"] or
            not isinstance(calendar_version, str) or not calendar_version):
        return False
    try:
        interval_seconds = int(interval_seconds)
        if interval_seconds <= 0 or not isinstance(calendar_hash, str) or len(calendar_hash) != 64:
            return False
    except (TypeError, ValueError):
        return False
    ok, _, calendar = _mapped_file(
        path_value=calendar_path, mapping=calendar_columns, required_fields=MINUTE_CALENDAR_FIELDS,
        timezone=timezone, numeric_fields=set(), session_field="session",
    )
    if not ok or calendar["source_sha256"] != calendar_hash:
        return False
    expected = pd.DataFrame({
        "timestamp": calendar["timestamps"].to_numpy(),
        "session": calendar["frame"][calendar["mapping"]["session"]].astype(str).to_numpy(),
    })
    if expected.duplicated(["timestamp", "session"]).any() or expected["timestamp"].duplicated().any():
        return False
    for _, session_grid in expected.groupby("session", sort=False):
        ordered = session_grid["timestamp"].sort_values()
        if len(ordered) < 2 or not (ordered.diff().dropna().dt.total_seconds() == interval_seconds).all():
            return False
    for start, end, contract in schedule_rows:
        expected_slice = expected[(expected["timestamp"] >= start) & (expected["timestamp"] < end)]
        if expected_slice.empty:
            return False
        record = records[contract]
        actual = pd.DataFrame({
            "timestamp": record["timestamps"].to_numpy(),
            "session": record["frame"][record["mapping"]["session"]].astype(str).to_numpy(),
        })
        actual_slice = actual[(actual["timestamp"] >= start) & (actual["timestamp"] < end)]
        if actual_slice.empty or actual_slice.duplicated(["timestamp", "session"]).any():
            return False
        if set(map(tuple, actual_slice[["timestamp", "session"]].to_numpy())) != set(map(tuple, expected_slice[["timestamp", "session"]].to_numpy())):
            return False
    return True


def _coverage_matches(observed_start: pd.Timestamp, observed_end: pd.Timestamp,
                      declared_start: pd.Timestamp, declared_end: pd.Timestamp) -> bool:
    # `start` and `end` are exact, inclusive coverage bounds. The active schedule treats
    # adjacent intervals as [start, end), while retaining the boundary quote for roll audit.
    return observed_start <= declared_start and observed_end >= declared_end


def _contract_evidence_detail(entry: Any) -> dict[str, Any]:
    """Validate dated futures contracts, an unbroken active schedule, and every roll."""
    failed = {
        "contract_inventory_valid": False, "schema_valid": False, "roll_evidence_valid": False,
        "reason": "missing_symbol_manifest", "sessions": set(), "symbols": set(), "market_evidence": None,
        "active_contract_intervals": {},
    }
    if not isinstance(entry, dict) or not entry:
        return failed
    contracts = entry.get("contracts")
    schedule = entry.get("active_contract_schedule")
    fields = entry.get("fields", {}) if isinstance(entry.get("fields"), dict) else {}
    timezone = fields.get("timezone")
    timestamp_encoding = fields.get("timestamp_encoding")
    allow_naive = timestamp_encoding == "naive_local"
    max_gap = entry.get("max_roll_gap_bps")
    max_roll_offset = entry.get("max_roll_observation_offset_seconds")
    if not isinstance(contracts, list) or not contracts:
        failed["reason"] = "missing_contract_inventory"
        return failed
    if (not isinstance(schedule, list) or len(schedule) < 2 or not entry.get("roll_file") or
            not entry.get("roll_continuity_file") or not isinstance(timezone, str) or not timezone or
            timestamp_encoding not in {"iso8601_offset", "naive_local"} or max_gap is None or max_roll_offset is None):
        failed["reason"] = "missing_roll_schedule_or_continuity_contract"
        return failed
    try:
        max_gap = float(max_gap)
        max_roll_offset = float(max_roll_offset)
        if not np.isfinite(max_gap) or max_gap < 0 or not np.isfinite(max_roll_offset) or max_roll_offset < 0:
            raise ValueError("invalid thresholds")
        ZoneInfo(timezone)
    except Exception:
        failed["reason"] = "invalid_futures_time_or_roll_threshold"
        return failed

    records: dict[str, dict[str, Any]] = {}
    contract_paths: set[Path] = set()
    all_sessions: set[str] = set()
    schema_ok = True
    contract_ok = True
    for contract in contracts:
        if not isinstance(contract, dict) or not all(contract.get(key) for key in ("symbol", "path", "start", "end")):
            contract_ok = schema_ok = False
            continue
        symbol = contract["symbol"]
        if not isinstance(symbol, str) or symbol in records:
            contract_ok = schema_ok = False
            continue
        try:
            start = _parse_scalar(contract["start"], timezone)
            end = _parse_scalar(contract["end"], timezone)
            if start >= end:
                raise ValueError("nonpositive coverage interval")
        except Exception:
            contract_ok = schema_ok = False
            continue
        ok, _, evidence = _mapped_file(
            path_value=contract["path"], mapping=contract.get("columns"), required_fields=MINUTE_FIELDS,
            timezone=timezone, numeric_fields={"open", "high", "low", "close", "volume"}, session_field="session",
            allow_naive=allow_naive,
        )
        if not ok:
            contract_ok = schema_ok = False
            continue
        if evidence["path"] in contract_paths:
            contract_ok = False
            continue
        contract_paths.add(evidence["path"])
        if not _coverage_matches(evidence["min_timestamp"], evidence["max_timestamp"], start, end):
            contract_ok = False
        records[symbol] = {**evidence, "start": start, "end": end}
        all_sessions.update(evidence["sessions"])

    symbols = set(records)
    if len(records) != len(contracts):
        contract_ok = False
    schedule_rows: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    try:
        for item in schedule:
            if not isinstance(item, dict) or not all(item.get(key) for key in ("start", "end", "contract")):
                raise ValueError("missing schedule fields")
            start = _parse_scalar(item["start"], timezone)
            end = _parse_scalar(item["end"], timezone)
            contract = item["contract"]
            if not isinstance(contract, str) or start >= end:
                raise ValueError("invalid schedule interval")
            schedule_rows.append((start, end, contract))
        schedule_ok = (
            len(schedule_rows) >= 2 and
            [row[0] for row in schedule_rows] == sorted(row[0] for row in schedule_rows) and
            len({row[2] for row in schedule_rows}) == len(schedule_rows) and
            {row[2] for row in schedule_rows} == symbols
        )
        if schedule_ok:
            for index, (start, end, contract) in enumerate(schedule_rows):
                source = records[contract]
                if start < source["start"] or end > source["end"]:
                    schedule_ok = False
                if index and schedule_rows[index - 1][1] != start:
                    # Exact adjacent boundaries prevent both an undocumented interval gap and overlap.
                    schedule_ok = False
    except Exception:
        schedule_ok = False

    minute_calendar_ok = bool(
        schedule_ok and _minute_calendar_evidence(entry, schedule_rows, records, timezone)
    )

    roll_ok = False
    if contract_ok and schema_ok and schedule_ok and minute_calendar_ok:
        try:
            rolls = _read_table(_data_path(entry["roll_file"]))
            continuity = _read_table(_data_path(entry["roll_continuity_file"]))
            required_roll = {"roll_date", "old_contract", "new_contract", "adjustment"}
            required_continuity = {
                "roll_date", "old_contract", "new_contract", "old_observation_timestamp",
                "new_observation_timestamp", "old_close", "new_close", "adjusted_old_close",
                "adjusted_new_close", "adjusted_gap_bps",
            }
            if rolls.empty or continuity.empty or not required_roll.issubset(rolls.columns) or not required_continuity.issubset(continuity.columns):
                raise ValueError("missing nonempty roll evidence")
            roll_dates = _parse_series(rolls["roll_date"], timezone)
            continuity_dates = _parse_series(continuity["roll_date"], timezone)
            if roll_dates.isna().any() or continuity_dates.isna().any() or not roll_dates.is_monotonic_increasing:
                raise ValueError("invalid roll timestamps")
            numeric_roll = _as_finite(rolls["adjustment"])
            continuity_numeric = {column: _as_finite(continuity[column]) for column in (
                "old_close", "new_close", "adjusted_old_close", "adjusted_new_close", "adjusted_gap_bps"
            )}
            if numeric_roll is None or any(value is None for value in continuity_numeric.values()):
                raise ValueError("invalid roll values")
            expected = [
                (schedule_rows[index][0], schedule_rows[index - 1][2], schedule_rows[index][2])
                for index in range(1, len(schedule_rows))
            ]
            roll_keys = list(zip(roll_dates, rolls["old_contract"], rolls["new_contract"]))
            continuity_keys = list(zip(continuity_dates, continuity["old_contract"], continuity["new_contract"]))
            if Counter(roll_keys) != Counter(expected) or Counter(continuity_keys) != Counter(expected):
                raise ValueError("roll records do not match schedule transitions")
            roll_adjustments = {key: float(adjustment) for key, adjustment in zip(roll_keys, numeric_roll)}
            for row_index, key in enumerate(continuity_keys):
                roll_date, old_symbol, new_symbol = key
                old_ts = _parse_scalar(continuity.loc[row_index, "old_observation_timestamp"], timezone)
                new_ts = _parse_scalar(continuity.loc[row_index, "new_observation_timestamp"], timezone)
                if max(abs((old_ts - roll_date).total_seconds()), abs((new_ts - roll_date).total_seconds())) > max_roll_offset:
                    raise ValueError("roll price observation too far from transition")
                old_close = float(continuity_numeric["old_close"].iloc[row_index])
                new_close = float(continuity_numeric["new_close"].iloc[row_index])
                adjusted_old = float(continuity_numeric["adjusted_old_close"].iloc[row_index])
                adjusted_new = float(continuity_numeric["adjusted_new_close"].iloc[row_index])
                reported_gap = float(continuity_numeric["adjusted_gap_bps"].iloc[row_index])
                if min(old_close, new_close, adjusted_old, adjusted_new) <= 0:
                    raise ValueError("nonpositive roll price")
                if not _raw_close_matches(records[old_symbol], old_ts, old_close):
                    raise ValueError("old roll price is not in contract data")
                if not _raw_close_matches(records[new_symbol], new_ts, new_close):
                    raise ValueError("new roll price is not in contract data")
                # The manifest's additive adjustment applies to the old contract at the transition.
                if not np.isclose(adjusted_old, old_close + roll_adjustments[key], rtol=1e-9, atol=1e-9):
                    raise ValueError("roll adjustment does not reconcile")
                if not np.isclose(adjusted_new, new_close, rtol=1e-9, atol=1e-9):
                    raise ValueError("adjusted new price does not reconcile")
                calculated_gap = 10_000.0 * (adjusted_new / adjusted_old - 1.0)
                if not np.isclose(reported_gap, calculated_gap, rtol=1e-9, atol=1e-6):
                    raise ValueError("reported continuity gap does not reconcile")
                if abs(reported_gap) > max_gap:
                    raise ValueError("continuity gap exceeds threshold")
            roll_ok = True
        except Exception:
            roll_ok = False

    market_evidence = (
        _market_evidence_from_records(records, schedule_rows)
        if contract_ok and schema_ok and schedule_ok and minute_calendar_ok else None
    )
    reason = "ok" if contract_ok and schema_ok and schedule_ok and minute_calendar_ok and roll_ok else "invalid_contract_schema_coverage_schedule_or_roll"
    return {
        "contract_inventory_valid": bool(contract_ok and schedule_ok and minute_calendar_ok),
        "schema_valid": bool(schema_ok),
        "roll_evidence_valid": bool(roll_ok),
        "reason": reason,
        "sessions": set(market_evidence["frame"]["session"]) if market_evidence is not None else set(),
        "symbols": symbols,
        "active_contract_intervals": {
            contract: [(start, end)] for start, end, contract in schedule_rows
        } if schedule_ok else {},
        "market_evidence": market_evidence,
    }


def _raw_close_matches(record: dict[str, Any], timestamp: pd.Timestamp, expected_close: float) -> bool:
    close = pd.to_numeric(record["frame"][record["mapping"]["close"]], errors="coerce")
    matching = close[record["timestamps"] == timestamp]
    return bool((np.isclose(matching.astype(float), expected_close, rtol=1e-9, atol=1e-9)).any())


def contract_evidence(entry: Any) -> tuple[bool, bool, bool, str]:
    """Backward-friendly summary used by focused tests and the availability report."""
    detail = _contract_evidence_detail(entry)
    return (
        bool(detail["contract_inventory_valid"]), bool(detail["schema_valid"]),
        bool(detail["roll_evidence_valid"]), str(detail["reason"]),
    )


def _intervals_cover(available: list[tuple[pd.Timestamp, pd.Timestamp]],
                     required: list[tuple[pd.Timestamp, pd.Timestamp]]) -> bool:
    """Verify that declared book partitions cover every active contract interval without gaps."""
    if not available:
        return False
    merged = sorted(available)
    for required_start, required_end in required:
        cursor = required_start
        for start, end in merged:
            if end <= cursor or start > cursor:
                continue
            cursor = max(cursor, end)
            if cursor >= required_end:
                break
        if cursor < required_end:
            return False
    return True


def _trade_book_evidence(entry: Any, active_identifiers: set[str], identifier_key: str,
                         required_intervals: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] | None = None) -> tuple[bool, str]:
    """Require real mapped trade, quote and depth files for every required instrument."""
    if not isinstance(entry, dict) or not active_identifiers:
        return False, "missing_trade_book_contract"
    fields = entry.get("fields", {}) if isinstance(entry.get("fields"), dict) else {}
    timezone = fields.get("timezone")
    timestamp_encoding = fields.get("timestamp_encoding")
    allow_naive = timestamp_encoding == "naive_local"
    datasets = entry.get("trade_quote_depth")
    if (not isinstance(timezone, str) or not timezone or timestamp_encoding not in {"iso8601_offset", "naive_local"} or
            not isinstance(datasets, dict)):
        return False, "missing_trade_book_contract"
    for dataset_name, required_fields in TRADE_BOOK_FIELDS.items():
        entries = datasets.get(dataset_name)
        if not isinstance(entries, list) or not entries:
            return False, f"missing_{dataset_name}_files"
        identifiers: list[str] = []
        declared_intervals: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {identifier: [] for identifier in active_identifiers}
        used_paths: set[Path] = set()
        for item in entries:
            if not isinstance(item, dict) or item.get("source_clock") != "exchange_timestamp":
                return False, f"unsupported_{dataset_name}_clock"
            identifier = item.get(identifier_key)
            if not isinstance(identifier, str) or identifier not in active_identifiers:
                return False, f"invalid_{dataset_name}_instrument"
            try:
                start = _parse_scalar(item["start"], timezone)
                end = _parse_scalar(item["end"], timezone)
                if start >= end:
                    raise ValueError("invalid coverage")
            except Exception:
                return False, f"invalid_{dataset_name}_coverage"
            ok, _, evidence = _mapped_file(
                path_value=item.get("path"), mapping=item.get("columns"), required_fields=required_fields,
                timezone=timezone, numeric_fields=required_fields & {"sequence", "price", "size", "bid", "ask", "bid_size", "ask_size", "level"},
                session_field="session", allow_naive=allow_naive,
            )
            if (not ok or evidence["path"] in used_paths or
                    not _coverage_matches(evidence["min_timestamp"], evidence["max_timestamp"], start, end) or
                    not _true_book_semantics(dataset_name, evidence)):
                return False, f"invalid_{dataset_name}_file_or_schema"
            used_paths.add(evidence["path"])
            declared_intervals[identifier].append((start, end))
            identifiers.append(identifier)
        if set(identifiers) != active_identifiers:
            return False, f"incomplete_{dataset_name}_instrument_coverage"
        if required_intervals and any(
            not _intervals_cover(declared_intervals[identifier], intervals)
            for identifier, intervals in required_intervals.items()
        ):
            return False, f"incomplete_{dataset_name}_active_contract_coverage"
    return True, "ok"


def trade_book_evidence(entry: Any, active_contract_intervals: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]]) -> tuple[bool, str]:
    """Contract-level true-flow/book evidence that fully covers active futures contracts."""
    return _trade_book_evidence(entry, set(active_contract_intervals), "contract", active_contract_intervals)


def etf_trade_book_evidence(entry: Any, symbol: str,
                            required_intervals: list[tuple[pd.Timestamp, pd.Timestamp]] | None = None) -> tuple[bool, str]:
    """Actual ETF trade/quote/depth evidence required for C4 cross-market flow."""
    if not isinstance(entry, dict):
        return False, "missing_trade_book_contract"
    sync = entry.get("sync", {})
    if not isinstance(sync, dict) or not isinstance(sync.get("timezone"), str):
        return False, "missing_trade_book_contract"
    normalized = dict(entry)
    normalized["fields"] = {
        **_fields(entry), "timezone": sync["timezone"], "timestamp_encoding": sync.get("timestamp_encoding"),
    }
    intervals = {symbol: required_intervals} if required_intervals else None
    return _trade_book_evidence(normalized, {symbol}, "symbol", intervals)


def _etf_sync_detail(entry: Any, minute_exists: bool) -> dict[str, Any]:
    failed = {"passed": False, "reason": "missing_etf_sync_manifest", "sessions": set(), "audited_sessions": 0, "market_evidence": None}
    if not isinstance(entry, dict) or not entry:
        return failed
    sync = entry.get("sync")
    if not minute_exists or not isinstance(sync, dict) or not ETF_SYNC_FIELDS.issubset(sync):
        failed["reason"] = "invalid_etf_sync_contract"
        return failed
    if sync["source_clock"] not in {"exchange_timestamp", "vendor_exchange_synchronized"}:
        failed["reason"] = "unsupported_etf_source_clock"
        return failed
    if sync["timestamp_encoding"] not in {"iso8601_offset", "naive_local"}:
        failed["reason"] = "invalid_etf_timestamp_encoding"
        return failed
    if not all(isinstance(sync[key], str) and sync[key] for key in ("timezone", "dst_policy", "bar_label", "availability_semantics", "session_calendar", "timestamp_path", "timestamp_column", "session_column", "price_path", "offset_audit_file")):
        failed["reason"] = "invalid_etf_sync_contract"
        return failed
    if sync["timestamp_path"] != sync["price_path"] or not isinstance(sync["price_columns"], dict):
        failed["reason"] = "etf_timestamp_not_bound_to_research_price_path"
        return failed
    if (sync["price_columns"].get("timestamp") != sync["timestamp_column"] or
            sync["price_columns"].get("session") != sync["session_column"]):
        failed["reason"] = "etf_timestamp_not_bound_to_research_price_path"
        return failed
    try:
        thresholds = {key: float(sync[key]) for key in (
            "max_offset_ms", "max_out_of_order_rate", "max_missing_interval_seconds", "min_session_overlap_minutes"
        )}
        if any(not np.isfinite(value) or value < 0 for value in thresholds.values()):
            raise ValueError("invalid threshold")
        ok, _, evidence = _mapped_file(
            path_value=sync["price_path"], mapping=sync["price_columns"],
            required_fields={"timestamp", "close", "session"}, timezone=sync["timezone"],
            numeric_fields={"close"}, session_field="session", allow_naive=sync["timestamp_encoding"] == "naive_local",
        )
        if not ok:
            failed["reason"] = "invalid_etf_timestamp_or_offset_schema"
            return failed
        market_evidence = {
            "frame": pd.DataFrame({
                "timestamp": evidence["timestamps"].to_numpy(),
                "session": evidence["frame"][evidence["mapping"]["session"]].astype(str).to_numpy(),
            }),
            "source_sha256": evidence["source_sha256"],
        }
        reference_market: dict[str, Any] | None = None
        if sync["source_clock"] == "vendor_exchange_synchronized":
            reference_keys = {"reference_timestamp_path", "reference_timestamp_column", "reference_session_column", "reference_sha256"}
            if not reference_keys.issubset(sync) or not all(isinstance(sync[key], str) and sync[key] for key in reference_keys):
                failed["reason"] = "missing_vendor_exchange_reference"
                return failed
            reference_ok, _, reference = _mapped_file(
                path_value=sync["reference_timestamp_path"],
                mapping={"timestamp": sync["reference_timestamp_column"], "session": sync["reference_session_column"]},
                required_fields={"timestamp", "session"}, timezone=sync["timezone"], numeric_fields=set(), session_field="session",
            )
            if not reference_ok or reference["source_sha256"] != sync["reference_sha256"]:
                failed["reason"] = "invalid_vendor_exchange_reference"
                return failed
            reference_market = {
                "frame": pd.DataFrame({
                    "timestamp": reference["timestamps"].to_numpy(),
                    "session": reference["frame"][reference["mapping"]["session"]].astype(str).to_numpy(),
                }),
                "source_sha256": reference["source_sha256"],
            }
        audit = _read_table(_data_path(sync["offset_audit_file"]))
        required_audit = {
            "session", "offset_ms_p99", "out_of_order_rate", "max_missing_interval_seconds",
            "session_overlap_minutes", "source_sha256", "source_session_rows",
        }
        if sync["source_clock"] == "vendor_exchange_synchronized":
            required_audit.add("reference_sha256")
        if audit.empty or not required_audit.issubset(audit.columns) or audit["session"].isna().any() or audit["session"].duplicated().any():
            failed["reason"] = "invalid_etf_timestamp_or_offset_schema"
            return failed
        metrics = {name: _as_finite(audit[name]) for name in (
            "offset_ms_p99", "out_of_order_rate", "max_missing_interval_seconds", "session_overlap_minutes", "source_session_rows"
        )}
        if any(value is None for value in metrics.values()):
            failed["reason"] = "invalid_etf_timestamp_or_offset_schema"
            return failed
        sessions = evidence["sessions"]
        audited = set(audit["session"].astype(str))
        if not sessions.issubset(audited):
            failed.update({"reason": "etf_offset_audit_missing_used_sessions", "sessions": sessions, "audited_sessions": len(sessions & audited)})
            return failed
        if not audit["source_sha256"].eq(evidence["source_sha256"]).all():
            failed.update({"reason": "etf_offset_audit_source_hash_mismatch", "sessions": sessions, "audited_sessions": len(sessions & audited)})
            return failed
        if (reference_market is not None and not audit["reference_sha256"].eq(reference_market["source_sha256"]).all()):
            failed.update({"reason": "etf_offset_audit_reference_hash_mismatch", "sessions": sessions, "audited_sessions": len(sessions & audited)})
            return failed
        for row_index, session in enumerate(audit["session"].astype(str)):
            rows, actual_ooo, actual_missing = _session_metrics(market_evidence, session)
            expected_offset = 0.0 if reference_market is None else _pairwise_offset_ms_p99(market_evidence, reference_market, session)
            expected_overlap = (
                _minute_bucket_count(market_evidence, session)
                if reference_market is None else _common_minute_bucket_count([market_evidence, reference_market], session)
            )
            if (not np.isclose(metrics["source_session_rows"].iloc[row_index], rows, rtol=0, atol=0) or
                    not np.isclose(metrics["out_of_order_rate"].iloc[row_index], actual_ooo, rtol=0, atol=1e-12) or
                    not np.isclose(metrics["max_missing_interval_seconds"].iloc[row_index], actual_missing, rtol=0, atol=1e-9) or
                    not np.isclose(metrics["offset_ms_p99"].iloc[row_index], expected_offset, rtol=0, atol=1e-9) or
                    not np.isclose(metrics["session_overlap_minutes"].iloc[row_index], expected_overlap, rtol=0, atol=1e-9)):
                failed.update({"reason": "etf_offset_audit_not_bound_to_price_input", "sessions": sessions, "audited_sessions": len(sessions & audited)})
                return failed
        passed_rows = (
            metrics["offset_ms_p99"].abs() <= thresholds["max_offset_ms"]
        ) & (
            metrics["out_of_order_rate"] <= thresholds["max_out_of_order_rate"]
        ) & (
            metrics["max_missing_interval_seconds"] <= thresholds["max_missing_interval_seconds"]
        ) & (
            metrics["session_overlap_minutes"] >= thresholds["min_session_overlap_minutes"]
        )
        if not passed_rows.all():
            failed.update({"reason": "etf_synchronization_threshold_failed", "sessions": sessions, "audited_sessions": len(sessions & audited)})
            return failed
        return {"passed": True, "reason": "ok", "sessions": sessions, "audited_sessions": len(sessions & audited), "market_evidence": market_evidence}
    except Exception:
        failed["reason"] = "unreadable_etf_synchronization_audit"
        return failed


def etf_sync_evidence(entry: Any, minute_exists: bool) -> tuple[bool, str]:
    """Validate per-session ETF clock evidence rather than a latest-row attestation."""
    detail = _etf_sync_detail(entry, minute_exists)
    return bool(detail["passed"]), str(detail["reason"])


def combined_sync_evidence(manifest: Any, nq: dict[str, Any], qqq_sync: dict[str, Any],
                           tqqq_sync: dict[str, Any]) -> tuple[bool, str, int, int]:
    """Require a three-market, input-bound per-session synchronization audit for C2/C4."""
    nq_market = nq.get("market_evidence") if isinstance(nq, dict) else None
    qqq_market = qqq_sync.get("market_evidence") if isinstance(qqq_sync, dict) else None
    tqqq_market = tqqq_sync.get("market_evidence") if isinstance(tqqq_sync, dict) else None
    nq_sessions = set(nq_market["frame"]["session"]) if nq_market is not None else set()
    if not isinstance(manifest, dict):
        return False, "missing_three_market_sync_contract", 0, 0
    sync = manifest.get("cross_market_sync")
    if not (nq_market is not None and qqq_market is not None and tqqq_market is not None and nq_sessions and
            qqq_sync.get("passed") and tqqq_sync.get("passed") and isinstance(sync, dict)):
        return False, "missing_three_market_sync_contract", 0, 0
    required = {
        "audit_file", "max_pairwise_offset_ms", "max_out_of_order_rate",
        "max_missing_interval_seconds", "min_common_overlap_minutes", "required_markets",
    }
    if not required.issubset(sync) or sync["required_markets"] != ["NQ", "QQQ", "TQQQ"]:
        return False, "invalid_three_market_sync_contract", 0, 0
    try:
        thresholds = {key: float(sync[key]) for key in (
            "max_pairwise_offset_ms", "max_out_of_order_rate", "max_missing_interval_seconds", "min_common_overlap_minutes"
        )}
        if any(not np.isfinite(value) or value < 0 for value in thresholds.values()):
            raise ValueError("invalid threshold")
        audit = _read_table(_data_path(sync["audit_file"]))
        if audit.empty or not COMBINED_SYNC_AUDIT_FIELDS.issubset(audit.columns) or audit["session"].isna().any() or audit["session"].duplicated().any():
            return False, "invalid_three_market_sync_audit", 0, 0
        numeric_columns = {
            "nq_qqq_offset_ms_p99", "nq_tqqq_offset_ms_p99", "qqq_tqqq_offset_ms_p99",
            "common_overlap_minutes", "nq_out_of_order_rate", "qqq_out_of_order_rate",
            "tqqq_out_of_order_rate", "nq_max_missing_interval_seconds",
            "qqq_max_missing_interval_seconds", "tqqq_max_missing_interval_seconds",
            "nq_session_rows", "qqq_session_rows", "tqqq_session_rows", "common_minute_bucket_count",
        }
        metrics = {name: _as_finite(audit[name]) for name in numeric_columns}
        if any(value is None for value in metrics.values()):
            return False, "invalid_three_market_sync_audit", 0, 0
        common_sessions = nq_sessions & qqq_sync["sessions"] & tqqq_sync["sessions"]
        audit_sessions = set(audit["session"].astype(str))
        audited_count = len(common_sessions & audit_sessions)
        if not common_sessions or not common_sessions.issubset(audit_sessions):
            return False, "three_market_audit_missing_common_sessions", len(common_sessions), audited_count
        expected_hashes = {
            "nq_source_sha256": nq_market["source_sha256"],
            "qqq_source_sha256": qqq_market["source_sha256"],
            "tqqq_source_sha256": tqqq_market["source_sha256"],
        }
        if any(not audit[column].eq(expected).all() for column, expected in expected_hashes.items()):
            return False, "three_market_audit_source_hash_mismatch", len(common_sessions), audited_count
        for row_index, session in enumerate(audit["session"].astype(str)):
            nq_rows, nq_ooo, nq_missing = _session_metrics(nq_market, session)
            qqq_rows, qqq_ooo, qqq_missing = _session_metrics(qqq_market, session)
            tqqq_rows, tqqq_ooo, tqqq_missing = _session_metrics(tqqq_market, session)
            expected_numeric = {
                "nq_session_rows": nq_rows, "qqq_session_rows": qqq_rows, "tqqq_session_rows": tqqq_rows,
                "nq_out_of_order_rate": nq_ooo, "qqq_out_of_order_rate": qqq_ooo, "tqqq_out_of_order_rate": tqqq_ooo,
                "nq_max_missing_interval_seconds": nq_missing,
                "qqq_max_missing_interval_seconds": qqq_missing, "tqqq_max_missing_interval_seconds": tqqq_missing,
                "common_minute_bucket_count": _common_minute_bucket_count([nq_market, qqq_market, tqqq_market], session),
                "common_overlap_minutes": _common_minute_bucket_count([nq_market, qqq_market, tqqq_market], session),
                "nq_qqq_offset_ms_p99": _pairwise_offset_ms_p99(nq_market, qqq_market, session),
                "nq_tqqq_offset_ms_p99": _pairwise_offset_ms_p99(nq_market, tqqq_market, session),
                "qqq_tqqq_offset_ms_p99": _pairwise_offset_ms_p99(qqq_market, tqqq_market, session),
            }
            if any(not np.isclose(metrics[column].iloc[row_index], expected, rtol=0, atol=1e-9) for column, expected in expected_numeric.items()):
                return False, "three_market_audit_not_bound_to_input", len(common_sessions), audited_count
        pairwise_ok = pd.concat([
            metrics["nq_qqq_offset_ms_p99"].abs(), metrics["nq_tqqq_offset_ms_p99"].abs(), metrics["qqq_tqqq_offset_ms_p99"].abs(),
        ], axis=1).le(thresholds["max_pairwise_offset_ms"]).all(axis=1)
        out_of_order_ok = pd.concat([
            metrics["nq_out_of_order_rate"], metrics["qqq_out_of_order_rate"], metrics["tqqq_out_of_order_rate"],
        ], axis=1).le(thresholds["max_out_of_order_rate"]).all(axis=1)
        missing_ok = pd.concat([
            metrics["nq_max_missing_interval_seconds"], metrics["qqq_max_missing_interval_seconds"], metrics["tqqq_max_missing_interval_seconds"],
        ], axis=1).le(thresholds["max_missing_interval_seconds"]).all(axis=1)
        passed = pairwise_ok & out_of_order_ok & missing_ok & (metrics["common_overlap_minutes"] >= thresholds["min_common_overlap_minutes"])
        if not passed.all():
            return False, "three_market_synchronization_threshold_failed", len(common_sessions), audited_count
        return True, "ok", len(common_sessions), audited_count
    except Exception:
        return False, "unreadable_three_market_synchronization_audit", 0, 0


def _true_book_common_sessions(entry: Any, active_identifiers: set[str], identifier_key: str,
                               window_start: pd.Timestamp | None = None,
                               window_end: pd.Timestamp | None = None) -> set[str]:
    """Return sessions jointly present in validated trade, quote and depth records."""
    if not isinstance(entry, dict):
        return set()
    fields = _fields(entry)
    if not fields.get("timestamp_encoding") and isinstance(entry.get("sync"), dict):
        fields = {**fields, "timezone": entry["sync"].get("timezone"), "timestamp_encoding": entry["sync"].get("timestamp_encoding")}
    timezone = fields.get("timezone")
    encoding = fields.get("timestamp_encoding")
    datasets = entry.get("trade_quote_depth")
    if not isinstance(timezone, str) or encoding not in {"iso8601_offset", "naive_local"} or not isinstance(datasets, dict):
        return set()
    session_sets: list[set[str]] = []
    for dataset_name, required_fields in TRADE_BOOK_FIELDS.items():
        values: set[str] = set()
        for item in datasets.get(dataset_name, []):
            if not isinstance(item, dict) or item.get(identifier_key) not in active_identifiers:
                return set()
            ok, _, evidence = _mapped_file(
                path_value=item.get("path"), mapping=item.get("columns"), required_fields=required_fields,
                timezone=timezone, numeric_fields=required_fields & {"sequence", "price", "size", "bid", "ask", "bid_size", "ask_size", "level"},
                session_field="session", allow_naive=encoding == "naive_local",
            )
            if not ok:
                return set()
            sessions = evidence["frame"][evidence["mapping"]["session"]].astype(str)
            if window_start is not None and window_end is not None:
                sessions = sessions[(evidence["timestamps"] >= window_start) & (evidence["timestamps"] < window_end)]
            values.update(sessions)
        if not values:
            return set()
        session_sets.append(values)
    return set.intersection(*session_sets) if session_sets else set()


def _flow_book_window(manifest: Any, timezone: str) -> tuple[pd.Timestamp, pd.Timestamp, int] | None:
    if not isinstance(manifest, dict) or not isinstance(manifest.get("true_flow_book_window"), dict):
        return None
    window = manifest["true_flow_book_window"]
    try:
        start = _parse_scalar(window["start"], timezone)
        end = _parse_scalar(window["end"], timezone)
        sessions = int(window["min_complete_sessions"])
        if start >= end or sessions < 150:
            return None
        return start, end, sessions
    except (KeyError, TypeError, ValueError):
        return None


def _intersect_active_intervals(detail: dict[str, Any], start: pd.Timestamp,
                                end: pd.Timestamp) -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]]:
    intervals: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
    for contract, entries in detail.get("active_contract_intervals", {}).items():
        for active_start, active_end in entries:
            left, right = max(start, active_start), min(end, active_end)
            if left < right:
                intervals.setdefault(contract, []).append((left, right))
    flat = [interval for values in intervals.values() for interval in values]
    return intervals if _intervals_cover(flat, [(start, end)]) else {}


def _fields(entry: Any) -> dict[str, Any]:
    return entry.get("fields", {}) if isinstance(entry, dict) and isinstance(entry.get("fields"), dict) else {}


def main() -> None:
    manifest = json.loads(CONTRACT_MANIFEST.read_text()) if CONTRACT_MANIFEST.exists() else {}
    entries = {symbol: manifest.get(symbol, {}) if isinstance(manifest, dict) else {} for symbol in ("QQQ", "TQQQ", "NQ", "MNQ")}
    minute = {symbol: minute_summary(symbol) for symbol in entries}
    futures = {symbol: _contract_evidence_detail(entries[symbol]) for symbol in ("NQ", "MNQ")}
    etf = {symbol: _etf_sync_detail(entries[symbol], minute[symbol]["minute_exists"]) for symbol in ("QQQ", "TQQQ")}
    futures_minute = {
        symbol: bool(
            futures[symbol]["contract_inventory_valid"] and futures[symbol]["schema_valid"] and futures[symbol]["roll_evidence_valid"] and
            all(_fields(entries[symbol]).get(field) is True for field in ("contract_specific", "exchange_timestamp", "roll_metadata")) and
            bool(_fields(entries[symbol]).get("timezone"))
        )
        for symbol in futures
    }
    flow_window = _flow_book_window(manifest, _fields(entries["NQ"]).get("timezone", "UTC"))
    if flow_window is None:
        flow_start = flow_end = None
        nq_flow_intervals: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
        mnq_flow_intervals: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
        etf_flow_intervals: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        min_flow_sessions = 150
    else:
        flow_start, flow_end, min_flow_sessions = flow_window
        nq_flow_intervals = _intersect_active_intervals(futures["NQ"], flow_start, flow_end)
        mnq_flow_intervals = _intersect_active_intervals(futures["MNQ"], flow_start, flow_end)
        etf_flow_intervals = [(flow_start, flow_end)]
    futures_book = {
        "NQ": trade_book_evidence(entries["NQ"], nq_flow_intervals),
        "MNQ": trade_book_evidence(entries["MNQ"], mnq_flow_intervals),
    }
    etf_book = {symbol: etf_trade_book_evidence(entries[symbol], symbol, etf_flow_intervals) for symbol in etf}
    combined_ok, combined_reason, combined_required, combined_audited = combined_sync_evidence(
        manifest, futures["NQ"], etf["QQQ"], etf["TQQQ"],
    )
    # These are data-contract gates only. Baseline reproduction and C4 power are separate
    # research-authorization gates documented in the proposal; this script never authorizes experiments.
    c1_data_ok = futures_minute["NQ"] and etf["QQQ"]["passed"] and etf["TQQQ"]["passed"] and combined_ok
    c3_data_ok = c1_data_ok
    c2_data_ok = c1_data_ok
    nq_book_sessions = _true_book_common_sessions(entries["NQ"], set(nq_flow_intervals), "contract", flow_start, flow_end)
    qqq_book_sessions = _true_book_common_sessions(entries["QQQ"], {"QQQ"}, "symbol", flow_start, flow_end)
    tqqq_book_sessions = _true_book_common_sessions(entries["TQQQ"], {"TQQQ"}, "symbol", flow_start, flow_end)
    common_flow_sessions = nq_book_sessions & qqq_book_sessions & tqqq_book_sessions
    three_market_book_ok = (
        flow_window is not None and futures_book["NQ"][0] and etf_book["QQQ"][0] and etf_book["TQQQ"][0] and
        len(common_flow_sessions) >= min_flow_sessions
    )
    three_market_book_reason = "ok" if three_market_book_ok else "missing_or_invalid_three_market_trade_book_evidence"
    c4_data_ok = c2_data_ok and three_market_book_ok

    rows: list[dict[str, Any]] = []
    for symbol in ("QQQ", "TQQQ", "NQ", "MNQ"):
        entry = entries[symbol]
        candidate = contract_like_files(symbol)
        field_values = _fields(entry)
        if symbol in futures:
            detail = futures[symbol]
            minute_gate = futures_minute[symbol]
            trade_book_ok, trade_book_reason = futures_book[symbol]
            cross_gate = c4_data_ok if symbol == "NQ" else (c4_data_ok and minute_gate and trade_book_ok)
            etf_passed = False
            etf_reason = "not_applicable"
            etf_sessions = 0
        else:
            detail = {"contract_inventory_valid": False, "schema_valid": False, "roll_evidence_valid": False, "reason": "not_applicable"}
            minute_gate = False
            trade_book_ok, trade_book_reason = etf_book[symbol]
            etf_passed = bool(etf[symbol]["passed"])
            etf_reason = str(etf[symbol]["reason"])
            etf_sessions = len(etf[symbol]["sessions"])
            cross_gate = c4_data_ok
        rows.append({
            "symbol": symbol, **minute[symbol],
            "contract_manifest_present": bool(entry),
            "provider": entry.get("provider", "") if isinstance(entry, dict) else "",
            "contract_symbol_convention": entry.get("symbol_convention", "") if isinstance(entry, dict) else "",
            "contract_specific": field_values.get("contract_specific", pd.NA),
            "exchange_timestamp": field_values.get("exchange_timestamp", pd.NA),
            "trade_price_size": field_values.get("trade_price_size", pd.NA),
            "bid_ask_mid": field_values.get("bid_ask_mid", pd.NA),
            "depth_levels": field_values.get("depth_levels", pd.NA),
            "roll_metadata": field_values.get("roll_metadata", pd.NA),
            "timezone": field_values.get("timezone", ""),
            "contract_inventory_valid": detail["contract_inventory_valid"],
            "schema_valid": detail["schema_valid"],
            "roll_evidence_valid": detail["roll_evidence_valid"],
            "futures_gate_reason": detail["reason"],
            "futures_minute_gate_passed": minute_gate,
            "trade_book_gate_passed": trade_book_ok,
            "trade_book_gate_reason": trade_book_reason,
            "nq_qqq_tqqq_true_flow_book_gate_passed": three_market_book_ok,
            "nq_qqq_tqqq_true_flow_book_gate_reason": three_market_book_reason,
            "nq_qqq_tqqq_true_flow_book_common_sessions": len(common_flow_sessions),
            "nq_qqq_tqqq_true_flow_book_min_sessions": min_flow_sessions,
            "etf_sync_gate_passed": etf_passed,
            "etf_sync_gate_reason": etf_reason,
            "etf_sync_sessions": etf_sessions,
            "nq_qqq_tqqq_sync_gate_passed": combined_ok,
            "nq_qqq_tqqq_sync_gate_reason": combined_reason,
            "nq_qqq_tqqq_sync_sessions_required": combined_required,
            "nq_qqq_tqqq_sync_sessions_audited": combined_audited,
            "nq_qqq_tqqq_c1_data_gate_passed": c1_data_ok,
            "nq_qqq_tqqq_c3_data_gate_passed": c3_data_ok,
            "nq_qqq_tqqq_c2_data_gate_passed": c2_data_ok,
            "nq_qqq_tqqq_c4_data_gate_passed": c4_data_ok,
            "cross_market_data_gate_scope": "C4_data_only_true_flow_book_readiness",
            "contract_like_file_count": len(candidate),
            "sample_contract_like_files": "|".join(str(path.relative_to(ROOT.parent)) for path in candidate[:10]),
            "historical_ohlcv_ready": bool(minute[symbol]["minute_exists"]),
            "cross_market_data_gate_passed": cross_gate,
        })
    out = pd.DataFrame(rows)
    TAB.mkdir(parents=True, exist_ok=True)
    out.to_csv(TAB / "cross_market_data_availability.csv", index=False)
    print(out.to_string(index=False))
    if not CONTRACT_MANIFEST.exists():
        print(f"BLOCKED: missing explicit cross-market manifest {CONTRACT_MANIFEST}")


if __name__ == "__main__":
    main()
