# CROSS-MARKET DATA CONTRACT — NQ–QQQ–TQQQ

状态：**未满足**。`cross_market_data_audit.py` 在 `data/cross_market_contract_manifest.json` 缺失、文件不可读、schema 不完整、roll 不连续或时钟审计不完整时，必须保持相关 gate 为 `false`。此 contract 是接入后的验收标准，不授权下载、订阅或连接任何外部数据。

## 1. Manifest layout

未来数据接入必须提交不含凭证的 manifest。所有 `path` 都相对 `ETFT_DATA`，不能逃逸该目录。schedule、roll、calendar 和 audit 的时间都使用带 offset 的 ISO-8601 exchange timestamp。raw market files 必须显式标示 `timestamp_encoding`: `iso8601_offset`（默认可接受）或 `naive_local`（仅在 provider 明确按 manifest `timezone` 给出本地 exchange clock 时可用）；未声明的 naive timestamp 一律失败。

```json
{
  "NQ": {
    "provider": "provider-name",
    "symbol_convention": "NQ<month-code><year>",
    "fields": {
      "contract_specific": true,
      "exchange_timestamp": true,
      "trade_price_size": true,
      "bid_ask_mid": true,
      "depth_levels": true,
      "roll_metadata": true,
      "timezone": "America/Chicago",
      "timestamp_encoding": "iso8601_offset"
    },
    "contracts": [
      {
        "symbol": "NQU26",
        "path": "raw/futures/NQ/NQU26.parquet",
        "start": "2026-06-21T23:00:00-05:00",
        "end": "2026-09-14T23:00:00-05:00",
        "columns": {
          "timestamp": "exchange_ts", "open": "open", "high": "high",
          "low": "low", "close": "close", "volume": "volume", "session": "session_id"
        }
      },
      {
        "symbol": "NQZ26",
        "path": "raw/futures/NQ/NQZ26.parquet",
        "start": "2026-09-14T23:00:00-05:00",
        "end": "2026-12-18T16:00:00-06:00",
        "columns": {
          "timestamp": "exchange_ts", "open": "open", "high": "high",
          "low": "low", "close": "close", "volume": "volume", "session": "session_id"
        }
      }
    ],
    "active_contract_schedule": [
      {"start": "2026-06-21T23:00:00-05:00", "end": "2026-09-14T23:00:00-05:00", "contract": "NQU26"},
      {"start": "2026-09-14T23:00:00-05:00", "end": "2026-12-18T16:00:00-06:00", "contract": "NQZ26"}
    ],
    "roll_file": "raw/futures/NQ/rolls.csv",
    "roll_continuity_file": "raw/futures/NQ/roll_continuity_audit.csv",
    "minute_calendar_file": "raw/futures/NQ/cme_expected_minute_grid.parquet",
    "minute_calendar_columns": {"timestamp": "exchange_ts", "session": "session_id"},
    "minute_calendar_source": "CME session calendar, expanded to expected one-minute grid",
    "minute_calendar_version": "cme-session-calendar-2026.1",
    "minute_calendar_sha256": "<64-character sha256 of cme_expected_minute_grid.parquet>",
    "minute_bar_interval_seconds": 60,
    "max_roll_gap_bps": 10,
    "max_roll_observation_offset_seconds": 300
  }
}
```

MNQ 必须有独立 entry。它不能替代 NQ，也不能和 NQ order flow 混合。`start` 和 `end` 是每个 raw file 已验证可覆盖的精确边界。active schedule 按 `[start,end)` 解释，任意相邻行的 `previous.end` 必须精确等于 `next.start`：不允许 gap、overlap、乱序、重复 active contract 或缺少 inventory 中的 contract。

`minute_calendar_file` 不是每日 summary。它必须由明确的 CME/vendor session calendar 展开为每一根应出现的 one-minute timestamp，并给出相同的 canonical `session_id`。manifest 同时固定 calendar `source`、非空 `version`、`minute_bar_interval_seconds` 和文件 `sha256`。audit 核对 hash、每个 session 的 one-minute cadence、timestamp 到 session 的一对一映射，并对每一个 active schedule interval 比较 `(timestamp, session)` 集合，拒绝缺 bar、额外 bar 或重复 bar。只检查首尾 bounds 的 sidecar 不能通过。

## 2. Futures minute and roll gate

NQ/MNQ 的 minute gate 至少要求两段 contract schedule，且每份 contract 必须映射到**不同**的实际 raw path；文件非空、具有映射后的 `timestamp/open/high/low/close/volume/session`，数值字段为 finite，timestamp 可解析，实际范围覆盖声明范围。除此之外，实际每分钟 `(timestamp,session)` 必须与 `minute_calendar_file` 的完整 expected grid 完全相等；这将内部缺口与重复 bar 作为 fail-closed 错误，而不是把 bounds-only inventory 当成完整 history。

每一次 schedule transition 必须在两个非空文件中**各有且仅有一行**：

```text
rolls.csv
roll_date,old_contract,new_contract,adjustment

roll_continuity_audit.csv
roll_date,old_contract,new_contract,old_observation_timestamp,new_observation_timestamp,
old_close,new_close,adjusted_old_close,adjusted_new_close,adjusted_gap_bps
```

审计器要求 `roll_date == next_schedule.start`、old/new symbol 与 transition 完全一致，并从相应 contract raw close 中精确核对 `old_close` 和 `new_close`。两个 observation timestamp 都必须在 `max_roll_observation_offset_seconds` 内。

本 contract 的 `adjustment` 是施加于旧合约过渡价的**加性**调整：

\[
P^{adj}_{old}=P_{old}+adjustment,\qquad P^{adj}_{new}=P_{new},
\]

\[
adjusted\_gap\_bps=10{,}000\left(P^{adj}_{new}/P^{adj}_{old}-1\right).
\]

audit 会重算上述关系，并要求 `|adjusted_gap_bps| <= max_roll_gap_bps`。空 roll file、空 continuity file、重复 transition、缺 transition、未经 raw contract price 支撑的 precomputed 值，以及 10 倍类 jump 都拒绝。若 provider 使用不同的 adjustment convention，必须先修改本 contract 和审计实现，再运行研究；不能只改 manifest 声明绕过核验。

## 3. ETF per-market timestamp gate

QQQ 与 TQQQ 只要用于 cross-market price discovery、volatility transmission 或 flow，均需独立 manifest entry。现有 `raw/min1/{QQQ,TQQQ}.csv` 的来源并非未知：项目的 `quantkit.data.fetch.fetch_moomoo_min1()` 以 Moomoo OpenD `request_history_kline(..., K_1M, autype=NONE)` 写入；`time_key` 是**美东时间的 bar-end label**，例如 `10:00` 覆盖 09:59–10:00，close 后才可用。它足以记录 ETF 分钟 bar 的可用性，但不能单独证明 CME NQ 与 Nasdaq ETF 的 pairwise offset、共同 session completeness 或 tick/book 的 exchange-time alignment，故仍需本节 manifest 与逐 session audit。

```json
{
  "QQQ": {
    "provider": "provider-name",
    "sync": {
      "source_clock": "exchange_timestamp",
      "timezone": "America/New_York",
      "timestamp_encoding": "iso8601_offset",
      "dst_policy": "IANA timezone conversion",
      "bar_label": "bar-end",
      "availability_semantics": "available at bar close",
      "session_calendar": "NASDAQ regular session",
      "timestamp_path": "raw/etf/QQQ_sync.parquet",
      "timestamp_column": "exchange_ts",
      "session_column": "session_id",
      "price_path": "raw/etf/QQQ_sync.parquet",
      "price_columns": {"timestamp": "exchange_ts", "close": "close", "session": "session_id"},
      "offset_audit_file": "raw/etf/QQQ_sync_audit.csv",
      "max_offset_ms": 5,
      "max_out_of_order_rate": 0.001,
      "max_missing_interval_seconds": 60,
      "min_session_overlap_minutes": 360
    }
  }
}
```

`source_clock` 仅允许 `exchange_timestamp` 或 `vendor_exchange_synchronized`。`timestamp_path` 必须**等于** factor 实际使用的 `price_path`，且 `timestamp_column/session_column` 必须等于 `price_columns` 的 timestamp/session mapping；price file 还必须有 finite `close`。这禁止独立、小型 sidecar 用来代替研究的实际 QQQ/TQQQ minute price series。

price file 必须实际存在、非空，且每一行都有可解析 timestamp 和 session。`offset_audit_file` 必须按 session 给出唯一的一行，并以 source hash/row count 绑定实际 price input：

```text
session,offset_ms_p99,out_of_order_rate,max_missing_interval_seconds,session_overlap_minutes,
source_sha256,source_session_rows
```

当 `source_clock=exchange_timestamp` 时，audit 的 `offset_ms_p99` 必须为 0，`session_overlap_minutes` 必须等于实际 unique minute count。若为 `vendor_exchange_synchronized`，manifest 还必须提供不可变的 exchange-reference timestamp file、mapping 和 `reference_sha256`；audit 额外提供 `reference_sha256`，并由两条实际 timestamp series 重算 offset/overlap。两种模式都会从实际 price input 重算 session row count、out-of-order rate 和 missing interval。

每个 timestamp file 所使用的 session 都必须有 audit 行。任何 audit 行违反阈值都会拒绝，不能用最后一行或一个总计摘要代表完整历史。collector receive timestamp 不可作为 ETF synchronization 的 source clock。

## 4. True trade/quote/depth gate

minute OHLCV 只可能解锁 C1/C3 机制工作。C4 true flow/book 另有独立 gate；NQ、QQQ、TQQQ 都必须提供实际可读、exchange-timestamped 的 trade、quote、depth 文件，而不是 `fields` Boolean 声明。期货以每个 active contract 记录；ETF 以 `symbol: "QQQ"` 或 `symbol: "TQQQ"` 记录，且同样列出精确 `start/end` coverage。

```json
{
  "trade_quote_depth": {
    "trades": [{
      "contract": "NQU26", "path": "raw/futures/NQ/NQU26_trades.parquet",
      "start": "2026-06-21T23:00:00-05:00", "end": "2026-09-14T23:00:00-05:00",
      "source_clock": "exchange_timestamp",
      "columns": {"timestamp": "exchange_ts", "session": "session_id", "sequence": "seq", "price": "price", "size": "size", "aggressor_side": "side"}
    }],
    "quotes": [{
      "contract": "NQU26", "path": "raw/futures/NQ/NQU26_quotes.parquet",
      "start": "2026-06-21T23:00:00-05:00", "end": "2026-09-14T23:00:00-05:00",
      "source_clock": "exchange_timestamp",
      "columns": {"timestamp": "exchange_ts", "session": "session_id", "sequence": "seq", "bid": "bid", "ask": "ask", "bid_size": "bid_size", "ask_size": "ask_size"}
    }],
    "depth": [{
      "contract": "NQU26", "path": "raw/futures/NQ/NQU26_depth.parquet",
      "start": "2026-06-21T23:00:00-05:00", "end": "2026-09-14T23:00:00-05:00",
      "source_clock": "exchange_timestamp",
      "columns": {"timestamp": "exchange_ts", "session": "session_id", "sequence": "seq", "side": "side", "price": "price", "size": "size", "level": "level", "event_type": "event_type"}
    }]
  }
}
```

期货每类数据都需覆盖 schedule 的每个 active contract 的**完整 active interval**，而不是只覆盖 manifest 自己声明的短区间；同一 dataset 内不同 futures contract 也必须使用不同 actual path。ETF 每类数据都需有对应 `symbol` 的实际记录。所有文件和 mapped columns 必须实际存在、非空、timestamp 可解析且覆盖所声明区间。所有 mapping 字段必须不同。每个 session 中 `sequence` 必须为正整数、无重复且按文件顺序递增；trade 的 canonical `aggressor_side` 只能为 `buy/sell`，quote 必须 `0 < bid < ask` 且 sizes 为正，depth 的 canonical `side` 只能为 `bid/ask`、正 price/size、正整数 level，`event_type` 只能为 `add/modify/delete/trade/clear`。provider 的原始标签必须在不可变 pre-processing 过程中映射成这些 canonical 值，并记录映射。

`source_clock` 在这一 gate 中必须精确为 `exchange_timestamp`；`collector_receive_timestamp`、仅有聚合 OHLCV、共享 mapping 列、无 sequence 或畸形 quote/book 记录都失败。audit 另输出每市场 `trade_book_gate_passed` 和合并的 `nq_qqq_tqqq_true_flow_book_gate_passed`；C4 需两者均为 true。

C4 不把全历史 minute schedule 误当作 tick sample，也不能接受一段短片段。root-level manifest 必须冻结共同的 flow/book research window：

```json
{
  "true_flow_book_window": {
    "start": "2026-01-02T09:30:00-05:00",
    "end": "2026-08-07T16:00:00-04:00",
    "min_complete_sessions": 150
  }
}
```

NQ trade/quote/depth 各自必须无 gap 覆盖这个 window 中每个 active contract 的交集；QQQ/TQQQ 三类文件也必须覆盖相同 UTC window。审计器取每市场 trade、quote、depth 共同存在的 session，再取三市场交集，要求至少 `min_complete_sessions`（不低于150）。这是 C4 **data** readiness，不是 power guarantee；其后仍需 proposal 所述独立 session-level power assessment。

## 5. Combined NQ–QQQ–TQQQ synchronization gate

C2 conditional price discovery 和 C4 cross-market flow/book 还要求 root-level `cross_market_sync`。它不是 NQ 或 ETF 单市场 clock gate 的替代品。

```json
{
  "cross_market_sync": {
    "required_markets": ["NQ", "QQQ", "TQQQ"],
    "audit_file": "raw/cross_market/nq_qqq_tqqq_sync_audit.csv",
    "max_pairwise_offset_ms": 5,
    "max_out_of_order_rate": 0.001,
    "max_missing_interval_seconds": 60,
    "min_common_overlap_minutes": 360
  }
}
```

该 audit file 每个 common session 一行，字段为：

```text
session,nq_qqq_offset_ms_p99,nq_tqqq_offset_ms_p99,qqq_tqqq_offset_ms_p99,
common_overlap_minutes,nq_out_of_order_rate,qqq_out_of_order_rate,tqqq_out_of_order_rate,
nq_max_missing_interval_seconds,qqq_max_missing_interval_seconds,tqqq_max_missing_interval_seconds,
nq_source_sha256,qqq_source_sha256,tqqq_source_sha256,
nq_session_rows,qqq_session_rows,tqqq_session_rows,common_minute_bucket_count
```

审计器以 active NQ contract file 的 composite hash、QQQ price-file hash 和 TQQQ price-file hash 绑定每一 audit row。它从三份实际输入重算每个 session 的 row count、out-of-order rate、maximum missing interval、共同 **minute bucket** count、共同 overlap minute count 和 pairwise timestamp-offset p99；秒级或 tick timestamp 先 floor 至一分钟后计数，不能把300个秒级 event 写成300分钟。summary CSV 与重算值不符即失败。随后才取 NQ、QQQ、TQQQ timestamp files 的共同 session，要求 audit 覆盖其**全部**，并检查阈值。输出 `nq_qqq_tqqq_sync_gate_passed`、reason、required/audited session count。缺一 session、hash mismatch、重算不符或任一 breach 都失败。

## 6. Gate-to-research mapping

| Research layer | Required gates |
|---|---|
| C1 fair-value / error-correction、C3 minute volatility transmission | NQ futures minute/roll gate、QQQ and TQQQ per-market gates、`nq_qqq_tqqq_sync_gate_passed=true`、canonical v5 baseline gate。 |
| C2 conditional price discovery | 上述全部，且 `nq_qqq_tqqq_sync_gate_passed=true`。 |
| C4 true flow/book | 上述全部，三市场 trade/quote/depth、共同 flow window 与 `nq_qqq_tqqq_true_flow_book_gate_passed=true`，另有至少150完整同步 session 的独立 power assessment。 |
| PPP economic test | 相关 factor mechanism gate、canonical manifest 的 fresh v5 baseline gate、frozen aggregation/walk-forward protocol。 |

availability report 只输出**数据** aggregate boolean：`nq_qqq_tqqq_c1_data_gate_passed`、`nq_qqq_tqqq_c3_data_gate_passed`、`nq_qqq_tqqq_c2_data_gate_passed` 和 `nq_qqq_tqqq_c4_data_gate_passed`。C1 也要求 combined gate，因为 residual 必须同一时点；C3 以同一严格同步口径输出，避免调用方把异步 covariance 当作已验证。它们**不**包含 canonical v5 baseline、train-only mechanism validation、C4 的150完整 session或 power assessment，因而绝不授权 factor implementation/test。历史兼容列 `cross_market_data_gate_passed` 的 scope 固定为 `C4_data_only_true_flow_book_readiness`，不能被读取为研究许可。MNQ 行只有同时满足 NQ 的 C4 data gate、MNQ 自身 minute/roll gate 和 MNQ 自身 trade/book gate 时才会显示 true；MNQ 绝不替代 NQ。

当前没有 NQ/MNQ contract files、roll evidence、ETF sync contract、combined synchronization audit 或 canonical v5 manifest match。因此没有 factor implementation、aggregation test 或 PPP economic test 获得授权。
