"""Replay the publicly specified Option Alpha 0DTE opening-range credit spread.

The primary rules are taken from the public article, not from its undisclosed
backtest engine:
https://optionalpha.com/blog/opening-range-breakout-0dte-options-trading-strategy-explained

Primary specification, frozen before results:
- 60-minute QQQ opening range, using completed 09:31-10:30 minute bars.
- Trade only when the range is at least 0.2% of the 09:31 open.
- First breakout after the range and no later than 12:00; one trade per day.
- Upside breakout: short put spread, short strike at or below the range low.
- Downside breakout: short call spread, short strike at or above the range high.
- Wing equals 0.30% of the open rounded to the nearest dollar, minimum $1.
  This translates the article's $15 SPX wing; QQQ does not list a $15 wing
  inside the cached strike window.
- Hold to 15:50 (12:50 on a scheduled early close). No profit target or stop.
- Fill the signal on the next minute's NBBO. Entry sells the short leg at bid
  and buys the wing at ask.

The 30-minute range is the article's published comparison, not a new search.
The 1% wing is the single predeclared microstructure sensitivity: a $1 QQQ wing
can be smaller than one broker ticket. IBKR-like fees are calculated on the same
fills and are not a separate strategy.

Concretum's 0DTE option-construction rules are paywalled and are not inferred.
The 5-minute long-ATM tutorial is timed separately because its typical entry is
before this cache's 09:55 quote start.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
ROOT = Path(os.environ["ETFT_DATA"]) / "raw" / "thetadata" / "QQQ0DTE"
BARS = Path(os.environ["ETFT_DATA"]) / "raw" / "min1" / "QQQ.csv"
TAB = REPO / "outputs" / "tables"


def option_fee(n, px, sell, schedule):
    """Per-order option fee for one leg."""
    if n <= 0:
        return 0.0
    if schedule == "moomoo_non_us":
        base = max(0.65 * n, 1.99) + (0.65 + 0.30 + 0.0122 + 0.025 + 0.0003) * n
        sec = max(0.0000206 * px * 100 * n, 0.01) if sell else 0.0
        return base + sec
    if schedule == "ibkr_like":
        base = max(0.65 * n, 1.00) + 0.0375 * n
        sec = max(0.0000206 * px * 100 * n, 0.01) if sell else 0.0
        return base + sec
    raise ValueError(schedule)


def opening_range(day, end_clock):
    """Return high, low, open for completed bars from 09:31 through end_clock."""
    window = day[(day.clock >= "09:31") & (day.clock <= end_clock)]
    if window.empty or window.clock.min() > "09:35" or end_clock not in set(window.clock):
        return None
    return float(window.high.max()), float(window.low.min()), float(window.open.iloc[0])


def first_breakout(day, range_end, or_high, or_low, cutoff="12:00"):
    """First completed bar that touches a range edge after the range closes."""
    later = day[(day.clock > range_end) & (day.clock <= cutoff)]
    for row in later.itertuples(index=False):
        up = float(row.high) > or_high
        down = float(row.low) < or_low
        if up and down:
            return None, "ambiguous_bar"
        if up or down:
            return row, "up" if up else "down"
    return None, "no_breakout"


def listed_strike(strike):
    return abs(float(strike) - round(float(strike))) < 1e-6


def wing_width(day_open, fraction):
    return max(1, int(round(float(day_open) * fraction)))


def quote_book(quotes, when):
    when = pd.Timestamp(when)
    if when.tzinfo is None:
        when = when.tz_localize("America/New_York")
    book = quotes[quotes.timestamp <= when].copy()
    if book.empty:
        return book
    book = book.sort_values("timestamp").groupby(["strike", "right"], as_index=False).tail(1)
    fresh = book.timestamp >= when - pd.Timedelta(minutes=2)
    tradable = (book.bid > 0) & (book.ask >= book.bid)
    book = book[fresh & tradable].copy()
    book["mid"] = (book.bid + book.ask) / 2
    book["relative_spread"] = (book.ask - book.bid) / book.mid.replace(0, np.nan)
    return book[book.relative_spread <= 0.25]


def select_spread(book, direction, or_high, or_low, wing):
    if direction == "up":
        right = "PUT"
        eligible = book[(book.right == right) & (book.strike <= or_low) & book.strike.map(listed_strike)]
        if eligible.empty:
            return None, "short_strike_absent"
        short = eligible.sort_values("strike").iloc[-1]
        long_strike = float(short.strike) - wing
    else:
        right = "CALL"
        eligible = book[(book.right == right) & (book.strike >= or_high) & book.strike.map(listed_strike)]
        if eligible.empty:
            return None, "short_strike_absent"
        short = eligible.sort_values("strike").iloc[0]
        long_strike = float(short.strike) + wing
    long = book[(book.right == right) & np.isclose(book.strike, long_strike)]
    if long.empty:
        return None, "wing_strike_absent"
    long = long.iloc[0]
    credit = float(short.bid) - float(long.ask)
    if credit <= 0:
        return None, "nonpositive_credit"
    return (short, long, credit), "selected"


def load_quotes(day):
    path = ROOT / day.strftime("%Y-%m-%d") / "quotes_1m.parquet"
    if not path.exists():
        return None
    quotes = pd.read_parquet(path, columns=["strike", "right", "timestamp", "bid", "ask"])
    quotes["timestamp"] = pd.to_datetime(quotes.timestamp)
    return quotes


def exit_clock(day):
    return "12:50" if day.clock.max() <= "13:10" else "15:50"


def underlying_at(day, clock):
    row = day[day.clock == clock]
    if row.empty:
        row = day[day.clock <= clock]
    return None if row.empty else float(row.close.iloc[-1])


def close_spread(quotes, when, short, long, spot, direction):
    book = quote_book(quotes, when)
    short_row = book[(book.right == short.right) & np.isclose(book.strike, short.strike)]
    long_row = book[(book.right == long.right) & np.isclose(book.strike, long.strike)]
    forced = short_row.empty or long_row.empty or spot is None
    if not short_row.empty:
        short_ask = float(short_row.ask.iloc[0])
    else:
        intrinsic = max(float(short.strike) - spot, 0) if direction == "up" else max(spot - float(short.strike), 0)
        short_ask = intrinsic if spot is not None else np.nan
    long_bid = float(long_row.bid.iloc[0]) if not long_row.empty else 0.0
    return short_ask, long_bid, forced


def managed_exit_clock(day, fill_clock, short_strike, direction, final_clock, manage):
    """Hold to the close, or exit on the next minute after the short strike is touched."""
    if manage != "touch":
        return final_clock
    after = day[(day.clock >= fill_clock) & (day.clock <= final_clock)]
    for row in after.itertuples(index=False):
        hit = float(row.low) <= float(short_strike) if direction == "up" else float(row.high) >= float(short_strike)
        if not hit:
            continue
        exit_minute = pd.Timestamp(row.time_key) + pd.Timedelta(minutes=1)
        exit_clock = exit_minute.strftime("%H:%M")
        return final_clock if exit_clock > final_clock else exit_clock
    return final_clock


def replay_variant(bars, days, range_end, wing_fraction, manage="hold"):
    rows = []
    for day_value in days:
        day = bars[bars.day == day_value]
        quotes = load_quotes(pd.Timestamp(day_value))
        if day.empty or quotes is None:
            rows.append(dict(day=day_value, status="missing_data"))
            continue
        bounds = opening_range(day, range_end)
        if bounds is None:
            rows.append(dict(day=day_value, status="incomplete_opening_range"))
            continue
        or_high, or_low, day_open = bounds
        if (or_high - or_low) / day_open < 0.002:
            rows.append(dict(day=day_value, status="range_below_0.2pct"))
            continue
        signal, direction = first_breakout(day, range_end, or_high, or_low)
        if signal is None:
            rows.append(dict(day=day_value, status=direction))
            continue
        signal_time = pd.Timestamp(signal.time_key)
        fill_time = signal_time + pd.Timedelta(minutes=1)
        book = quote_book(quotes, fill_time)
        wing = wing_width(day_open, wing_fraction)
        selected, reason = select_spread(book, direction, or_high, or_low, wing)
        if selected is None:
            rows.append(dict(day=day_value, status=reason, direction=direction, signal=signal_time, wing=wing))
            continue
        short, long, credit = selected
        spot_exit_clock = managed_exit_clock(
            day, fill_time.strftime("%H:%M"), float(short.strike), direction, exit_clock(day), manage
        )
        exit_time = pd.Timestamp(f"{day_value} {spot_exit_clock}:00").tz_localize("America/New_York")
        spot = underlying_at(day, spot_exit_clock)
        short_ask, long_bid, forced = close_spread(quotes, exit_time, short, long, spot, direction)
        if not np.isfinite(short_ask):
            rows.append(dict(day=day_value, status="exit_unpriced", direction=direction))
            continue
        after = day[day.clock >= fill_time.strftime("%H:%M")]
        if direction == "up":
            touched = float(after.low.min()) <= float(short.strike)
        else:
            touched = float(after.high.max()) >= float(short.strike)
        gross = 100 * (credit - (short_ask - long_bid))
        fees = {
            "moomoo_non_us": option_fee(1, float(short.bid), True, "moomoo_non_us") + option_fee(1, float(long.ask), False, "moomoo_non_us") + option_fee(1, short_ask, False, "moomoo_non_us") + (option_fee(1, long_bid, True, "moomoo_non_us") if long_bid > 0 else 0),
            "ibkr_like": option_fee(1, float(short.bid), True, "ibkr_like") + option_fee(1, float(long.ask), False, "ibkr_like") + option_fee(1, short_ask, False, "ibkr_like") + (option_fee(1, long_bid, True, "ibkr_like") if long_bid > 0 else 0),
        }
        rows.append(dict(
            day=day_value, year=pd.Timestamp(day_value).year, status="traded", direction=direction,
            signal=signal_time, fill=fill_time, exit=exit_time, range_high=or_high, range_low=or_low,
            range_pct=(or_high - or_low) / day_open, wing=wing, short_strike=float(short.strike),
            long_strike=float(long.strike), credit=credit, gross_pnl=gross, short_strike_touched=bool(touched),
            forced_exit=bool(forced), manage=manage, moomoo_fee=fees["moomoo_non_us"], ibkr_fee=fees["ibkr_like"],
            moomoo_pnl=gross - fees["moomoo_non_us"], ibkr_pnl=gross - fees["ibkr_like"],
            max_risk=wing * 100 - 100 * credit,
        ))
    return pd.DataFrame(rows)


def cafe_timing(bars):
    """Time the public 5-minute long-premium ORB without pricing unavailable quotes."""
    rows = []
    daily = bars[bars.day >= pd.Timestamp("2022-11-16").date()]
    for day_value, day in daily.groupby("day", sort=True):
        bounds = opening_range(day, "09:35")
        if bounds is None:
            continue
        or_high, or_low, _ = bounds
        signal, direction = first_breakout(day, "09:35", or_high, or_low, cutoff="15:30")
        weekday = pd.Timestamp(day_value).day_name()
        rows.append(dict(
            day=day_value, weekday=weekday, eligible_weekday=weekday in {"Monday", "Wednesday", "Friday"},
            direction=None if signal is None else direction,
            signal=None if signal is None else pd.Timestamp(signal.time_key),
            signal_clock=None if signal is None else signal.clock,
            before_quote_cache=signal is not None and signal.clock < "09:55",
        ))
    return pd.DataFrame(rows)


def summarize(trades, label, range_end, wing_fraction):
    traded = trades[trades.status == "traded"].copy()
    rows = []
    for schedule, column in (("moomoo_non_us", "moomoo_pnl"), ("ibkr_like", "ibkr_pnl")):
        if traded.empty:
            rows.append(dict(variant=label, schedule=schedule, trades=0))
            continue
        pnl = traded[column]
        wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
        equity = pnl.cumsum()
        rows.append(dict(
            variant=label, range_end=range_end, wing_fraction=wing_fraction, schedule=schedule,
            days=len(trades), trades=len(traded), coverage=len(traded) / len(trades),
            win_rate=(pnl > 0).mean(), mean_pnl=pnl.mean(), median_pnl=pnl.median(),
            total_pnl=pnl.sum(), profit_factor=wins.sum() / -losses.sum() if losses.sum() < 0 else np.nan,
            max_drawdown=(equity - equity.cummax()).min(), mean_credit=traded.credit.mean(),
            mean_gross=traded.gross_pnl.mean(), mean_fee=traded.moomoo_fee.mean() if schedule == "moomoo_non_us" else traded.ibkr_fee.mean(),
            fee_exceeds_gross_credit=(traded.credit * 100 < (traded.moomoo_fee if schedule == "moomoo_non_us" else traded.ibkr_fee)).mean(),
            short_strike_touch_rate=traded.short_strike_touched.astype(bool).mean(),
            touched_mean_pnl=traded.loc[traded.short_strike_touched.astype(bool), column].mean(),
            untouched_mean_pnl=traded.loc[~traded.short_strike_touched.astype(bool), column].mean(),
            dev_mean=traded.loc[traded.year <= 2022, column].mean(),
            test_mean=traded.loc[traded.year >= 2023, column].mean(),
        ))
    return pd.DataFrame(rows)


def main():
    bars = pd.read_csv(BARS, parse_dates=["time_key"])
    bars["day"] = bars.time_key.dt.date
    bars["clock"] = bars.time_key.dt.strftime("%H:%M")
    days = sorted(pd.Timestamp(path.name).date() for path in ROOT.iterdir() if (path / "quotes_1m.parquet").exists())
    variants = (
        ("OA60_w030", "10:30", 0.003, "hold"),
        ("OA30_w030", "10:00", 0.003, "hold"),
        ("OA60_w100_sensitivity", "10:30", 0.010, "hold"),
        # Exploratory iteration after seeing short-strike touches dominate losses.
        ("OA60_w030_touch_exit", "10:30", 0.003, "touch"),
    )
    all_trades, summaries = [], []
    for label, range_end, fraction, manage in variants:
        trades = replay_variant(bars, days, range_end, fraction, manage)
        trades.insert(0, "variant", label)
        all_trades.append(trades)
        summaries.append(summarize(trades, label, range_end, fraction))
        print(label, trades.status.value_counts().to_string().replace("\n", " | "), flush=True)
    timing = cafe_timing(bars)
    eligible = timing[timing.eligible_weekday & timing.signal.notna()]
    print("cafe MWF signals", len(eligible), "before 09:55", eligible.before_quote_cache.mean(), flush=True)
    TAB.mkdir(parents=True, exist_ok=True)
    pd.concat(all_trades, ignore_index=True).to_csv(TAB / "public_orb_0dte_trades.csv", index=False)
    pd.concat(summaries, ignore_index=True).to_csv(TAB / "public_orb_0dte_summary.csv", index=False)
    timing.to_csv(TAB / "public_orb_cafe_timing.csv", index=False)
    print(pd.concat(summaries, ignore_index=True).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
