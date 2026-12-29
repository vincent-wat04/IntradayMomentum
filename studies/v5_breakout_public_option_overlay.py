"""Express the existing phase-0 v5 breakout with two public 0DTE constructions.

The signal, noise band, s3 multiplier, exit time, and dollar risk budget all come
from the deployed v5 manifest. Nothing here replaces that signal with an opening
range. The option constructions are the public ideas discussed earlier:

- Credit spread: after an upside breakout, sell a put spread whose short strike is
  at or below our lower noise band. After a downside breakout, sell a call spread
  at or above our upper band. Wing width is 0.30% of spot rounded to $1, the QQQ
  translation of the published $15 SPX wing. Exit at the v5 exit, not at a new rule.
- ATM long: buy the nearest same-direction strike. Exit at the first of a +100%
  bid, a -50% bid, the v5 exit, or 15:30.

Both are frozen before seeing their P&L. Moomoo non-US is the account schedule;
IBKR-like fees use the same fills.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(HERE), str(HERE / "audit"), str(REPO)]
from audit.reimpl_noise import sigma_profile
from etft.intraday.bars import load_bars
from public_orb_0dte_replay import listed_strike, option_fee, wing_width

TAB = REPO / "outputs" / "tables"
ROOT = Path(os.environ["ETFT_DATA"]) / "raw" / "thetadata" / "QQQ0DTE"
CAPITAL = 500_000.0


def ny(value):
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("America/New_York") if stamp.tzinfo is None else stamp.tz_convert("America/New_York")


def noise_levels(bars, day, clock, s3):
    """Return the s3-adjusted v5 upper and lower bands at one decision clock."""
    sigma = sigma_profile(bars.c, bars.day_open)
    if day not in sigma.index or clock not in sigma.columns:
        return None
    scale = float(sigma.loc[day, clock])
    if not np.isfinite(scale) or not np.isfinite(s3) or s3 <= 0:
        return None
    high_ref = max(float(bars.day_open.loc[day]), float(bars.prev_close_adj.loc[day]))
    low_ref = min(float(bars.day_open.loc[day]), float(bars.prev_close_adj.loc[day]))
    return high_ref * (1 + scale * float(s3)), low_ref * (1 - scale * float(s3))


def load_quotes(day):
    path = ROOT / pd.Timestamp(day).strftime("%Y-%m-%d") / "quotes_1m.parquet"
    if not path.exists():
        return None
    quotes = pd.read_parquet(path, columns=["strike", "right", "timestamp", "bid", "ask"])
    quotes["timestamp"] = pd.to_datetime(quotes.timestamp)
    quotes = quotes[quotes.strike.map(listed_strike)].copy()
    return quotes.sort_values("timestamp")


def quote_asof(path, when, spread_limit):
    if path is None or path.empty:
        return None
    position = path.timestamp.searchsorted(ny(when), side="right") - 1
    if position < 0:
        return None
    row = path.iloc[int(position)]
    if ny(when) - row.timestamp > pd.Timedelta(minutes=2):
        return None
    bid, ask = float(row.bid), float(row.ask)
    if bid <= 0 or ask < bid:
        return None
    mid = (bid + ask) / 2
    if spread_limit is not None and mid > 0 and (ask - bid) / mid > spread_limit:
        return None
    return row


def contract_paths(quotes):
    return {(float(strike), right): group.reset_index(drop=True)
            for (strike, right), group in quotes.groupby(["strike", "right"], sort=False)}


def fee_pair(short_px, long_px, n, short_sell, long_sell, schedule):
    return option_fee(n, short_px, short_sell, schedule) + option_fee(n, long_px, long_sell, schedule)


def sized_credit(budget, wing, credit, short_bid, long_ask, schedule):
    contracts = int(budget // (100 * wing))
    while contracts > 0:
        fees = fee_pair(short_bid, long_ask, contracts, True, False, schedule)
        risk = contracts * 100 * (wing - credit) + fees
        if risk <= budget:
            return contracts, fees, risk
        contracts -= 1
    return 0, 0.0, np.nan


def sized_long(budget, ask, schedule):
    contracts = int(budget // (ask * 100))
    while contracts > 0:
        fees = option_fee(contracts, ask, False, schedule)
        if contracts * ask * 100 + fees <= budget:
            return contracts, fees
        contracts -= 1
    return 0, 0.0


def select_credit(paths, direction, upper, lower, wing):
    if direction > 0:
        right, candidates = "PUT", [strike for strike, side in paths if side == "PUT" and strike <= lower]
        if not candidates:
            return None
        short_strike = max(candidates)
        long_strike = short_strike - wing
    else:
        right, candidates = "CALL", [strike for strike, side in paths if side == "CALL" and strike >= upper]
        if not candidates:
            return None
        short_strike = min(candidates)
        long_strike = short_strike + wing
    if (long_strike, right) not in paths:
        return None
    return short_strike, long_strike, right


def select_atm(paths, direction, spot):
    right = "CALL" if direction > 0 else "PUT"
    strikes = [strike for strike, side in paths if side == right]
    if not strikes:
        return None
    return min(strikes, key=lambda strike: (abs(strike - spot), strike)), right


def replay(manifest, bars):
    rows = []
    for trade in manifest.itertuples(index=False):
        quotes = load_quotes(trade.day)
        levels = noise_levels(bars, pd.Timestamp(trade.day), trade.entry_decision, trade.s3_entry)
        base = dict(day=pd.Timestamp(trade.day), side=int(trade.side), entry=trade.entry_quote_time,
                    exit=trade.option_exit_time, budget=float(trade.budget_base500k))
        if quotes is None or levels is None:
            rows.append({**base, "structure": "NONE", "status": "missing_quotes_or_band"})
            continue
        upper, lower = levels
        paths = contract_paths(quotes)
        fill = ny(trade.entry_quote_time)
        deadline = ny(trade.option_exit_time)
        spot = float(trade.decision_price)
        wing = wing_width(spot, 0.003)
        credit = select_credit(paths, int(trade.side), upper, lower, wing)
        if credit is None:
            rows.append({**base, "structure": "V5_CREDIT_BAND", "status": "spread_unavailable", "wing": wing,
                         "upper": upper, "lower": lower})
        else:
            short_strike, long_strike, right = credit
            short = quote_asof(paths[(short_strike, right)], fill, 0.25)
            long = quote_asof(paths[(long_strike, right)], fill, 0.25)
            if short is None or long is None or float(short.bid) <= float(long.ask):
                rows.append({**base, "structure": "V5_CREDIT_BAND", "status": "entry_not_executable", "wing": wing})
            else:
                credit_px = float(short.bid) - float(long.ask)
                for schedule in ("moomoo_non_us", "ibkr_like"):
                    contracts, entry_fee, risk = sized_credit(base["budget"], wing, credit_px, float(short.bid), float(long.ask), schedule)
                    if contracts < 1:
                        rows.append({**base, "structure": "V5_CREDIT_BAND", "schedule": schedule, "status": "budget_too_small"})
                        continue
                    short_exit = quote_asof(paths[(short_strike, right)], deadline, None)
                    long_exit = quote_asof(paths[(long_strike, right)], deadline, None)
                    short_ask = float(short_exit.ask) if short_exit is not None else max((short_strike - spot) if right == "PUT" else (spot - short_strike), 0)
                    long_bid = float(long_exit.bid) if long_exit is not None else 0.0
                    exit_fee = option_fee(contracts, short_ask, False, schedule) + (option_fee(contracts, long_bid, True, schedule) if long_bid > 0 else 0)
                    gross = contracts * 100 * (credit_px - (short_ask - long_bid))
                    rows.append({**base, "structure": "V5_CREDIT_BAND", "schedule": schedule, "status": "traded",
                                 "contracts": contracts, "wing": wing, "short_strike": short_strike, "long_strike": long_strike,
                                 "credit": credit_px, "gross_pnl": gross, "fee": entry_fee + exit_fee,
                                 "pnl": gross - entry_fee - exit_fee, "max_risk": risk, "upper": upper, "lower": lower,
                                 "forced_exit": short_exit is None or long_exit is None})
        atm = select_atm(paths, int(trade.side), spot)
        if atm is None:
            rows.append({**base, "structure": "V5_ATM_MANAGED", "status": "atm_unavailable"})
            continue
        strike, right = atm
        entry = quote_asof(paths[(strike, right)], fill, 0.25)
        if entry is None:
            rows.append({**base, "structure": "V5_ATM_MANAGED", "status": "entry_not_executable"})
            continue
        ask = float(entry.ask)
        managed_deadline = min(deadline, ny(pd.Timestamp(trade.day).strftime("%Y-%m-%d") + " 15:30"))
        for schedule in ("moomoo_non_us", "ibkr_like"):
            contracts, entry_fee = sized_long(base["budget"], ask, schedule)
            if contracts < 1:
                rows.append({**base, "structure": "V5_ATM_MANAGED", "schedule": schedule, "status": "budget_too_small"})
                continue
            exit_bid, exit_time, reason = ask, managed_deadline, "deadline"
            cursor = fill + pd.Timedelta(minutes=1)
            while cursor <= managed_deadline:
                mark = quote_asof(paths[(strike, right)], cursor, None)
                if mark is not None:
                    bid = float(mark.bid)
                    if bid <= 0.5 * ask:
                        exit_bid, exit_time, reason = bid, cursor, "stop_50"
                        break
                    if bid >= 2 * ask:
                        exit_bid, exit_time, reason = bid, cursor, "target_100"
                        break
                    exit_bid = bid
                cursor += pd.Timedelta(minutes=1)
            exit_fee = option_fee(contracts, exit_bid, True, schedule) if exit_bid > 0 else 0.0
            gross = contracts * 100 * (exit_bid - ask)
            rows.append({**base, "structure": "V5_ATM_MANAGED", "schedule": schedule, "status": "traded",
                         "contracts": contracts, "strike": strike, "entry_ask": ask, "exit_bid": exit_bid,
                         "exit_time": exit_time, "exit_reason": reason, "gross_pnl": gross,
                         "fee": entry_fee + exit_fee, "pnl": gross - entry_fee - exit_fee})
    return pd.DataFrame(rows)


def summarize(trades):
    traded = trades[trades.status == "traded"]
    rows = []
    for (structure, schedule), group in traded.groupby(["structure", "schedule"]):
        pnl = group.pnl
        wins, losses = pnl[pnl > 0].sum(), pnl[pnl <= 0].sum()
        rows.append(dict(structure=structure, schedule=schedule, trades=len(group), days=group.day.nunique(),
                         win_rate=(pnl > 0).mean(), mean_pnl=pnl.mean(), median_pnl=pnl.median(), total_pnl=pnl.sum(),
                         profit_factor=wins / -losses if losses < 0 else np.nan,
                         mean_gross=group.gross_pnl.mean(), mean_fee=group.fee.mean(),
                         dev_mean=group.loc[group.day.dt.year <= 2022, "pnl"].mean(),
                         test_mean=group.loc[group.day.dt.year >= 2023, "pnl"].mean()))
    return pd.DataFrame(rows)


def portfolio_comparison(trades):
    """Replace the phase-0 v5 sleeve with these option P&L, using the existing accounting."""
    import review_checks as RC
    import pr2_accounting_check as AC
    import letf_posthoc as LP
    import liquidity_inverse_study as LI
    import noise_core_dd as NC
    import round3_common as C
    import sota_unified_stack as SU
    from event_calendar import FOMC_DECISION
    from quantkit.backtest.portfolio import build_v5

    environment = RC.setup()
    days, info, ordinary = environment["days"], environment["I"], environment["om"]
    bars = environment["b"]
    scale = (bars.day_close / LI.tqqq_traded_px(days) / 3).reindex(days)
    fomc = pd.Series(days.isin(pd.DatetimeIndex(FOMC_DECISION)), index=days)
    base_paths, fomc_paths = {0: environment["PHb"][0]}, {0: environment["PHf"][0]}
    long_base, short_base = SU.legs_from_PH(base_paths, days, scale)
    long_fomc, short_fomc = SU.legs_from_PH(fomc_paths, days, scale)
    long_leg = long_base.where(~fomc, long_fomc) * environment["keep"]
    short_leg = short_base.where(~fomc, short_fomc) * environment["keep"]
    columns, opens = list(bars.c.columns), bars.o.to_numpy()
    gap_long_base, gap_short_base = LP.G_series(base_paths, days, opens, columns, "15:40")
    gap_long_fomc, gap_short_fomc = LP.G_series(fomc_paths, days, opens, columns, "15:40")
    gap_long = gap_long_base.where(~fomc, gap_long_fomc) * 30
    gap_short = gap_short_base.where(~fomc, gap_short_fomc) * 30
    exit_long_base, exit_short_base = AC.exit_cost(base_paths, days)
    exit_long_fomc, exit_short_fomc = AC.exit_cost(fomc_paths, days)
    long_leg = long_leg - exit_long_base.where(~fomc, exit_long_fomc) * 30 * environment["keep"]
    short_leg = short_leg - exit_short_base.where(~fomc, exit_short_fomc) * 30 * environment["keep"]
    fitted = RC.v4(environment)
    long_scale = fitted["k"].kl.where(ordinary, 1.0).fillna(1.0)
    short_scale = fitted["k"].ks.where(ordinary, 1.0).fillna(1.0)
    sleeve = long_scale * long_leg + short_scale * short_leg + info["ov"] - (long_scale * gap_long + short_scale * gap_short) * environment["keep"]
    weights = NC.core_weights(C.load_close("yahoo/QQQ.parquet"))[0]["base"].reindex(info["bh"].index).ffill().fillna(1.0).reindex(days).fillna(1.0).to_numpy()
    combined_scale = np.maximum(long_scale, short_scale).to_numpy()
    base_port = info["leg1"] + sleeve
    v5 = build_v5(weights, sleeve.to_numpy(), info["e_vt"].fillna(0).to_numpy(), combined_scale, info["bh"].to_numpy(), base_port.to_numpy(), rho=1.5, pit_cap=True)
    underlying = v5["port"]
    core = underlying - v5["sleeve_mult"] * sleeve.to_numpy()
    start = pd.Timestamp("2022-11-16")
    rows = []
    mask = (days >= start) & ordinary.to_numpy()
    for (structure, schedule), group in trades[trades.status == "traded"].groupby(["structure", "schedule"]):
        option = group.groupby("day").pnl.sum().reindex(days)
        port = core + option.fillna(0).to_numpy() / CAPITAL
        delta, low, high = block_delta(port[mask], underlying[mask])
        rows.append(dict(structure=structure, schedule=schedule, portfolio_SR=sharpe(port[mask]), underlying_SR=sharpe(underlying[mask]),
                         delta_SR=delta, lo=low, hi=high, traded_days=int(option.notna().sum())))
    return pd.DataFrame(rows)


def sharpe(values):
    values = np.asarray(values, float)
    return values.mean() / values.std(ddof=1) * np.sqrt(252)


def block_delta(candidate, baseline, repetitions=2000, block=10):
    generator = np.random.default_rng(0)
    count = len(candidate)
    draws = []
    for _ in range(repetitions):
        starts = generator.integers(0, max(count - block + 1, 1), int(np.ceil(count / block)))
        index = (starts[:, None] + np.arange(block)[None, :]).ravel()[:count]
        index = np.clip(index, 0, count - 1)
        draws.append(sharpe(candidate[index]) - sharpe(baseline[index]))
    return sharpe(candidate) - sharpe(baseline), *np.percentile(draws, [2.5, 97.5])


def main():
    manifest = pd.read_csv(TAB / "v5_phase0_option_trade_manifest.csv", parse_dates=["day", "entry_quote_time", "option_exit_time"])
    bars = load_bars("QQQ")
    trades = replay(manifest, bars)
    summary = summarize(trades)
    print(trades.groupby(["structure", "status"]).size().to_string())
    print("\n", summary.round(4).to_string(index=False))
    TAB.mkdir(parents=True, exist_ok=True)
    trades.to_csv(TAB / "v5_breakout_public_option_overlay_trades.csv", index=False)
    summary.to_csv(TAB / "v5_breakout_public_option_overlay_summary.csv", index=False)
    comparison = portfolio_comparison(trades)
    comparison.to_csv(TAB / "v5_breakout_public_option_overlay_portfolio.csv", index=False)
    print("\n", comparison.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
