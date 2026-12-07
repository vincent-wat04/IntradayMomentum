"""QQQ OFI 能否预测 TQQQ 未来盘口调整 + QQQ/TQQQ 短暂均值回归相对价值
—— docs/PROPOSAL_tqqq_leadlag_exec.md §round4(预注册)。
  Q1 OFI 预测:多级整合 OFI(Cont-Kukanov-Stoikov + Cucuringu-Zhang PCA),
     同期 vs 预测;lagged QQQ OFI 对 TQQQ 未来 mid 变化的增量预测力(控住 TQQQ 自身 OFI);
     方向命中率/AUC;horizon 衰减。train/test 按日切分。
  Q2 相对价值:x_t = 100·(TQQQ 累计日内收益 − 3×QQQ 累计日内收益) bp;
     AR(1) 半衰期、振幅;阈值回归交易在真实双边价差下的净 PnL。
python3 ofi_relvalue_study.py
"""
from __future__ import annotations

import os
import sys
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quantkit.data import mdrec
from quantkit.stats import ofi as OFI

TAB = Path("../outputs/tables") if Path("../outputs/tables").exists() else Path("outputs/tables")
LEVELS = range(1, 11)
BUCKET = 1.0          # 秒
SESSION_SEC = 23400.0
DEV_FRAC_DAYS = 0.6   # 前 60% 天为 dev,后 40% 为 test(按日切,无重叠)


def _book_by_day(code):
    b = mdrec.book_snapshots(code)
    out = {}
    for d, g in b.groupby("day"):
        g = g.sort_values("ts")
        t = (g.ts - pd.Timestamp(f"{d} 09:30:00")).dt.total_seconds().to_numpy()
        out[d] = dict(t=t,
                      bp=g[[f"bp{i}" for i in LEVELS]].to_numpy(), bs=g[[f"bs{i}" for i in LEVELS]].to_numpy(),
                      ap=g[[f"ap{i}" for i in LEVELS]].to_numpy(), as_=g[[f"as{i}" for i in LEVELS]].to_numpy())
    return out


def _build_panel(bookQ, bookT):
    """每日 1s 桶:QQQ/TQQQ 整合 OFI、TQQQ/QQQ mid(对数),拼成面板(带 day 标签)。"""
    days = sorted(set(bookQ) & set(bookT))
    frames = []
    # 先在全样本上估 PCA 载荷(每资产),再逐日投影,保证载荷一致
    mlQ_all, mlT_all = [], []
    perday = {}
    for d in days:
        bq, bt = bookQ[d], bookT[d]
        mlQ = OFI.multilevel_ofi(bq); mlT = OFI.multilevel_ofi(bt)
        tQ_step, tT_step = bq["t"][1:], bt["t"][1:]
        perday[d] = (mlQ, tQ_step, bq, mlT, tT_step, bt)
        mlQ_all.append(mlQ); mlT_all.append(mlT)
    _, loadQ = OFI.integrate_pca(np.vstack(mlQ_all))
    _, loadT = OFI.integrate_pca(np.vstack(mlT_all))

    for d in days:
        mlQ, tQ_step, bq, mlT, tT_step, bt = perday[d]
        zQ = (mlQ - mlQ.mean(0)) / (mlQ.std(0) + 1e-12)
        zT = (mlT - mlT.mean(0)) / (mlT.std(0) + 1e-12)
        iofiQ = (zQ @ loadQ).reshape(-1, 1); iofiT = (zT @ loadT).reshape(-1, 1)
        eQ, sumQ = OFI.bucket_sum(tQ_step, iofiQ, BUCKET, 0, SESSION_SEC)
        eT, sumT = OFI.bucket_sum(tT_step, iofiT, BUCKET, 0, SESSION_SEC)
        # 每桶末 mid(对数):取桶内最后一条快照
        def last_mid(book):
            mid = np.log((book["bp"][:, 0] + book["ap"][:, 0]) / 2)
            idx = np.clip(np.searchsorted(eQ, book["t"], side="right") - 1, 0, len(eQ) - 1)
            out = np.full(len(eQ), np.nan)
            for i, m in zip(idx, mid):
                out[i] = m           # 后写覆盖 => 桶内最后一条
            return pd.Series(out).ffill().to_numpy()
        midT = last_mid(bt); midQ = last_mid(bq)
        n = len(eQ)
        frames.append(pd.DataFrame(dict(day=d, t=eQ,
                                        ofiQ=sumQ[:, 0], ofiT=sumT[:, 0],
                                        logmidT=midT, logmidQ=midQ)))
    P = pd.concat(frames, ignore_index=True)
    # 标准化 OFI(按资产全样本),便于系数可比
    for c in ("ofiQ", "ofiT"):
        P[c] = (P[c] - P[c].mean()) / (P[c].std() + 1e-12)
    return P, days


def q1_ofi_prediction(P, days):
    print("\n" + "=" * 100 + "\nQ1: QQQ 整合 OFI 能否预测 TQQQ 未来 mid 调整(控住 TQQQ 自身 OFI)\n" + "=" * 100)
    g = P.groupby("day", group_keys=False)
    P = P.copy()
    # 当桶与未来桶的 TQQQ mid 变化(bp)
    P["dmidT_0"] = g["logmidT"].transform(lambda s: s.diff().shift(-0) * 1e4)   # 同期(t-1->t)
    for h in (1, 2, 3, 5):
        P[f"dmidT_f{h}"] = g["logmidT"].transform(lambda s: (s.shift(-h) - s) * 1e4)  # t -> t+h
    P["dmidT_lag"] = g["logmidT"].transform(lambda s: s.diff() * 1e4)
    dev_days = days[:int(len(days) * DEV_FRAC_DAYS)]; test_days = days[int(len(days) * DEV_FRAC_DAYS):]

    def reg(frame, y, X):
        d = frame[[y] + X].replace([np.inf, -np.inf], np.nan).dropna()
        m = sm.OLS(d[y], sm.add_constant(d[X])).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
        return m

    # 同期:TQQQ mid 变化 ~ 自身 OFI (+ QQQ OFI)
    dev = P[P.day.isin(dev_days)]; test = P[P.day.isin(test_days)]
    m_own = reg(dev, "dmidT_0", ["ofiT"])
    m_both = reg(dev, "dmidT_0", ["ofiT", "ofiQ"])
    print(f"  [同期] TQQQ Δmid ~ 自身OFI: R²={m_own.rsquared:.4f};  +QQQ OFI: R²={m_both.rsquared:.4f}  "
          f"(QQQ OFI t={m_both.tvalues['ofiQ']:.1f})  => 同期增量 ΔR²={m_both.rsquared-m_own.rsquared:.4f}")

    # 预测:TQQQ 未来 Δmid ~ 自身 OFI + 滞后 TQQQ mid 变化 (+ QQQ OFI);看 QQQ OFI 的增量
    rows = []
    for h in (1, 2, 3, 5):
        y = f"dmidT_f{h}"
        base = reg(dev, y, ["ofiT", "dmidT_lag"])
        full = reg(dev, y, ["ofiT", "dmidT_lag", "ofiQ"])
        # 样本外 R²(test)用 dev 系数
        dte = test[[y, "ofiT", "dmidT_lag", "ofiQ"]].replace([np.inf, -np.inf], np.nan).dropna()
        yte = dte[y].to_numpy()
        pred_base = full.params["const"] + 0  # placeholder
        Xb = sm.add_constant(dte[["ofiT", "dmidT_lag"]]); Xf = sm.add_constant(dte[["ofiT", "dmidT_lag", "ofiQ"]])
        pb = Xb @ base.params; pf = Xf @ full.params
        r2_oos_base = 1 - ((yte - pb) ** 2).sum() / ((yte - yte.mean()) ** 2).sum()
        r2_oos_full = 1 - ((yte - pf) ** 2).sum() / ((yte - yte.mean()) ** 2).sum()
        rows.append(dict(horizon_s=h, qqq_ofi_t=full.tvalues["ofiQ"], qqq_ofi_coef_bp=full.params["ofiQ"],
                          dev_dR2=full.rsquared - base.rsquared,
                          oos_R2_base=r2_oos_base, oos_R2_full=r2_oos_full,
                          oos_dR2=r2_oos_full - r2_oos_base))
    R = pd.DataFrame(rows)
    print("  [预测] TQQQ 未来 Δmid ~ 自身OFI + 滞后Δmid (+QQQ OFI),QQQ OFI 的增量(dev HAC t,样本外 ΔR²):")
    print(R.round(5).to_string(index=False))
    # 方向命中率(h=1,test):QQQ OFI 符号 预测 TQQQ 下一桶 Δmid 符号
    dte = test[["dmidT_f1", "ofiQ"]].replace([np.inf, -np.inf], np.nan).dropna()
    dte = dte[dte.dmidT_f1 != 0]
    hit = (np.sign(dte.ofiQ) == np.sign(dte.dmidT_f1)).mean()
    print(f"  [方向] 仅用 QQQ OFI 符号预测 TQQQ 下一桶 mid 变化符号,样本外命中率={hit:.4f}(0.5=无信息)")
    R.to_csv(TAB / "ofi_q1_prediction.csv", index=False)
    return R, hit


def q2_relative_value(bookQ, bookT):
    print("\n" + "=" * 100 + "\nQ2: QQQ/TQQQ 短暂均值回归相对价值(x = TQQQ − 3×QQQ 日内累计收益,bp)\n" + "=" * 100)
    days = sorted(set(bookQ) & set(bookT))
    half_lives, stds, betas = [], [], []
    all_x = []
    for d in days:
        bq, bt = bookQ[d], bookT[d]
        grid = np.arange(0, SESSION_SEC, BUCKET)
        def mid_on_grid(book):
            mid = np.log((book["bp"][:, 0] + book["ap"][:, 0]) / 2)
            idx = np.clip(np.searchsorted(book["t"], grid, side="right") - 1, 0, len(book["t"]) - 1)
            m = mid[idx]; m[idx < 0] = np.nan
            return m
        mQ = mid_on_grid(bq); mT = mid_on_grid(bt)
        ok = np.isfinite(mQ) & np.isfinite(mT)
        if ok.sum() < 1000:
            continue
        mQ = pd.Series(mQ).ffill().to_numpy(); mT = pd.Series(mT).ffill().to_numpy()
        rQ = mQ - mQ[np.where(ok)[0][0]]; rT = mT - mT[np.where(ok)[0][0]]
        x = (rT - 3 * rQ) * 1e4   # bp
        all_x.append(x)
        stds.append(np.nanstd(x))
        # AR(1): x_{t+1} = a + phi x_t
        xt, xt1 = x[:-1], x[1:]
        m = np.isfinite(xt) & np.isfinite(xt1)
        if m.sum() > 1000:
            phi = np.polyfit(xt[m], xt1[m], 1)[0]
            if 0 < phi < 1:
                half_lives.append(-np.log(2) / np.log(phi))
            betas.append(phi)
    x_std = float(np.nanmean(stds)); hl = float(np.nanmedian(half_lives)) if half_lives else np.nan
    print(f"  相对价值错位 x 的日内标准差 ≈ {x_std:.3f} bp;AR(1) 半衰期中位 ≈ {hl:.1f} s(φ 中位 {np.nanmedian(betas):.3f})")

    # 可执行回测:在真实盘口两腿都穿价差成交,对冲腿用 3× QQQ 名义(TQQQ≈3×QQQ,delta 中性需 3×)。
    # x>0(TQQQ 贵)=> 卖 TQQQ@bid、买 3×QQQ@ask;回落后反向平。PnL 直接用成交价算,不另减成本。
    # mid 触发但成交用 bid/ask —— 这样 TQQQ 自身价差跳动制造的"假错位"无法被捕获(正是强套利应有的结果)。
    def grid_bbo(book):
        g = np.arange(0, SESSION_SEC, BUCKET)
        idx = np.searchsorted(book["t"], g, side="right") - 1
        bid = np.full(len(g), np.nan); ask = np.full(len(g), np.nan)
        ok = idx >= 0
        bid[ok] = book["bp"][idx[ok], 0]; ask[ok] = book["ap"][idx[ok], 0]
        bid = pd.Series(bid).ffill().to_numpy(); ask = pd.Series(ask).ffill().to_numpy()
        return bid, ask

    rows = []
    for k in (1.0, 2.0, 3.0, 5.0):
        pnls = []
        for d in days:
            bq, bt = bookQ[d], bookT[d]
            bidQ, askQ = grid_bbo(bq); bidT, askT = grid_bbo(bt)
            n = min(len(bidQ), len(bidT))
            midQ = np.log((bidQ[:n] + askQ[:n]) / 2); midT = np.log((bidT[:n] + askT[:n]) / 2)
            base = np.where(np.isfinite(midQ) & np.isfinite(midT))[0]
            if len(base) < 1000:
                continue
            b0 = base[0]
            x = ((midT - midT[b0]) - 3 * (midQ - midQ[b0])) * 1e4
            i = b0 + 1
            while i < n - 1:
                if np.isfinite(x[i]) and abs(x[i]) > k:
                    sgn = np.sign(x[i])   # +1: TQQQ 贵 -> 卖 TQQQ、买 QQQ
                    # 进场成交价(穿价差)
                    if sgn > 0:
                        tq_in = bidT[i]; qq_in = askQ[i]     # 卖 TQQQ@bid,买 QQQ@ask
                    else:
                        tq_in = askT[i]; qq_in = bidQ[i]     # 买 TQQQ@ask,卖 QQQ@bid
                    j = i + 1; done = False
                    while j < min(i + 120, n):
                        if not np.isfinite(x[j]):
                            j += 1; continue
                        if np.sign(x[j]) != sgn or abs(x[j]) < 0.2:
                            done = True; break
                        j += 1
                    j = min(j, n - 1)
                    # 平仓成交价(反向穿价差)
                    if sgn > 0:
                        tq_out = askT[j]; qq_out = bidQ[j]   # 买回 TQQQ@ask,卖 QQQ@bid
                    else:
                        tq_out = bidT[j]; qq_out = askQ[j]
                    # PnL(bp of TQQQ 名义):短 TQQQ 腿 + 长 3×QQQ 腿,全部用成交价
                    r_tq = (np.log(tq_out) - np.log(tq_in)) * 1e4
                    r_qq = (np.log(qq_out) - np.log(qq_in)) * 1e4
                    # sgn>0:短 TQQQ(赚 -r_tq)、长 3×QQQ(赚 3·r_qq)
                    pnl = (-sgn) * r_tq + sgn * 3 * r_qq
                    pnls.append(pnl)
                    i = j + 1
                else:
                    i += 1
        pnls = np.array(pnls)
        rng = np.random.default_rng(0)
        if len(pnls) > 10:
            boot = [np.mean(rng.choice(pnls, len(pnls), replace=True)) for _ in range(2000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
        else:
            lo = hi = np.nan
        rows.append(dict(threshold_bp=k, n_trades=len(pnls),
                          net_bp_executable=float(pnls.mean()) if len(pnls) else np.nan,
                          ci_lo=lo, ci_hi=hi))
    R = pd.DataFrame(rows)
    print("  可执行回测(两腿真实穿价差成交,3× QQQ 对冲名义;net 已含全部价差,带 bootstrap CI):")
    print(R.round(3).to_string(index=False))
    anypos = ((R["ci_lo"] > 0)).any()
    print(f"  => {'有阈值净正且 CI 下界>0' if anypos else '可执行净 PnL 非正/不显著 —— mid 上看似的回归多为 TQQQ 价差跳动,穿价差后抓不到(符合强套利先验)'}")
    R.to_csv(TAB / "ofi_q2_relative_value.csv", index=False)
    return R, x_std, hl, float("nan")


def main():
    bookQ = _book_by_day("US.QQQ"); bookT = _book_by_day("US.TQQQ")
    P, days = _build_panel(bookQ, bookT)
    print(f"面板:{len(days)} 天 × ~{len(P)//max(len(days),1)} 桶/天 = {len(P)} 行(1s 桶)")
    q1, hit = q1_ofi_prediction(P, days)
    q2, xstd, hl, rt = q2_relative_value(bookQ, bookT)

    print("\n" + "=" * 100 + "\n总结\n" + "=" * 100)
    best = q1.loc[q1["oos_dR2"].idxmax()]
    print(f"Q1 OFI 预测:QQQ OFI 对 TQQQ 未来 mid 的增量预测在 h={best['horizon_s']:.0f}s 最强,"
          f"样本外 ΔR²={best['oos_dR2']:.5f},dev HAC t={best['qqq_ofi_t']:.1f};方向命中率 {hit:.3f}")
    tradeable = (q2["ci_lo"] > 0).any()
    print(f"Q2 相对价值:错位 std≈{xstd:.2f}bp、半衰期≈{hl:.0f}s;可执行回测 => "
          f"{'有净正且显著阈值' if tradeable else '穿价差后净 PnL 非正/不显著,不可交易(假错位=TQQQ 价差跳动)'}")


if __name__ == "__main__":
    main()
