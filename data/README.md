# 数据

原始数据约 1.2GB，**不随库交付**。用环境变量指向已有目录即可：

```bash
export ETFT_DATA=/path/to/data      # 内含 raw/min1、raw/yahoo、raw/cboe ...
```

```
raw/min1/{QQQ,SPY,...}.csv      美股 1 分钟 bar，time_key = bar 结束时刻（moomoo 口径）
raw/yahoo/{QQQ,IDX_GSPC,IDX_NDX,...}.parquet   日频复权价
raw/cboe/{VIX,VXN,VVIX,COR1M,COR3M,...}.parquet
raw/squeeze_dix_gex.parquet          SqueezeMetrics DIX/GEX（每日标量）
raw/econ_cal/ec.csv                   经济日历（实际/预期/前值；UTC）
```

## 经济日历来源与复现

`raw/econ_cal/ec.csv` 来自公开 GitHub 数据集
[`hervenishim/-forex-economic-calendar`](https://github.com/hervenishim/-forex-economic-calendar)，
原文件 `economic_calendar_2015_2025.csv`（2,754 行；字段
`datetime,currency,event,impact,actual,forecast,previous,surprise`）。研究脚本使用其中的
USD CPI/core CPI、NFP、零售和 ISM。可用以下任一方式恢复：

```bash
python -c 'from quantkit.data.fetch import fetch_econ_calendar; fetch_econ_calendar()'
# 或
curl -sSL https://raw.githubusercontent.com/hervenishim/-forex-economic-calendar/main/economic_calendar_2015_2025.csv \
  -o "$ETFT_DATA/raw/econ_cal/ec.csv"
```

分钟数据不随库交付。`quantkit.data.fetch.fetch_moomoo_min1` 可从运行中的 moomoo OpenD
按标的和日期恢复；批量迁移后应核对文件行数与 MD5，避免生成 0 字节占位文件。
