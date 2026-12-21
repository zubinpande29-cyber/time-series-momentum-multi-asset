"""Time-series momentum (MOP-style) across asset-class ETFs with volatility scaling.
Run: python3 tsmom.py   (writes prices.csv, results.txt, two PNGs)
"""
import os, time
import numpy as np, pandas as pd, yfinance as yf
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
UNIVERSE = {"SPY": "Equity", "EFA": "Equity", "EEM": "Equity",
            "TLT": "Bond", "IEF": "Bond", "HYG": "Bond",
            "GLD": "Commodity", "DBC": "Commodity", "USO": "Commodity",
            "UUP": "Currency"}
TARGET_VOL, VOL_WIN, CAP, TC = 0.10, 60, 3.0, 0.0002   # 10% vol, 60d window, 3x cap, 2bps one-way
EVAL_START = "2008-01-01"
LOOKBACKS = {"1m": 21, "3m": 63, "6m": 126, "12m": 252}
OUT = []
def say(s=""): print(s); OUT.append(s)

# ---------- 1. data ----------
csv = os.path.join(HERE, "prices.csv")
if os.path.exists(csv):
    px = pd.read_csv(csv, index_col=0, parse_dates=True)
else:
    for attempt in range(2):
        try:
            px = yf.download(list(UNIVERSE), start="2006-01-01", auto_adjust=True, progress=False)["Close"]
            if px.dropna(how="all").shape[0] > 1000: break
        except Exception as e: print("download error", e)
        time.sleep(3)
    else: raise SystemExit("yfinance download failed twice; not fabricating data")
    px = px[list(UNIVERSE)].dropna(how="all"); px.to_csv(csv)
say("Universe first valid price dates:")
for c in px: say(f"  {c} ({UNIVERSE[c]}): {px[c].first_valid_index().date()}")
say(f"Last date: {px.index[-1].date()}, rows: {len(px)}")
ret = px.pct_change()

# ---------- 2. strategy ----------
def tsmom_weights(lb, long_only=False):
    """Weights applied from day after each month-end (signal uses data through that close)."""
    sig = np.sign(px / px.shift(lb) - 1)            # NaN until lb days of history exist
    if long_only: sig = sig.clip(lower=0)
    vol = ret.rolling(VOL_WIN).std() * np.sqrt(252)
    size = (TARGET_VOL / vol).clip(upper=CAP)
    raw = sig * size
    valid = sig.notna() & vol.notna()
    n = valid.sum(axis=1).replace(0, np.nan)
    w = raw.where(valid, 0.0).div(n, axis=0)         # equal risk: 1/N of each asset's vol-targeted position
    me = w.groupby([w.index.year, w.index.month]).tail(1).index   # month-end trading days
    w = w.loc[me].reindex(w.index).ffill().shift(1)  # hold from next day; rebalance monthly
    return w.fillna(0.0)

def run(w):
    gross = (w * ret.fillna(0)).sum(axis=1)
    cost = w.diff().abs().sum(axis=1).fillna(0) * TC
    return gross - cost, gross, cost, w.diff().abs().sum(axis=1).fillna(0)

def monthly_rebal_static(assets, wts):
    """Monthly-rebalanced fixed-weight benchmark (available assets only, renormalised)."""
    w = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    for a, x in zip(assets, wts): w[a] = x
    w = w.where(px.notna().shift(1, fill_value=False), 0.0)
    w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    me = w.groupby([w.index.year, w.index.month]).tail(1).index
    w = w.loc[me].reindex(w.index).ffill().shift(1).fillna(0)
    return run(w)[0]

def stats(r):
    r = r.dropna(); eq = (1 + r).cumprod()
    m = (1 + r).resample("ME").prod() - 1
    return dict(Ret=r.mean()*252, Vol=r.std()*np.sqrt(252), Sharpe=r.mean()/r.std()*np.sqrt(252),
                MaxDD=(eq/eq.cummax()-1).min(), Skew=m.skew())
def table(d, rng=None):
    rows = {k: stats(v if rng is None else v.loc[rng[0]:rng[1]]) for k, v in d.items()}
    df = pd.DataFrame(rows).T
    return df.assign(Ret=df.Ret.map("{:.1%}".format), Vol=df.Vol.map("{:.1%}".format),
        Sharpe=df.Sharpe.map("{:.2f}".format), MaxDD=df.MaxDD.map("{:.1%}".format), Skew=df.Skew.map("{:.2f}".format))

w12 = tsmom_weights(252)
tsm, gross, cost, turn = run(w12)
lo, _, _, turn_lo = run(tsmom_weights(252, True))
ew = monthly_rebal_static(list(UNIVERSE), [1.0]*len(UNIVERSE))
sixty = monthly_rebal_static(["SPY", "TLT"], [0.6, 0.4])
strat = pd.DataFrame({"TSMOM 12m (net)": tsm, "TSMOM 12m (gross)": gross, "Long-only 12m": lo,
                      "Equal-weight (monthly rebal)": ew, "60/40 SPY/TLT": sixty}).loc[EVAL_START:]

# ---------- 3. performance ----------
say(f"\nSettings: target vol {TARGET_VOL:.0%}, vol window {VOL_WIN}d, per-asset leverage cap {CAP}x, "
    f"cost {TC*1e4:.0f}bps one-way, monthly rebalance, eval start {EVAL_START}")
say("\n== Full sample ==\n" + table(strat).to_string())
periods = {"2008-2012": ("2008-01-01", "2012-12-31"), "2013-2019": ("2013-01-01", "2019-12-31"),
           "2020-2021": ("2020-01-01", "2021-12-31"), "2022": ("2022-01-01", "2022-12-31"),
           f"2023-latest": ("2023-01-01", "2100-01-01")}
for k, v in periods.items(): say(f"\n== {k} ==\n" + table(strat, v).to_string())
ann_turn = turn.loc[EVAL_START:].sum() / (len(turn.loc[EVAL_START:]) / 252)
say(f"\nTSMOM annual one-way turnover (sum |dw|/yr): {ann_turn:.2f}x; annual cost drag: {cost.loc[EVAL_START:].mean()*252:.2%}")
say(f"Long-only annual turnover: {turn_lo.loc[EVAL_START:].sum()/(len(turn_lo.loc[EVAL_START:])/252):.2f}x")
say(f"Avg gross exposure (sum |w|): {w12.abs().sum(axis=1).loc[EVAL_START:].mean():.2f}x; avg net: {w12.sum(axis=1).loc[EVAL_START:].mean():.2f}")

# ---------- 4. diagnostics ----------
mon = (1 + strat).resample("ME").prod() - 1
spy_m = ((1 + ret["SPY"].loc[EVAL_START:]).resample("ME").prod() - 1)
say(f"\nMonthly correlation TSMOM(net) vs SPY: {mon['TSMOM 12m (net)'].corr(spy_m):.2f}")
X = sm.add_constant(spy_m); y = mon["TSMOM 12m (net)"]
ols = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
say(f"Regression vs SPY (monthly, Newey-West 6 lags): alpha {ols.params['const']*12:.2%}/yr (t={ols.tvalues['const']:.2f}), "
    f"beta {ols.params['SPY']:.2f} (t={ols.tvalues['SPY']:.2f}), R2 {ols.rsquared:.2f}")
worst = spy_m.nsmallest(5).index
wdf = pd.DataFrame({"SPY": spy_m[worst], "TSMOM net": mon.loc[worst, "TSMOM 12m (net)"],
                    "Long-only": mon.loc[worst, "Long-only 12m"], "60/40": mon.loc[worst, "60/40 SPY/TLT"]})
say("\n5 worst SPY months:\n" + (wdf*100).round(1).astype(str).add("%").to_string())
say(f"Average TSMOM in those months: {wdf['TSMOM net'].mean():.2%}")
# tsmom crash check: worst TSMOM months
say("\n5 worst TSMOM months:\n" + (mon["TSMOM 12m (net)"].nsmallest(5)*100).round(1).astype(str).add("%").to_string())

# contribution by asset class (gross of cost, daily weight * return)
contrib_d = (w12 * ret.fillna(0)).loc[EVAL_START:]
cls = pd.Series(UNIVERSE)
by_cls = contrib_d.T.groupby(cls).sum().T
by_asset = contrib_d.sum()
say("\nContribution by asset class (sum of daily arithmetic contribution, % of capital, full sample):")
say((by_cls.sum()*100).round(1).astype(str).add("%").to_string())
say("Contribution by asset:\n" + (by_asset*100).round(1).astype(str).add("%").to_string())
say(f"Total gross contribution {by_cls.sum().sum():.1%}")

# lookback sensitivity
sens = {}
for k, lb in LOOKBACKS.items():
    r = run(tsmom_weights(lb))[0].loc[EVAL_START:]; sens[f"TSMOM {k}"] = r
sens["Combined 1/3/6/12m avg"] = pd.concat([sens[f"TSMOM {k}"] for k in LOOKBACKS], axis=1).mean(axis=1)
say("\n== Lookback sensitivity (net of costs) ==\n" + table(sens).to_string())
for k, r in sens.items():
    say(f"  {k}: monthly corr to SPY {((1+r).resample('ME').prod()-1).corr(spy_m):.2f}")

# vol-matched view (scale to 10% ex-post vol) to make return comparable
sc = TARGET_VOL / (strat["TSMOM 12m (net)"].std() * np.sqrt(252))
say(f"\nLeverage to scale TSMOM net to 10% ex-post vol: {sc:.2f}x -> ann return {strat['TSMOM 12m (net)'].mean()*252*sc:.1%} (illustrative, ignores financing)")

# ---------- 5. charts ----------
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
fig, ax = plt.subplots(figsize=(9, 5))
cols = {"TSMOM 12m (net)": "#1f4e79", "Long-only 12m": "#7fa8c9", "Equal-weight (monthly rebal)": "#c98a2b", "60/40 SPY/TLT": "#888888"}
for k, c in cols.items(): ax.plot((1 + strat[k]).cumprod(), label=k, color=c, lw=2 if "net" in k else 1.3)
ax.set_yscale("log"); ax.set_title("Growth of $1 (log scale), 2008 to latest"); ax.legend(frameon=False); ax.set_ylabel("Cumulative value")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "equity_curve.png"), dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))
cum = by_cls.cumsum() * 100
for c, col in zip(cum.columns, ["#1f4e79", "#c98a2b", "#3a7d44", "#8e5ea2"]): ax.plot(cum[c], label=c, color=col)
ax.set_title("Cumulative gross contribution by asset class (% of capital)"); ax.legend(frameon=False); ax.set_ylabel("%")
ax.axhline(0, color="k", lw=0.5); fig.tight_layout(); fig.savefig(os.path.join(HERE, "contribution.png"), dpi=150); plt.close(fig)

open(os.path.join(HERE, "results.txt"), "w").write("\n".join(OUT))
