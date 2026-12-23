"""Run the whole v9 path on SYNTHETIC prices: raw tables -> features -> fit -> predict -> skill vs "no change".

    python demo.py        # about 10 s, needs only requirements.txt

The licensed prices and the fitted bundle are not in this repo, so this is how to see the code work. A known signal is
planted (a pushed closing auction partly reverts next morning; the first hour's move partly carries to the close), and
the models should find it. The skill printed here says the pipeline works. It says NOTHING about real KBANK / ADVANC.
"""

from __future__ import annotations

import datetime as dt
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import live  # noqa: E402
import predict as P  # noqa: E402
import v9_features as F  # noqa: E402
from modeling import fit_one  # noqa: E402

FUTURES_OR_PEERS = {"fut_post", "peer_prev"}
MORNING = [c for c in F.MORNING if c not in FUTURES_OR_PEERS]          # the deployed huber_lite features
AFTERNOON = [*MORNING, "r_morning", "jump", "r_last30", "r_last60", "vwap_gap", "range_am", "vol_am", "tick_dir", "is_kbank"]
BARS = [dt.time(10, 0), dt.time(11, 0), dt.time(11, 30), dt.time(12, 0), dt.time(12, 30), dt.time(16, 30)]
HP = {"huber": 100.0, "hgb": {"max_depth": 2, "max_iter": 28}}


def write_inputs(out: Path, days: int = 700, seed: int = 340) -> list[dt.date]:
    """The input tables live.py reads (see its docstring), filled with random walks plus the planted signal."""
    rng = np.random.default_rng(seed)
    cal = [d.date() for d in pd.bdate_range("2021-01-04", periods=days)]
    daily, bars, foreign = [], [], []
    for sym, price in (("KBANK", 140.0), ("ADVANC", 200.0)):
        push = 0.0
        for d in cal:
            start = price * np.exp(-0.6 * push + rng.normal(0, 0.003))     # yesterday's auction push reverts
            path = [start]
            for _ in BARS[1:-1]:
                path.append(path[-1] * np.exp(rng.normal(0, 0.002)))
            path.append(path[-1] * np.exp(0.6 * np.log(path[-1] / start) + rng.normal(0, 0.003)))   # morning carries on
            push = rng.normal(0, 0.006)
            price = path[-1] * np.exp(push)
            vol = rng.integers(50_000, 150_000, len(BARS))
            for t, c, v in zip(BARS, path, vol):
                bars.append((sym, f"{d}T{t}+07:00", c, c * 1.0005, c * 0.9995, c, v))
            daily.append((sym, d, start, max(*path, price), min(*path, price), price, vol.sum()))
    for name in F.FOREIGN:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, days)))
        foreign += [(name, d, c * np.exp(rng.normal(0, 0.003)), c) for d, c in zip(cal, close)]
    ohlcv = ["open", "high", "low", "close", "volume"]
    pd.DataFrame(daily, columns=["symbol", "trade_date", *ohlcv]).to_csv(out / "daily.csv", index=False)
    pd.DataFrame(bars, columns=["symbol", "bar_end", *ohlcv]).to_csv(out / "bars_1m.csv", index=False)
    pd.DataFrame(foreign, columns=["name", "date", "open", "close"]).to_csv(out / "yahoo.csv", index=False)
    return cal


def tables(inputs: Path) -> dict[str, pd.DataFrame]:
    out = {"morning": [], "afternoon": []}
    for sym in F.STOCKS:
        raw, days = live.raw_for(inputs, sym)
        for rnd, t in zip(out, F.build(raw, days)):
            out[rnd].append(t.assign(stock=sym, is_kbank=float(sym == "KBANK")))
    return {rnd: pd.concat(t) for rnd, t in out.items()}


def fit(tabs: dict, before: dt.date) -> dict:
    """Primary models only, on rows dated before `before`."""
    models = {}
    for rnd, target, kind, cols, stocks in (("morning", "y_m", "huber", MORNING, F.STOCKS),
                                            ("afternoon", "y_a", "hgb", AFTERNOON, [None])):
        for stock in stocks:
            t = tabs[rnd]
            t = t[(t.index < before) & ((t["stock"] == stock) | (stock is None))].dropna(subset=[*cols, target])
            m = fit_one(kind, t[cols].to_numpy(float), t[target].to_numpy(float), HP[kind])
            models[f"{rnd}/{P.PRIMARY[rnd]}/{stock or 'pooled'}"] = {**m, "cols": cols}
    return models


def skill(tabs: dict, start: dt.date) -> dict[str, float]:
    """% reduction in MSE against 'the price does not move', scored through predict.predict from `start` on."""
    out = {}
    for rnd, truth in (("morning", "P"), ("afternoon", "C")):
        t = tabs[rnd]
        model, base = [], []
        for d, r in t[t.index >= start].iterrows():
            anchor = {"C_prev": r["C_prev"], "D": r["D"]} if rnd == "morning" else {"P": r["P"]}
            feats = {c: r[c] for c in (MORNING if rnd == "morning" else AFTERNOON)}
            got = P.predict({"round": rnd, "symbol": r["stock"], "date": str(d), **anchor, "features": feats})
            model.append((got["prediction_raw"] - r[truth]) ** 2)
            base.append((got["anchor"] - r[truth]) ** 2)
        out[rnd] = 100 * (1 - np.mean(model) / np.mean(base))
    return out


def main() -> dict[str, float]:
    with tempfile.TemporaryDirectory() as tmp:
        cal = write_inputs(Path(tmp))
        tabs = tables(Path(tmp))
        split = cal[int(len(cal) * 0.7)]
        P._MODELS = fit(tabs, split)
        print("SYNTHETIC DATA: checks the pipeline, not the market.")
        got = skill(tabs, split)
        for rnd, s in got.items():
            print(f"  {rnd:<9} skill vs no-change on held-out days: {s:+.1f}%")
        for rnd in ("morning", "afternoon"):
            feats, anchor = live.features(Path(tmp), "KBANK", cal[-1], rnd)
            res = P.predict({"round": rnd, "symbol": "KBANK", "date": str(cal[-1]), **anchor, "features": feats})
            print(f"  {rnd:<9} live path, KBANK {cal[-1]}: predicts {res['prediction']} (no-change {res['anchor']:.2f})")
    return got


if __name__ == "__main__":
    main()
