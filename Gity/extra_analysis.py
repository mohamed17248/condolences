"""
extra_analysis.py - compute layer for the new Burn Record tabs.

Fire Events, Hotspot Persistence, Season Timing, Intensity (FRP) and the
Forecast Scorecard. No Streamlit in here, so every function can be tested on
its own. Inputs are the harmonized detection frames the app already builds
(columns: latitude, longitude, acq_date, sensor, frp, frp_w, weight, year, month).
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pandas as pd

_K = 100000


# ------------------------------------------------------------------ helpers
def theil_sen(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    slopes = [(y[j] - y[i]) / (x[j] - x[i]) for i, j in combinations(range(len(x)), 2)]
    slope = float(np.median(slopes))
    return slope, float(np.median(y - slope * x))


def mann_kendall_p(y) -> float:
    """Two-sided Mann-Kendall trend test p-value (normal approximation, no tie correction)."""
    y = np.asarray(y, float)
    n = len(y)
    if n < 5:
        return float("nan")
    s = sum(np.sign(y[j] - y[i]) for i, j in combinations(range(n), 2))
    var = n * (n - 1) * (2 * n + 5) / 18.0
    z = (s - np.sign(s)) / math.sqrt(var) if s != 0 else 0.0
    return float(2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2)))))


def auto_cell(lat, lon, c0=0.05, max_cells=3000):
    """Smallest grid (c0, 2*c0, ...) with at most max_cells occupied cells."""
    c = c0
    while True:
        iy = np.floor(lat / c).astype(np.int64) + 20000
        ix = np.floor(lon / c).astype(np.int64) + 20000
        u, inv = np.unique(iy * _K + ix, return_inverse=True)
        if len(u) <= max_cells or c >= 5:
            return c, u, inv
        c *= 2


def decode_cells(u, c):
    return (u // _K - 20000 + 0.5) * c, (u % _K - 20000 + 0.5) * c


def month_ticks(start_m: int):
    """Tick positions (days from the 1st of start_m) for a season axis."""
    ref0 = pd.Timestamp(2001, start_m, 1)
    vals, txt = [], []
    for k in range(12):
        mo = (start_m - 1 + k) % 12 + 1
        yr = 2001 if mo >= start_m else 2002
        vals.append((pd.Timestamp(yr, mo, 1) - ref0).days)
        txt.append(pd.Timestamp(2001, mo, 1).strftime("%b"))
    return vals, txt


# -------------------------------------------------------------- fire events
def _components(n, a, b):
    if len(a) == 0:
        return np.arange(n)
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        g = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n))
        return connected_components(g, directed=False)[1]
    except Exception:
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i, j in zip(a.tolist(), b.tolist()):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
        return np.array([find(i) for i in range(n)])


def cluster_events(sub: pd.DataFrame, cell: float = 0.02, gap: int = 1,
                   min_det: int = 10, max_nodes: int = 900_000):
    """Link detections that fall in neighbouring grid cells on days within `gap`
    of each other into single fire events. Returns (table, stats) or (None, reason)."""
    if sub.empty:
        return None, "No detections in this area and period."
    lat = sub["latitude"].to_numpy(float)
    lon = sub["longitude"].to_numpy(float)
    d0 = sub["acq_date"].min()
    day = (sub["acq_date"] - d0).dt.days.to_numpy(np.int64)
    iy = np.floor(lat / cell).astype(np.int64) + 20000
    ix = np.floor(lon / cell).astype(np.int64) + 20000
    uniq, inv = np.unique((iy * _K + ix) * _K + day, return_inverse=True)
    n = len(uniq)
    if n > max_nodes:
        return None, ("Too many distinct detections to link at once. Draw a smaller area, "
                      "shorten the period, or choose a looser link distance.")

    idx = pd.Index(uniq)
    ar = np.arange(n)
    A, B = [], []
    for dt in range(0, gap + 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dt == 0 and (dy, dx) <= (0, 0):
                    continue
                j = idx.get_indexer(uniq + (dy * _K + dx) * _K + dt)
                m = j >= 0
                A.append(ar[m])
                B.append(j[m])
    lab = _components(n, np.concatenate(A), np.concatenate(B))

    ev = lab[inv]
    df = pd.DataFrame({
        "ev": ev, "date": sub["acq_date"].to_numpy(), "lat": lat, "lon": lon,
        "w": sub["weight"].to_numpy(float),
        "frp": sub["frp"].to_numpy(float) if "frp" in sub else 0.0,
        "frpw": sub["frp_w"].to_numpy(float) if "frp_w" in sub else 0.0,
    })
    tab = df.groupby("ev").agg(
        n=("w", "size"), w=("w", "sum"), start=("date", "min"), end=("date", "max"),
        lat=("lat", "mean"), lon=("lon", "mean"),
        lat0=("lat", "min"), lat1=("lat", "max"), lon0=("lon", "min"), lon1=("lon", "max"),
        frp_peak=("frp", "max"), frp_sum=("frpw", "sum"),
    )
    cells = (pd.DataFrame({"ev": lab, "iy": uniq // _K // _K, "ix": (uniq // _K) % _K})
             .drop_duplicates(["ev", "iy", "ix"]).groupby("ev").size())
    tab["cells"] = cells
    n_events_all = len(tab)
    tab = tab[tab["n"] >= min_det].copy()
    tab["days"] = (tab["end"] - tab["start"]).dt.days + 1
    tab["area_km2"] = tab["cells"] * (cell * 111.32) ** 2 * np.cos(np.radians(tab["lat"]))
    tab = tab.sort_values("n", ascending=False).reset_index(drop=True)
    tab.insert(0, "rank", np.arange(1, len(tab) + 1))
    stats = dict(n_events_all=int(n_events_all), n_det=int(len(sub)),
                 n_in_events=int(tab["n"].sum()) if len(tab) else 0)
    return tab, stats


# ------------------------------------------------------ hotspot persistence
PERSIST_CLASSES = [
    (0.8, "Chronic (burns in 80%+ of years)"),
    (0.5, "Recurrent (50-80% of years)"),
    (0.2, "Occasional (20-50% of years)"),
    (0.0, "Rare (under 20% of years)"),
]


def persistence(sub: pd.DataFrame, years):
    years = list(years)
    sub = sub[sub["year"].isin(years)]
    if sub.empty or len(years) < 3:
        return None
    lat = sub["latitude"].to_numpy(float)
    lon = sub["longitude"].to_numpy(float)
    cell, u, inv = auto_cell(lat, lon, 0.05, 3000)
    f = pd.DataFrame({"c": inv, "year": sub["year"].to_numpy(), "month": sub["month"].to_numpy(),
                      "w": sub["weight"].to_numpy(float)})
    yrs = f.drop_duplicates(["c", "year"]).groupby("c").size().rename("years_burned")
    mos = f.drop_duplicates(["c", "month"]).groupby("c").size().rename("months_active")
    out = f.groupby("c").agg(n=("w", "size"), w=("w", "sum")).join(yrs).join(mos)
    la, lo = decode_cells(u, cell)
    out["glat"], out["glon"] = la[out.index], lo[out.index]
    out["persistence"] = out["years_burned"] / len(years)

    def klass(p):
        for lim, name in PERSIST_CLASSES:
            if p >= lim:
                return name
        return PERSIST_CLASSES[-1][1]

    out["cls"] = out["persistence"].map(klass)
    out["year_round"] = (out["months_active"] >= 10) & (out["persistence"] >= 0.8)
    return dict(grid=out.reset_index(drop=True), cell=cell, n_years=len(years), years=years)


# ------------------------------------------------------------ season timing
def quiet_start_month(med_by_month: pd.Series) -> int:
    """Start the 'fire year' in the middle of the quietest 3-month window so a
    season that straddles New Year is not cut in two."""
    v = med_by_month.reindex(range(1, 13)).fillna(0.0).to_numpy(float)
    sums = [v[m % 12] + v[(m + 1) % 12] + v[(m + 2) % 12] for m in range(12)]
    return (int(np.argmin(sums)) + 1) % 12 + 1


def season_rows(sub: pd.DataFrame, start_m: int, min_total: float = 30.0):
    d = sub["acq_date"]
    mon, yr = d.dt.month.to_numpy(), d.dt.year.to_numpy()
    fy = np.where(mon >= start_m, yr, yr - 1)
    start_ts = pd.to_datetime(pd.DataFrame({"year": fy, "month": start_m, "day": 1}))
    off = (d.to_numpy() - start_ts.to_numpy()).astype("timedelta64[D]").astype(int).clip(0, 365)
    daily = pd.DataFrame({"fy": fy, "off": off, "w": sub["weight"].to_numpy(float)}) \
        .groupby(["fy", "off"])["w"].sum()
    lo, hi = d.min(), d.max()
    rows = []
    for y in np.unique(fy):
        s0 = pd.Timestamp(int(y), start_m, 1)
        e0 = s0 + pd.DateOffset(years=1) - pd.Timedelta(days=1)
        if lo > s0 + pd.Timedelta(days=3) or hi < e0 - pd.Timedelta(days=3):
            continue  # season not fully inside the loaded record
        arr = np.zeros(366)
        s = daily.loc[y]
        arr[s.index.to_numpy()] = s.to_numpy()
        tot = arr.sum()
        if tot < min_total:
            continue
        cum = np.cumsum(arr)
        q = lambda p: int(np.searchsorted(cum, p * tot))
        peak = int(np.argmax(np.convolve(arr, np.ones(15) / 15, mode="same")))
        st_, mid, en = q(0.10), q(0.50), q(0.90)
        label = str(int(y)) if start_m == 1 else f"{int(y)}/{str(int(y) + 1)[-2:]}"
        rows.append(dict(fire_year=int(y), label=label, start=st_, mid=mid, peak=peak, end=en,
                         length=en - st_, total=float(tot),
                         start_date=s0 + pd.Timedelta(days=st_), peak_date=s0 + pd.Timedelta(days=peak),
                         end_date=s0 + pd.Timedelta(days=en)))
    return pd.DataFrame(rows)


def season_trends(rows: pd.DataFrame):
    out = {}
    if len(rows) < 5:
        return out
    x = rows["fire_year"].to_numpy(float)
    for col in ("start", "peak", "end", "length"):
        y = rows[col].to_numpy(float)
        out[col] = dict(per_decade=theil_sen(x, y)[0] * 10, p=mann_kendall_p(y))
    return out


# ---------------------------------------------------------- intensity (FRP)
def frp_analysis(sub: pd.DataFrame, min_count: int = 30):
    f = sub[sub["frp"] > 0]
    if f.empty:
        return None
    g = f.groupby(["year", "sensor"], observed=True)["frp"]
    ann = g.agg(["median", "mean", "count"]).reset_index()
    ann = ann.merge(g.quantile(0.95).reset_index(name="p95"), on=["year", "sensor"])
    ann = ann[ann["count"] >= min_count]

    v_all = f["frp"].to_numpy(float)
    lo = max(float(v_all.min()), 0.1)
    hi = max(float(v_all.max()), lo * 1.01)
    edges = np.logspace(np.log10(lo), np.log10(hi), 41)
    hist = {str(s): np.histogram(gg["frp"].to_numpy(float), bins=edges)[0]
            for s, gg in f.groupby("sensor", observed=True)}

    srt = np.sort(v_all)[::-1]
    top1 = float(srt[:max(1, len(srt) // 100)].sum() / srt.sum())

    cell, u, inv = auto_cell(f["latitude"].to_numpy(float), f["longitude"].to_numpy(float), 0.05, 3000)
    cg = pd.DataFrame({"c": inv, "tot": f["frp_w"].to_numpy(float), "peak": v_all}) \
        .groupby("c").agg(total=("tot", "sum"), peak=("peak", "max"), n=("tot", "size"))
    la, lo_ = decode_cells(u, cell)
    cg["glat"], cg["glon"] = la[cg.index], lo_[cg.index]

    top = f.nlargest(15, "frp")[["acq_date", "latitude", "longitude", "sensor", "frp"]].copy()
    return dict(annual=ann, edges=edges, hist=hist, top1_share=top1, grid=cg.reset_index(drop=True),
                cell=cell, top=top, median=float(np.median(v_all)),
                p95=float(np.quantile(v_all, 0.95)), max=float(v_all.max()), n=int(len(v_all)))


# -------------------------------------------------------- forecast scorecard
def monthly_for_score(sub: pd.DataFrame) -> pd.Series:
    m = sub.groupby(["year", "month"])["weight"].sum().reset_index()
    m["date"] = pd.to_datetime(pd.DataFrame({"year": m["year"], "month": m["month"], "day": 1}))
    s = m.set_index("date")["weight"].sort_index()
    y = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="MS"), fill_value=0.0).astype(float)
    dmin, dmax = sub["acq_date"].min(), sub["acq_date"].max()
    if dmax < dmax + pd.offsets.MonthEnd(0) - pd.Timedelta(days=3):
        y = y.iloc[:-1]  # partial last month would read as a quiet month
    if dmin > pd.Timestamp(dmin.year, dmin.month, 1) + pd.Timedelta(days=3):
        y = y.iloc[1:]
    return y


def score_predict(history: pd.Series, steps: int):
    """The app's Forecast model (seasonal median + Theil-Sen drift) applied to `history`."""
    mon = history.index.month.to_numpy()
    seas = history.groupby(history.index.month).median().reindex(range(1, 13)).fillna(0.0)
    sm = seas.reindex(mon).to_numpy()
    x = np.arange(len(history), dtype=float)
    sl, ic = theil_sen(x, history.to_numpy() - sm)
    err = history.to_numpy() - (sm + sl * x + ic)
    lo_q, hi_q = (np.quantile(err, [0.10, 0.90]) if len(err) >= 8 else (-1.0, 1.0))
    tgt = history.index[-1] + pd.offsets.MonthBegin(steps)
    centre = max(0.0, float(seas.loc[tgt.month]) + sl * (len(history) + steps - 1) + ic)
    return tgt, centre, max(0.0, centre + float(lo_q)), max(centre, centre + float(hi_q)), float(seas.loc[tgt.month])


def scorecard_rows(y: pd.Series, steps: int = 1, n_test: int = 36, min_train: int = 24):
    n = len(y)
    n_test = min(n_test, n - min_train - steps + 1)
    if n_test < 6:
        return None
    rows = []
    for t in range(n - n_test, n):
        hist = y.iloc[:t - steps + 1]
        if len(hist) < min_train:
            continue
        tgt, pred, lo, hi, seas = score_predict(hist, steps)
        ly = y.get(tgt - pd.DateOffset(years=1), np.nan)
        rows.append(dict(month=tgt, actual=float(y.iloc[t]), model=pred, low=lo, high=hi,
                         seasonal=seas, last_year=float(ly), last_month=float(hist.iloc[-1])))
    return pd.DataFrame(rows) if rows else None


def score_metrics(rows: pd.DataFrame) -> pd.DataFrame:
    a = rows["actual"].to_numpy(float)
    out = []
    for key, name in (("model", "Forecast model"), ("seasonal", "Seasonal average only"),
                      ("last_year", "Same month last year"), ("last_month", "Last observed month")):
        p = rows[key].to_numpy(float)
        ok = np.isfinite(p)
        if ok.sum() < 3:
            continue
        e = p[ok] - a[ok]
        out.append(dict(Method=name, MAE=float(np.abs(e).mean()),
                        WAPE=float(np.abs(e).sum() / max(a[ok].sum(), 1e-9)),
                        Bias=float(e.sum() / max(a[ok].sum(), 1e-9)), n=int(ok.sum())))
    return pd.DataFrame(out)
