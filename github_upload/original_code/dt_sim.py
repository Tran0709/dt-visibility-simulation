"""
Small multi-echelon supply chain simulation: baseline vs digital-twin-style visibility.

Serial chain: Retailer(0) <- Wholesaler(1) <- Distributor(2) <- Factory(3)
Order-up-to policy with moving-average forecast. The ONLY difference between
scenarios is the information each echelon uses to forecast and plan:
  baseline : each echelon forecasts from the orders it receives from downstream
  DT       : each echelon forecasts from shared end-customer demand
             (with a sync latency in weeks and multiplicative data noise),
             and optionally knows the true current lead time (disruption awareness).
"""
import json
import os
from collections import defaultdict

import numpy as np

N = 4
SHIP_L = 2          # shipping lead time between echelons (weeks)
PROD_L = 2          # factory production lead time (weeks)
ORDER_DELAY = 1     # order information delay (weeks)
MEAN_D, SD_D = 100.0, 20.0
W = 6               # forecast window (weeks)
Z = 1.28            # safety factor (~90% cycle service)
H_COST, B_COST = 0.5, 1.0   # holding / backlog cost per unit-week
T_TOTAL, WARM = 72, 20      # weeks simulated / warm-up discarded


def lead_time(t, i, disruption):
    """Lead time of shipments RECEIVED by echelon i (from echelon i+1)."""
    base = PROD_L if i == N - 1 else SHIP_L
    if disruption and i == 2 and disruption[0] <= t <= disruption[1]:
        return base + disruption[2]
    return base


def run(seed, mode="baseline", latency=0, noise=0.0, disruption=None,
        lt_aware=False, record=False):
    rng = np.random.default_rng(seed)
    demand = np.maximum(0, np.round(rng.normal(MEAN_D, SD_D, T_TOTAL)))
    nrng = np.random.default_rng(seed + 10_000_000)
    obs_noise = 1.0 + noise * nrng.standard_normal(T_TOTAL)   # one noise draw per observation

    inv = np.full(N, 150.0)
    back = np.zeros(N)
    outstanding = np.full(N, MEAN_D * (SHIP_L + ORDER_DELAY))
    outstanding[N - 1] = MEAN_D * (PROD_L + ORDER_DELAY)
    arrivals = [defaultdict(float) for _ in range(N)]
    order_in = [defaultdict(float) for _ in range(N)]
    for i in range(N):
        L = PROD_L if i == N - 1 else SHIP_L
        for k in range(L):
            arrivals[i][k] = MEAN_D
        if i >= 1:
            order_in[i][0] = MEAN_D

    seen = np.zeros((N, T_TOTAL))
    orders = np.zeros((N, T_TOTAL))
    inv_hist = np.zeros((N, T_TOTAL))
    back_hist = np.zeros((N, T_TOTAL))

    for t in range(T_TOTAL):
        for i in range(N):
            rec = arrivals[i].pop(t, 0.0)
            inv[i] += rec
            outstanding[i] -= rec
            d = demand[t] if i == 0 else order_in[i].pop(t, 0.0)
            seen[i, t] = d
            need = back[i] + d
            ship = min(inv[i], need)
            inv[i] -= ship
            back[i] = need - ship
            if i > 0:
                lt_ship = lead_time(t, i - 1, disruption)
                arrivals[i - 1][t + lt_ship] += ship

            # --- planning signal ---
            if mode == "baseline":
                hist = seen[i, max(0, t - W + 1): t + 1]
            else:
                end = t - latency
                if end < 0:
                    hist = seen[0, 0:1]
                else:
                    lo = max(0, end - W + 1)
                    hist = demand[lo:end + 1] * obs_noise[lo:end + 1]
            mu = hist.mean()
            sd = hist.std(ddof=0) if len(hist) > 1 else SD_D
            lt_est = lead_time(t, i, disruption) if (mode == "dt" and lt_aware) \
                else (PROD_L if i == N - 1 else SHIP_L)
            cover = lt_est + ORDER_DELAY + 1
            S = mu * cover + Z * sd * np.sqrt(cover)
            ip = inv[i] - back[i] + outstanding[i]
            q = max(0.0, np.round(S - ip))
            outstanding[i] += q
            orders[i, t] = q
            if i < N - 1:
                order_in[i + 1][t + ORDER_DELAY] += q
            else:
                arrivals[N - 1][t + ORDER_DELAY + PROD_L] += q
            inv_hist[i, t] = inv[i]
            back_hist[i, t] = back[i]

    m = slice(WARM, T_TOTAL)
    var_d = demand[m].var(ddof=1)
    bw = np.array([orders[i, m].var(ddof=1) / var_d for i in range(N)])
    cost = (H_COST * inv_hist[:, m].sum() + B_COST * back_hist[:, m].sum())
    res = dict(
        bw=bw,
        avg_inv=inv_hist[:, m].sum(axis=0).mean(),
        avg_back=back_hist[:, m].sum(axis=0).mean(),
        cost=cost,
        stockout_weeks=float((back_hist[0, m] > 0).mean()),
        peak_back=back_hist[:, m].sum(axis=0).max(),
    )
    if record:
        res["orders"] = orders
        res["demand"] = demand
        res["inv_total"] = inv_hist.sum(axis=0)
        res["back_total"] = back_hist.sum(axis=0)
    return res


def ci(x):
    x = np.asarray(x)
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def summarise(cfg, reps, seed0=1000, **kw):
    out = [run(seed0 + r, **kw) for r in range(reps)]
    s = {}
    for i in range(N):
        s[f"bw{i}"] = ci([o["bw"][i] for o in out])
    for k in ["avg_inv", "avg_back", "cost", "stockout_weeks", "peak_back"]:
        s[k] = ci([o[k] for o in out])
    return s


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)
    REPS = 500
    results = {}

    # Experiment 1: stationary demand, information visibility
    scen1 = {
        "Baseline (local information)": dict(mode="baseline"),
        "DT ideal (real-time, clean)": dict(mode="dt", latency=0, noise=0.0),
        "DT realistic (1-wk latency, 10% noise)": dict(mode="dt", latency=1, noise=0.10),
        "DT degraded (3-wk latency, 30% noise)": dict(mode="dt", latency=3, noise=0.30),
    }
    results["exp1"] = {k: summarise(k, REPS, **v) for k, v in scen1.items()}

    # Experiment 2: lead-time disruption (+3 wks on factory->distributor, weeks 30-37)
    dis = (30, 37, 3)
    scen2 = {
        "Baseline": dict(mode="baseline", disruption=dis),
        "DT visibility only": dict(mode="dt", latency=1, noise=0.10, disruption=dis),
        "DT visibility + disruption awareness": dict(mode="dt", latency=1, noise=0.10,
                                                     disruption=dis, lt_aware=True),
    }
    results["exp2"] = {k: summarise(k, REPS, **v) for k, v in scen2.items()}

    # Experiment 3: sensitivity grid (latency x noise)
    lats = [0, 1, 2, 3, 4]
    noises = [0.0, 0.1, 0.2, 0.3, 0.5]
    grid_bw, grid_cost = [], []
    base_cost = results["exp1"]["Baseline (local information)"]["cost"][0]
    base_bw3 = results["exp1"]["Baseline (local information)"]["bw3"][0]
    for lat in lats:
        rb, rc = [], []
        for nz in noises:
            outs = [run(5000 + r, mode="dt", latency=lat, noise=nz) for r in range(200)]
            rb.append(float(np.mean([o["bw"][3] for o in outs])))
            rc.append(float(np.mean([o["cost"] for o in outs])))
        grid_bw.append(rb)
        grid_cost.append(rc)
    # baseline on the same seeds for a fair reference
    ref = [run(5000 + r, mode="baseline") for r in range(200)]
    results["exp3"] = dict(
        lats=lats, noises=noises, grid_bw=grid_bw, grid_cost=grid_cost,
        ref_bw3=float(np.mean([o["bw"][3] for o in ref])),
        ref_cost=float(np.mean([o["cost"] for o in ref])),
    )

    # single-run trajectories for figures
    traj = {}
    traj["base"] = run(7, mode="baseline", record=True)
    traj["dt"] = run(7, mode="dt", latency=1, noise=0.10, record=True)
    for name, kw in [("d_base", dict(mode="baseline")),
                     ("d_dt", dict(mode="dt", latency=1, noise=0.10)),
                     ("d_dtaw", dict(mode="dt", latency=1, noise=0.10, lt_aware=True))]:
        traj[name] = run(7, disruption=dis, record=True, **kw)

    # average disruption trajectories over 200 reps for smoother figure
    avg = {}
    for name, kw in [("Baseline", dict(mode="baseline")),
                     ("DT visibility only", dict(mode="dt", latency=1, noise=0.10)),
                     ("DT + disruption awareness", dict(mode="dt", latency=1, noise=0.10, lt_aware=True))]:
        runs = [run(9000 + r, disruption=dis, record=True, **kw) for r in range(200)]
        avg[name] = dict(
            back=np.mean([r["back_total"] for r in runs], axis=0).tolist(),
            inv=np.mean([r["inv_total"] for r in runs], axis=0).tolist(),
        )
    results["disruption_avg"] = avg
    results["traj"] = {k: dict(orders=v["orders"].tolist(), demand=v["demand"].tolist(),
                               back=v["back_total"].tolist())
                       for k, v in traj.items()}
    results["params"] = dict(N=N, SHIP_L=SHIP_L, PROD_L=PROD_L, ORDER_DELAY=ORDER_DELAY,
                             MEAN_D=MEAN_D, SD_D=SD_D, W=W, Z=Z, H=H_COST, B=B_COST,
                             T=T_TOTAL, WARM=WARM, REPS=REPS, DIS=dis)
    with open("out/results.json", "w") as f:
        json.dump(results, f)
    print("done")
