"""
Hybrid configuration experiment (weakness #1 of MSCRA_Weakness_Review_v3):
the retailer keeps its own clean point-of-sale data (baseline forecasting)
while upstream echelons forecast from the shared demand signal with latency
and noise. 500 paired replications on the same seeds (1000-1499) as the
main experiment, so comparisons with Table VI are paired.
Uses the student's original dynamics (source_code/old/dt_sim.py).
Outputs: results/hybrid_results.json
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "original_code"))
import dt_sim

N = dt_sim.N
SHIP_L, PROD_L, ORDER_DELAY = dt_sim.SHIP_L, dt_sim.PROD_L, dt_sim.ORDER_DELAY
MEAN_D, SD_D, W = dt_sim.MEAN_D, dt_sim.SD_D, dt_sim.W
T_TOTAL, WARM = dt_sim.T_TOTAL, dt_sim.WARM


def run_hybrid(seed, latency=0, noise=0.0):
    """dt_sim.run dynamics, but mode is per-echelon: retailer (i=0) forecasts
    from its own observed demand; echelons 1..3 forecast from the shared
    signal with the given latency/noise. Everything else identical."""
    rng = np.random.default_rng(seed)
    demand = np.maximum(0, np.round(rng.normal(MEAN_D, SD_D, T_TOTAL)))
    nrng = np.random.default_rng(seed + 10_000_000)
    obs_noise = 1.0 + noise * nrng.standard_normal(T_TOTAL)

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
                lt_ship = dt_sim.lead_time(t, i - 1, None)
                arrivals[i - 1][t + lt_ship] += ship

            if i == 0:
                # retailer keeps its own point-of-sale data
                hist = seen[0, max(0, t - W + 1): t + 1]
            else:
                end = t - latency
                if end < 0:
                    hist = seen[0, 0:1]
                else:
                    lo = max(0, end - W + 1)
                    hist = demand[lo:end + 1] * obs_noise[lo:end + 1]
            mu = hist.mean()
            sd = hist.std(ddof=0) if len(hist) > 1 else SD_D
            lt_est = PROD_L if i == N - 1 else SHIP_L
            cover = lt_est + ORDER_DELAY + 1
            S = mu * cover + dt_sim.Z * sd * np.sqrt(cover)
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
    cost = (dt_sim.H_COST * inv_hist[:, m].sum() + dt_sim.B_COST * back_hist[:, m].sum())
    return dict(bw=bw, cost=cost,
                avg_inv=inv_hist[:, m].sum(axis=0).mean(),
                avg_back=back_hist[:, m].sum(axis=0).mean(),
                stockout_weeks=float((back_hist[0, m] > 0).mean()),
                peak_back=back_hist[:, m].sum(axis=0).max())


def ci(x):
    x = np.asarray(x, dtype=float)
    return dict(mean=float(x.mean()), ci=float(1.96 * x.std(ddof=1) / np.sqrt(len(x))),
                median=float(np.median(x)))


REPS = 500
res = {}
scen = {
    "hybrid_ideal": dict(latency=0, noise=0.0),
    "hybrid_realistic": dict(latency=1, noise=0.10),
    "hybrid_degraded": dict(latency=3, noise=0.30),
}
# paired references from the original code, same seeds
base = [dt_sim.run(1000 + r, mode="baseline") for r in range(REPS)]
dtsc = {
    "ideal": [dt_sim.run(1000 + r, mode="dt", latency=0, noise=0.0) for r in range(REPS)],
    "realistic": [dt_sim.run(1000 + r, mode="dt", latency=1, noise=0.10) for r in range(REPS)],
    "degraded": [dt_sim.run(1000 + r, mode="dt", latency=3, noise=0.30) for r in range(REPS)],
}

base_cost = np.array([o["cost"] for o in base])
for name, kw in scen.items():
    outs = [run_hybrid(1000 + r, **kw) for r in range(REPS)]
    tag = name.split("_")[1]
    dtc = np.array([o["cost"] for o in dtsc[tag]])
    hyb_cost = np.array([o["cost"] for o in outs])
    res[name] = dict(
        ratios={nm: ci([o["bw"][i] for o in outs])
                for i, nm in enumerate(["retailer", "wholesaler", "distributor", "factory"])},
        cost=ci(hyb_cost),
        avg_inventory=ci([o["avg_inv"] for o in outs]),
        avg_backlog=ci([o["avg_back"] for o in outs]),
        stockout_weeks=ci([o["stockout_weeks"] for o in outs]),
        paired_vs_baseline=dict(
            mean_saving=float((base_cost - hyb_cost).mean()),
            ci=float(1.96 * (base_cost - hyb_cost).std(ddof=1) / np.sqrt(REPS)),
            share_cheaper=float((hyb_cost < base_cost).mean())),
        paired_vs_dt=dict(
            mean_diff=float((dtc - hyb_cost).mean()),
            ci=float(1.96 * (dtc - hyb_cost).std(ddof=1) / np.sqrt(REPS)),
            share_cheaper=float((hyb_cost < dtc).mean())),
    )
    s = res[name]
    print(f"{name}: ratios " +
          "/".join(f"{s['ratios'][nm]['mean']:.2f}" for nm in ("retailer", "wholesaler", "distributor", "factory")) +
          f"  cost {s['cost']['mean']:,.0f} +- {s['cost']['ci']:,.0f}"
          f"  vs baseline saves {s['paired_vs_baseline']['mean_saving']:,.0f} ({100*s['paired_vs_baseline']['share_cheaper']:.1f}% cheaper)"
          f"  vs dt diff {s['paired_vs_dt']['mean_diff']:+,.0f} +- {s['paired_vs_dt']['ci']:,.0f}")

os.makedirs("results", exist_ok=True)
with open("results/hybrid_results.json", "w") as f:
    json.dump(res, f)
print("\nWrote results/hybrid_results.json")
