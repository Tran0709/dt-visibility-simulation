"""
Re-run of every reviewer-requested analysis with the STUDENT'S ORIGINAL
simulation code (source_code/old/dt_sim.py). Replaces the independent
verification-code numbers in Appendices B-E and the Section 5.2 statistics
paragraph. Outputs: results/experiment_results_orig.json
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "original_code"))
import dt_sim  # student's original module

N = dt_sim.N
SHIP_L, PROD_L, ORDER_DELAY = dt_sim.SHIP_L, dt_sim.PROD_L, dt_sim.ORDER_DELAY
MEAN_D, SD_D, W = dt_sim.MEAN_D, dt_sim.SD_D, dt_sim.W
T_TOTAL, WARM = dt_sim.T_TOTAL, dt_sim.WARM


def run_custom(seed, mode="baseline", latency=0, noise=0.0, disruption=None,
               lt_aware=False, aware_lag=0, demand_override=None):
    """Copy of dt_sim.run with (a) optional custom demand path and
    (b) optional detection lag for disruption awareness. Dynamics otherwise
    identical to the student's original code."""
    rng = np.random.default_rng(seed)
    if demand_override is not None:
        demand = demand_override
    else:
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

    def lt(t, i, dis):
        return dt_sim.lead_time(t, i, dis)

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
                lt_ship = lt(t, i - 1, disruption)
                arrivals[i - 1][t + lt_ship] += ship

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
            if mode == "dt" and lt_aware:
                # detection lag: the twin only 'sees' the lengthened lead time
                # aware_lag weeks after it actually starts
                dis_lag = None
                if disruption is not None:
                    dis_lag = (disruption[0] + aware_lag, disruption[1], disruption[2])
                lt_est = lt(t, i, dis_lag)
            else:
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


def stat_block(outs):
    return dict(ratios={name: ci([o["bw"][i] for o in outs])
                        for i, name in enumerate(["retailer", "wholesaler", "distributor", "factory"])},
                cost=ci([o["cost"] for o in outs]),
                avg_inventory=ci([o["avg_inv"] for o in outs]),
                avg_backlog=ci([o["avg_back"] for o in outs]),
                peak_backlog=ci([o["peak_back"] for o in outs]),
                stockout_weeks=ci([o["stockout_weeks"] for o in outs]))


REPS = 500
res = {}

# ---------------- Section 5.2 stats: exp1 medians + paired diffs -------------
scen1 = {
    "baseline": dict(mode="baseline"),
    "ideal": dict(mode="dt", latency=0, noise=0.0),
    "realistic": dict(mode="dt", latency=1, noise=0.10),
    "degraded": dict(mode="dt", latency=3, noise=0.30),
}
outs1 = {k: [dt_sim.run(1000 + r, **v) for r in range(REPS)] for k, v in scen1.items()}
res["exp1_stats"] = {k: stat_block(v) for k, v in outs1.items()}
base_costs = np.array([o["cost"] for o in outs1["baseline"]])
res["exp1_paired"] = {}
for k in ("ideal", "realistic", "degraded"):
    diff = base_costs - np.array([o["cost"] for o in outs1[k]])
    res["exp1_paired"][k] = dict(mean=float(diff.mean()),
                                 ci=float(1.96 * diff.std(ddof=1) / np.sqrt(REPS)),
                                 share_cheaper=float((diff > 0).mean()))
print("exp1 medians:", {k: round(res["exp1_stats"][k]["cost"]["median"]) for k in scen1})
print("exp1 paired:", {k: (round(v["mean"]), round(v["ci"]), round(v["share_cheaper"], 3))
                       for k, v in res["exp1_paired"].items()})

# ---------------- Appendix C: non-stationary regimes -------------------------
def step_demand(seed):
    rng = np.random.default_rng(seed)
    d = np.where(np.arange(T_TOTAL) < 25, 100.0, 200.0)
    return np.maximum(0, np.round(d + rng.normal(0, SD_D, T_TOTAL)))

def trend_demand(seed):
    rng = np.random.default_rng(seed)
    d = MEAN_D + 3.0 * np.arange(T_TOTAL)
    return np.maximum(0, np.round(d + rng.normal(0, SD_D, T_TOTAL)))

res["regimes"] = {}
for name, gen in [("step", step_demand), ("trend", trend_demand)]:
    for scen, kw in [("baseline", dict(mode="baseline")),
                     ("realistic", dict(mode="dt", latency=1, noise=0.10))]:
        outs = [run_custom(1000 + r, demand_override=gen(1000 + r), **kw)
                for r in range(REPS)]
        res["regimes"][f"{name}_{scen}"] = stat_block(outs)
    b = res["regimes"][f"{name}_baseline"]["cost"]["mean"]
    r_ = res["regimes"][f"{name}_realistic"]["cost"]["mean"]
    print(f"regime {name}: baseline {b:,.0f} vs realistic {r_:,.0f} "
          f"({100 * (b - r_) / b:.1f}% reduction); backlog "
          f"{res['regimes'][f'{name}_baseline']['avg_backlog']['mean']:.0f} vs "
          f"{res['regimes'][f'{name}_realistic']['avg_backlog']['mean']:.0f}")

# ---------------- Appendix D: cost-parameter / z sensitivity -----------------
res["cost_param_sensitivity"] = {}
GRID_REPS = 200
cells = [("h0.25_b0.5", 0.25, 0.5, 1.28), ("h0.5_b1.0", 0.5, 1.0, 1.28),
         ("h1.0_b2.0", 1.0, 2.0, 1.28), ("h0.5_b2.0", 0.5, 2.0, 1.28),
         ("h1.0_b0.5", 1.0, 0.5, 1.28), ("z0.84", 0.5, 1.0, 0.84),
         ("z1.28", 0.5, 1.0, 1.28), ("z1.64", 0.5, 1.0, 1.64)]
orig = (dt_sim.H_COST, dt_sim.B_COST, dt_sim.Z)
for tag, h, b, z in cells:
    dt_sim.H_COST, dt_sim.B_COST, dt_sim.Z = h, b, z
    for scen, kw in [("baseline", dict(mode="baseline")),
                     ("realistic", dict(mode="dt", latency=1, noise=0.10))]:
        outs = [dt_sim.run(5000 + r, **kw) for r in range(GRID_REPS)]
        res["cost_param_sensitivity"][f"{tag}_{scen}"] = ci([o["cost"] for o in outs])
    bm = res["cost_param_sensitivity"][f"{tag}_baseline"]["mean"]
    rm = res["cost_param_sensitivity"][f"{tag}_realistic"]["mean"]
    print(f"sens {tag}: {bm:,.0f} -> {rm:,.0f} ({100 * (bm - rm) / bm:.1f}%)")
dt_sim.H_COST, dt_sim.B_COST, dt_sim.Z = orig

# ---------------- Appendix E: detection-lag variant --------------------------
dis = (30, 37, 3)
res["detection_lag"] = {}
variants = [("visibility_only", dict(mode="dt", latency=1, noise=0.10, disruption=dis)),
            ("aware_oracle", dict(mode="dt", latency=1, noise=0.10, disruption=dis, lt_aware=True)),
            ("aware_lag1", None), ("aware_lag2", None), ("aware_lag4", None)]
outs_dis = {}
for name, kw in variants:
    if kw is None:
        lag = int(name.split("lag")[1])
        outs = [run_custom(1000 + r, mode="dt", latency=1, noise=0.10,
                           disruption=dis, lt_aware=True, aware_lag=lag)
                for r in range(REPS)]
    else:
        outs = [dt_sim.run(1000 + r, **kw) for r in range(REPS)]
    outs_dis[name] = outs
    res["detection_lag"][name] = stat_block(outs)
vis_cost = res["detection_lag"]["visibility_only"]["cost"]["mean"]
for name, _ in variants:
    s = res["detection_lag"][name]
    print(f"disruption {name}: cost {s['cost']['mean']:,.0f} "
          f"stockout {s['stockout_weeks']['mean']:.3f} avg_back {s['avg_backlog']['mean']:.0f}")

os.makedirs("results", exist_ok=True)
with open("results/experiment_results_orig.json", "w") as f:
    json.dump(res, f)
print("\nWrote results/experiment_results_orig.json")
