"""
Extra analyses for MSCRA_Weakness_Review_v3: B8 noisy lead-time detection, B11 fixed
ordering cost, C17 heteroskedastic trend. Original dynamics (original_code/dt_sim.py)
via the same run_custom used in run_experiments_orig.py, extended with a stochastic
detector and an order counter. 500 paired replications, seeds 1000-1499.
Output: results/extra_results.json
"""
import json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "original_code"))
import dt_sim
N = dt_sim.N
SHIP_L, PROD_L, ORDER_DELAY = dt_sim.SHIP_L, dt_sim.PROD_L, dt_sim.ORDER_DELAY
MEAN_D, SD_D, W = dt_sim.MEAN_D, dt_sim.SD_D, dt_sim.W
T_TOTAL, WARM = dt_sim.T_TOTAL, dt_sim.WARM

def run_custom(seed, mode="baseline", latency=0, noise=0.0, disruption=None,
               lt_aware=False, aware_lag=0, demand_override=None,
               detect=None):
    """Copy of dt_sim.run with (a) optional custom demand path and
    (b) optional detection lag for disruption awareness. Dynamics otherwise
    identical to the student's original code."""
    rng = np.random.default_rng(seed)
    if demand_override is not None:
        demand = demand_override
    else:
        demand = np.maximum(0, np.round(rng.normal(MEAN_D, SD_D, T_TOTAL)))
    nrng = np.random.default_rng(seed + 10_000_000)
    if detect is not None:
        drng = np.random.default_rng(seed + 20_000_000)
        u = drng.random(T_TOTAL)
        active = np.array([disruption is not None and disruption[0] <= t <= disruption[1] for t in range(T_TOTAL)])
        flag = np.where(active, u < detect[0], u < detect[1])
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
            if mode == "dt" and detect is not None:
                base_l = PROD_L if i == N - 1 else SHIP_L
                lt_est = base_l + (disruption[2] if (flag[t] and i == 2) else 0)
            elif mode == "dt" and lt_aware:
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
    n_orders = float((orders[:, m] > 0).sum())
    return dict(bw=bw, cost=cost, n_orders=n_orders,
                avg_inv=inv_hist[:, m].sum(axis=0).mean(),
                avg_back=back_hist[:, m].sum(axis=0).mean(),
                stockout_weeks=float((back_hist[0, m] > 0).mean()),
                peak_back=back_hist[:, m].sum(axis=0).max())



def ci(x):
    x = np.asarray(x, float); return dict(mean=float(x.mean()), ci=float(1.96 * x.std(ddof=1) / np.sqrt(len(x))))
def blk(outs):
    return dict(cost=ci([o["cost"] for o in outs]), stockout=ci([o["stockout_weeks"] for o in outs]),
                avg_back=ci([o["avg_back"] for o in outs]), n_orders=ci([o["n_orders"] for o in outs]),
                bwF=ci([o["bw"][3] for o in outs]))
REPS = 500; res = {}
dis = (30, 37, 3)
KW = dict(latency=1, noise=0.10, disruption=dis)
vis = [run_custom(1000 + r, mode="dt", **KW) for r in range(REPS)]
base = [run_custom(1000 + r, mode="baseline", disruption=dis) for r in range(REPS)]
res["detect"] = {"baseline": blk(base), "visibility_only": blk(vis)}
for name, (tp, fp) in {"oracle (tp 1.0, fp 0)": (1.0, 0.0), "good (tp 0.8, fp 0.05)": (0.8, 0.05),
                       "fair (tp 0.6, fp 0.10)": (0.6, 0.10), "poor (tp 0.5, fp 0.25)": (0.5, 0.25),
                       "false alarms only (tp 0, fp 0.10)": (0.0, 0.10)}.items():
    outs = [run_custom(1000 + r, mode="dt", detect=(tp, fp), **KW) for r in range(REPS)]
    res["detect"][name] = blk(outs)
    vc = np.array([o["cost"] for o in vis]); oc = np.array([o["cost"] for o in outs])
    res["detect"][name]["vs_visibility_cost"] = ci(oc - vc)["mean"]
for k, v in res["detect"].items():
    print("detect", k, "cost %.0f stockout %.3f backlog %.0f" % (v["cost"]["mean"], v["stockout"]["mean"], v["avg_back"]["mean"]))

def het_trend(seed):
    rng = np.random.default_rng(seed)
    mean = MEAN_D + 3.0 * np.arange(T_TOTAL)
    return np.maximum(0, np.round(mean + rng.normal(0, 0.2 * mean)))
hb = [run_custom(1000 + r, demand_override=het_trend(1000 + r), mode="baseline") for r in range(REPS)]
hd = [run_custom(1000 + r, demand_override=het_trend(1000 + r), mode="dt", latency=1, noise=0.10) for r in range(REPS)]
res["het_trend"] = {"baseline": blk(hb), "realistic": blk(hd)}
print("het trend", res["het_trend"]["baseline"]["cost"]["mean"], res["het_trend"]["realistic"]["cost"]["mean"],
      res["het_trend"]["baseline"]["avg_back"]["mean"], res["het_trend"]["realistic"]["avg_back"]["mean"])

bs = [run_custom(1000 + r, mode="baseline") for r in range(REPS)]
ds = [run_custom(1000 + r, mode="dt", latency=1, noise=0.10) for r in range(REPS)]
res["fixed_order_cost"] = {}
for K in [0, 20, 50, 100, 200]:
    b = np.array([o["cost"] + K * o["n_orders"] for o in bs]); d = np.array([o["cost"] + K * o["n_orders"] for o in ds])
    res["fixed_order_cost"][str(K)] = dict(base=ci(b), dt=ci(d), saving_pct=float(100 * (b.mean() - d.mean()) / b.mean()))
    print("K", K, res["fixed_order_cost"][str(K)]["saving_pct"])
res["fixed_order_cost"]["orders_base"] = ci([o["n_orders"] for o in bs]); res["fixed_order_cost"]["orders_dt"] = ci([o["n_orders"] for o in ds])
os.makedirs("results", exist_ok=True)
json.dump(res, open("results/extra_results.json", "w"), indent=1)
