"""
Structural sensitivity, ordering/smoothing cost and bootstrap CIs
(MSCRA_Weakness_Review_v3 items B6, B7, B11, B12, C16).
Uses the original dynamics (original_code/dt_sim.py) unchanged; structural
parameters are varied by setting the module constants before each run.
Baseline vs realistic twin (latency 1, 10% noise), paired seeds 1000..1000+REPS-1.
Outputs: results/structural_results.json
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "original_code"))
import dt_sim

REPS = 500
DEF = dict(SHIP_L=dt_sim.SHIP_L, PROD_L=dt_sim.PROD_L, ORDER_DELAY=dt_sim.ORDER_DELAY,
           W=dt_sim.W, SD_D=dt_sim.SD_D, T_TOTAL=dt_sim.T_TOTAL, WARM=dt_sim.WARM)

def setp(**kw):
    for k, v in DEF.items():
        setattr(dt_sim, k, kw.get(k, v))

def ci(x):
    x = np.asarray(x, float); return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))

def paired(reps=REPS, **kw):
    setp(**kw)
    b = [dt_sim.run(1000 + r, mode="baseline") for r in range(reps)]
    d = [dt_sim.run(1000 + r, mode="dt", latency=1, noise=0.10) for r in range(reps)]
    bc = np.array([o["cost"] for o in b]); dc = np.array([o["cost"] for o in d])
    return dict(
        base_bw_factory=ci([o["bw"][3] for o in b]), dt_bw_factory=ci([o["bw"][3] for o in d]),
        base_cost=ci(bc), dt_cost=ci(dc), saving_pct=float(100 * (bc.mean() - dc.mean()) / bc.mean()),
        base_inv=float(np.mean([o["avg_inv"] for o in b])), dt_inv=float(np.mean([o["avg_inv"] for o in d])),
        share_cheaper=float((dc < bc).mean()),
        base_inv_weeks=float(np.mean([o["avg_inv"] for o in b]) / dt_sim.MEAN_D))

res = {"reference": paired()}
# B6: structural parameters one at a time
grid = {
  "lead_times (ship/prod)": [dict(SHIP_L=1, PROD_L=1), dict(SHIP_L=2, PROD_L=2), dict(SHIP_L=3, PROD_L=3)],
  "order_delay": [dict(ORDER_DELAY=1), dict(ORDER_DELAY=2)],
  "forecast_window": [dict(W=4), dict(W=6), dict(W=10), dict(W=16)],
  "demand_sd": [dict(SD_D=10.0), dict(SD_D=20.0), dict(SD_D=30.0)],
  "horizon (T, warm-up)": [dict(T_TOTAL=72, WARM=20), dict(T_TOTAL=156, WARM=52), dict(T_TOTAL=260, WARM=52)],
}
res["structural"] = {}
for name, cfgs in grid.items():
    res["structural"][name] = []
    for c in cfgs:
        r = paired(**c); r["setting"] = c
        res["structural"][name].append(r)
        print(name, c, "factory BW %.1f -> %.1f ; cost saving %.1f%% ; cheaper %.3f ; base inv weeks %.1f" % (
            r["base_bw_factory"][0], r["dt_bw_factory"][0], r["saving_pct"], r["share_cheaper"], r["base_inv_weeks"]))

# B11: order-smoothing cost  lambda * sum |q_t - q_{t-1}| over the measured window
setp()
lams = [0.0, 0.1, 0.25, 0.5]
bR = [dt_sim.run(1000 + r, mode="baseline", record=True) for r in range(REPS)]
dR = [dt_sim.run(1000 + r, mode="dt", latency=1, noise=0.10, record=True) for r in range(REPS)]
def smooth(o):
    q = o["orders"][:, dt_sim.WARM:]
    return float(np.abs(np.diff(q, axis=1)).sum())
bs = np.array([smooth(o) for o in bR]); ds = np.array([smooth(o) for o in dR])
bc = np.array([o["cost"] for o in bR]); dc = np.array([o["cost"] for o in dR])
res["smoothing"] = {"base_total_abs_change": ci(bs), "dt_total_abs_change": ci(ds), "by_lambda": {}}
for lam in lams:
    bt, dtt = bc + lam * bs, dc + lam * ds
    res["smoothing"]["by_lambda"][str(lam)] = dict(
        base=ci(bt), dt=ci(dtt), saving_pct=float(100 * (bt.mean() - dtt.mean()) / bt.mean()),
        share_cheaper=float((dtt < bt).mean()))
    print("lambda", lam, "saving %.1f%%" % res["smoothing"]["by_lambda"][str(lam)]["saving_pct"])

# C16: percentile-bootstrap CIs (skewed outputs)
rng = np.random.default_rng(2026)
def boot(x, B=4000):
    x = np.asarray(x, float); m = [rng.choice(x, len(x), replace=True).mean() for _ in range(B)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
fb = np.array([o["bw"][3] for o in bR]); fd = np.array([o["bw"][3] for o in dR])
res["bootstrap"] = {
  "base_factory_bw": dict(mean=float(fb.mean()), normal=ci(fb)[1], boot=boot(fb)),
  "dt_factory_bw": dict(mean=float(fd.mean()), normal=ci(fd)[1], boot=boot(fd)),
  "base_cost": dict(mean=float(bc.mean()), normal=ci(bc)[1], boot=boot(bc)),
  "dt_cost": dict(mean=float(dc.mean()), normal=ci(dc)[1], boot=boot(dc)),
  "paired_saving": dict(mean=float((bc - dc).mean()), normal=ci(bc - dc)[1], boot=boot(bc - dc)),
  "skew_factory_bw_base": float(((fb - fb.mean()) ** 3).mean() / fb.std() ** 3)}
print(json.dumps(res["bootstrap"], indent=1))

# B12: break-even.  Saving per week in model cost units; convert with unit holding cost h (currency per unit-week)
wk = dt_sim.T_TOTAL - dt_sim.WARM
sav_week = float((bc - dc).mean() / wk)
res["breakeven"] = {"saving_per_week_cost_units": sav_week, "weeks_measured": wk,
   "demand_per_week": dt_sim.MEAN_D,
   "annual_saving_by_unit_holding_cost": {str(h): sav_week * 52 * (h / dt_sim.H_COST) for h in [0.1, 0.5, 1.0, 2.0]}}
print(res["breakeven"])
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(res, open(os.path.join(HERE, "results", "structural_results.json"), "w"), indent=1)
setp()
