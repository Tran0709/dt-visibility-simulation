"""Run the full experiment suite for the revision (independent verification model)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'verification'))
os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
import supply_chain_sim as sc

out = {}

# ---- 1. Chen et al. (2000) closed-form reference ---------------------------
# MA(p) forecast, cover L: Var(order)/Var(demand) = 1 + 2L/p + 2L^2/p^2
L, p = sc.COVER, sc.MA_WINDOW
A = 1 + 2 * L / p + 2 * L ** 2 / p ** 2
chen = {f'echelon_{k}': A ** k for k in range(1, 5)}
out['chen_closed_form'] = {'per_echelon_amplification': A, 'ratios': chen}
pub = {'retailer': 3.5, 'wholesaler': 13.9, 'distributor': 42.9, 'factory': 90.3}
out['chen_vs_published_dev_pct'] = {
    k: round(100 * (v - A ** (i + 1)) / A ** (i + 1), 1)
    for i, (k, v) in enumerate(pub.items())}
print("Chen closed form A =", A, "deviations vs published:", out['chen_vs_published_dev_pct'])

# ---- 2. main stationary experiment (500 reps, paired) ----------------------
scens = {
    'baseline': {'signal': 'local'},
    'ideal': {'signal': 'shared', 'latency': 0, 'noise': 0.0},
    'realistic': {'signal': 'shared', 'latency': 1, 'noise': 0.10},
    'degraded': {'signal': 'shared', 'latency': 3, 'noise': 0.30},
}
out['stationary'] = {}
for name, s in scens.items():
    reps = sc.run_experiment(s, sc.N_REPS_MAIN, seed=sc.SEED)
    out['stationary'][name] = sc.summarise(reps)
    print("done stationary", name)

# ---- 3. disruption experiment (500 reps): oracle vs detection lag ----------
disr = {
    'baseline': {'signal': 'local', 'disruption': True},
    'visibility': {'signal': 'shared', 'latency': 1, 'noise': 0.10,
                   'disruption': True},
    'aware_oracle': {'signal': 'shared', 'latency': 1, 'noise': 0.10,
                     'disruption': True, 'aware': True},
    'aware_lag2': {'signal': 'shared', 'latency': 1, 'noise': 0.10,
                   'disruption': True, 'aware': True},
}
out['disruption'] = {}
for name, s in disr.items():
    lag = 2 if name == 'aware_lag2' else None
    reps = sc.run_experiment(s, sc.N_REPS_MAIN, seed=sc.SEED, detect_lag=lag)
    out['disruption'][name] = sc.summarise(reps)
    if name == 'baseline':
        np.save('results/backlog_path_baseline.npy',
                np.mean([r['backlog_path'] for r in reps], axis=0))
    if name == 'visibility':
        np.save('results/backlog_path_visibility.npy',
                np.mean([r['backlog_path'] for r in reps], axis=0))
    if name == 'aware_oracle':
        np.save('results/backlog_path_aware.npy',
                np.mean([r['backlog_path'] for r in reps], axis=0))
    print("done disruption", name)

# ---- 4. sensitivity grid: latency x noise (200 reps per cell) --------------
grid = {}
for lat in range(0, 5):
    for noise in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        reps = sc.run_experiment({'signal': 'shared', 'latency': lat,
                                  'noise': noise}, sc.N_REPS_SENS, seed=sc.SEED)
        s = sc.summarise(reps)
        grid[f'{lat},{noise}'] = {'factory_ratio': s['ratios']['factory']['mean'],
                                  'cost': s['cost']['mean']}
    print("done grid latency", lat)
out['sensitivity_grid'] = grid

# ---- 5. non-stationary regimes: Sterman step + trend -----------------------
out['regimes'] = {}
for kind in ['step', 'trend']:
    for name, s in {'baseline': {'signal': 'local'},
                    'realistic': {'signal': 'shared', 'latency': 1,
                                  'noise': 0.10}}.items():
        reps = sc.run_experiment(s, sc.N_REPS_MAIN, seed=sc.SEED, demand_kind=kind)
        out['regimes'][f'{kind}_{name}'] = sc.summarise(reps)
    print("done regime", kind)

# ---- 6. cost-parameter sensitivity (holding/backlog, z) --------------------
orig_hold, orig_back, orig_z = sc.HOLD_C, sc.BACKLOG_C, sc.Z
out['cost_param_sensitivity'] = {}
for hold, back in [(0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (0.5, 2.0), (1.0, 0.5)]:
    sc.HOLD_C, sc.BACKLOG_C = hold, back
    tag = f'h{hold}_b{back}'
    for name, s in {'baseline': {'signal': 'local'},
                    'realistic': {'signal': 'shared', 'latency': 1,
                                  'noise': 0.10}}.items():
        reps = sc.run_experiment(s, sc.N_REPS_SENS, seed=sc.SEED)
        out['cost_param_sensitivity'][f'{tag}_{name}'] = sc.summarise(reps)['cost']
    print("done cost params", tag)
sc.HOLD_C, sc.BACKLOG_C = orig_hold, orig_back
for z in [0.84, 1.28, 1.64]:
    sc.Z = z
    tag = f'z{z}'
    for name, s in {'baseline': {'signal': 'local'},
                    'realistic': {'signal': 'shared', 'latency': 1,
                                  'noise': 0.10}}.items():
        reps = sc.run_experiment(s, sc.N_REPS_SENS, seed=sc.SEED)
        out['cost_param_sensitivity'][f'{tag}_{name}'] = sc.summarise(reps)['cost']
    print("done z", tag)
sc.Z = orig_z

json.dump(out, open(os.path.join(HERE, 'results', 'experiment_results.json'), 'w'), indent=1)
print("ALL DONE -> results/experiment_results.json")
