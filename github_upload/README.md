# Simulation code for "Shared demand visibility as a digital twin mechanism: a simulation benchmark for supply chains"

Supplementary code for a manuscript under double-anonymous review. It reproduces every number in the paper.

## Layout

| Folder | Contents | Paper reference |
|---|---|---|
| `original_code/` | `dt_sim.py` main four-echelon simulation; `engine.js` beer game engine; `engine_xcheck.js` cross-check over 500 paired games; `engine_spiral_reps.js` backlog-spiral replication over 500 randomised variants; `out/` stored results | Sections 5.1-5.5, Tables V-IX |
| `verification/` | `supply_chain_sim.py`, an independently written reimplementation | Appendix B |
| `analysis/` | `run_experiments.py`, `run_experiments_orig.py`, `run_hybrid.py`, `run_structural.py`, `run_extra.py`; `results/` stored outputs | Appendices B-I, Tables X-XVI |

## Requirements

Python 3 (tested with 3.10) with NumPy (`pip install -r requirements.txt`) and Node.js (JavaScript scripts only). No other dependencies.

## Reproduce

Run each command from inside its own folder, because output paths are relative.

```
cd original_code
python dt_sim.py                 # about 90 s  -> out/results.json
node engine_xcheck.js            # -> out/engine_results.json
node engine_spiral_reps.js       # -> out/spiral_reps_results.json

cd ../analysis
python run_hybrid.py             # about 30 s  -> results/hybrid_results.json
python run_structural.py         # -> results/structural_results.json
python run_extra.py              # -> results/extra_results.json
python run_experiments_orig.py   # -> results/experiment_results_orig.json
python run_experiments.py        # about 3 min -> results/experiment_results.json
```

All experiments use fixed seeds (1000-1499 for the 500 paired replications), so reruns reproduce the stored files. The stored outputs in `out/` and `results/` were regenerated and compared; `dt_sim.py`, both beer game scripts and `run_hybrid.py` reproduce byte for byte, and `run_experiments.py` agrees to within 1e-10 (floating point rounding).

## Model summary

Four-echelon serial supply chain (retailer, wholesaler, distributor, factory) with an order-up-to policy and a six-week moving-average forecast; shipping and production lead times of two weeks, order delay of one week; demand normal with mean 100 and standard deviation 20, truncated at zero; 72 weeks with the first 20 discarded; holding cost 0.5 and backlog cost 1.0 per unit and week. Scenarios differ only in the demand information each echelon receives (local only, shared with latency and noise, hybrid, disruption awareness).
