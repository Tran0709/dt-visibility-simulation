"""
supply_chain_sim.py
Reproducible four-echelon supply chain simulation (revised supplementary code).

Implements the model described in Section 5.1 of the manuscript:
  - 4 echelons: retailer (0), wholesaler (1), distributor (2), factory (3)
  - weekly time step, 72 weeks, first 20 discarded as warm-up
  - customer demand: i.i.d. Normal(100, 20), rounded, truncated at zero
  - shipments between echelons: 2 weeks; factory production: 2 weeks
  - order transmission delay: 1 week
  - order-up-to policy: S = mu_hat * c + z * sigma_hat * sqrt(c),
    c = planning cover (lead time + order delay + one review period = 4),
    z = 1.28; order = max(0, S - inventory_position)
  - inventory position = on-hand - backlog + supply line
    (shipments in transit + orders placed but not yet processed upstream)
  - costs: holding 0.5, backlog 1.0 per unit and week
  - scenarios differ only in the demand signal each echelon forecasts from:
      baseline : orders received from the downstream neighbour
      twin     : end-customer demand, delayed by latency ell weeks and
                 corrupted by multiplicative Gaussian noise (1 + N(0, s)),
                 one corrupted sequence shared by all echelons per replication
  - disruption: shipments dispatched by the factory in weeks 30-37 take
    3 weeks longer (lead time 5 instead of 2); a disruption-aware twin
    raises planning cover to 7 while the disruption is active
"""

import json
import numpy as np

# ---- parameters (Table V) -------------------------------------------------
MEAN_D, SD_D = 100.0, 20.0
LEAD = 2            # shipment / production lead time, weeks
ORDER_DELAY = 1     # order transmission delay, weeks
COVER = LEAD + ORDER_DELAY + 1   # planning cover c = 4 in normal operation
Z = 1.28            # safety factor (about 90% cycle service level)
HOLD_C, BACKLOG_C = 0.5, 1.0
WEEKS, WARMUP = 72, 20
MA_WINDOW = 6
DISRUPTION_START, DISRUPTION_END = 30, 37   # dispatch weeks affected
DISRUPTION_EXTRA = 3                        # extra weeks of lead time

N_REPS_MAIN = 500
N_REPS_SENS = 200

SEED = 20261007


# ---- demand generators -----------------------------------------------------
def demand_stationary(rng, weeks=WEEKS):
    d = np.round(rng.normal(MEAN_D, SD_D, weeks))
    return np.maximum(0.0, d)


def demand_step(rng, weeks=WEEKS, step_week=25, low=100.0, high=200.0):
    """Sterman-style deterministic step (the classic 4 -> 8 pattern, scaled)."""
    d = np.where(np.arange(1, weeks + 1) < step_week, low, high).astype(float)
    return d


def demand_trend(rng, weeks=WEEKS, base=100.0, slope=3.0, sd=10.0):
    """Continually changing demand: deterministic linear trend plus small noise."""
    t = np.arange(1, weeks + 1)
    d = np.round(base + slope * (t - 1) + rng.normal(0, sd, weeks))
    return np.maximum(0.0, d)


# ---- echelon state ---------------------------------------------------------
class Echelon:
    def __init__(self, name, is_factory=False, init_hand=None):
        self.name = name
        self.is_factory = is_factory
        self.on_hand = float(init_hand)
        self.backlog = 0.0
        self.arrivals = {}          # week -> units arriving to this echelon
        self.unprocessed = []       # own orders placed, not yet processed upstream
        self.order_history = []     # orders this echelon placed
        self.demand_history = []    # demand this echelon faced (baseline signal)
        self.orders_log = []
        self.hand_log = []
        self.backlog_log = []
        self.supply_line_log = []

    def supply_line(self, week):
        # orders placed in weeks t-2 and t-1 are in transit (they arrive in
        # weeks t+1 and t+2); the order about to be placed is not yet outstanding
        return sum(u for w, u in self.arrivals.items() if w > week)


def _schedule(arrivals, week, units):
    arrivals[week] = arrivals.get(week, 0.0) + units


def run_one(demand, scenario, rng, detect_lag=None):
    """
    scenario: dict with keys
      signal      : 'local' or 'shared'
      latency     : synchronisation latency ell in weeks (shared only)
      noise       : multiplicative Gaussian noise level s (shared only)
      disruption  : bool, add lead-time disruption in dispatch weeks 30-37
      aware       : bool, twin knows current lead time (oracle) and raises cover
      detect_lag  : weeks of detection lag for the aware twin (None = oracle)
    rng: np.random.Generator for the shared noise sequence.
    """
    latency = scenario.get('latency', 0)
    noise = scenario.get('noise', 0.0)
    signal = scenario.get('signal', 'local')
    disruption = scenario.get('disruption', False)
    aware = scenario.get('aware', False)

    # shared twin signal: delayed, corrupted customer demand, one sequence
    # shared by all echelons (the "twin")
    if signal == 'shared':
        eps = rng.normal(0.0, noise, WEEKS)
        shared = np.zeros(WEEKS)
        for t in range(1, WEEKS + 1):
            src = t - latency
            base = demand[src - 1] if src >= 1 else MEAN_D
            shared[t - 1] = max(0.0, round(base * (1.0 + eps[t - 1])))
    else:
        shared = None

    # steady-state initialisation: order-up-to level S covers c = 4 weeks of
    # demand; the supply line (2 weeks shipping + 1 week order delay) holds
    # 3 weeks, so on-hand starts at S - 3 weeks of mean demand
    init_S = MEAN_D * COVER + Z * SD_D * np.sqrt(COVER)
    init_hand = init_S - (LEAD + ORDER_DELAY) * MEAN_D
    echelons = []
    for i, name in enumerate(['retailer', 'wholesaler', 'distributor', 'factory']):
        e = Echelon(name, is_factory=(name == 'factory'), init_hand=init_hand)
        # pipeline: orders placed in the fictitious weeks -2 and -1 arrive in
        # weeks 1 and 2; the order placed in week 0 is being processed upstream
        _schedule(e.arrivals, 1, MEAN_D)
        _schedule(e.arrivals, 2, MEAN_D)
        e.unprocessed.append(MEAN_D)
        # pre-seed 6-week forecast history at mean demand
        e.demand_history = [MEAN_D] * MA_WINDOW
        e.order_history = []
        echelons.append(e)

    demand_hist_shared = list(shared[:0]) if shared is not None else None
    # order queues: orders placed at week t become upstream demand at t+1
    pending_orders = [MEAN_D] * 4   # orders placed in week 0 (fictitious)

    log_orders = {e.name: [] for e in echelons}

    for t in range(1, WEEKS + 1):
        # 1. arrivals
        for e in echelons:
            e.on_hand += e.arrivals.pop(t, 0.0)

        # 2. each echelon faces demand and ships
        for i, e in enumerate(echelons):
            if i == 0:
                dem = demand[t - 1]
            else:
                dem = pending_orders[i - 1]     # downstream order placed at t-1
            fulfil = min(e.on_hand, dem + e.backlog)
            e.on_hand -= fulfil
            e.backlog = dem + e.backlog - fulfil
            # ship to the downstream neighbour (arrives t + lead);
            # the disruption extends the factory's dispatch lead time
            lead = LEAD
            if disruption and e.is_factory and DISRUPTION_START <= t <= DISRUPTION_END:
                lead = LEAD + DISRUPTION_EXTRA
            if i > 0:
                _schedule(echelons[i - 1].arrivals, t + lead, fulfil)
            e.demand_history.append(dem)
            e.demand_history = e.demand_history[-MA_WINDOW:]

        # factory replenishment (production) handled at ordering step below

        # 3. forecast and order
        new_orders = []
        for i, e in enumerate(echelons):
            if signal == 'shared':
                hist = [shared[max(0, t - 1 - k)] for k in range(MA_WINDOW)]
                hist = [h for h in hist]
            else:
                hist = e.demand_history
            mu_hat = float(np.mean(hist))
            sd_hat = float(np.std(hist, ddof=1)) if len(hist) > 1 else 0.0
            # planning cover: disruption-aware twin knows the current lead time
            c = COVER
            if disruption and aware and signal == 'shared':
                active = DISRUPTION_START <= t <= DISRUPTION_END
                if detect_lag:
                    lag_start = DISRUPTION_START + detect_lag
                    lag_end = DISRUPTION_END + detect_lag
                    active = lag_start <= t <= lag_end
                if active:
                    c = COVER + DISRUPTION_EXTRA
            S = mu_hat * c + Z * sd_hat * np.sqrt(c)
            ip = e.on_hand - e.backlog + e.supply_line(t)
            order = max(0.0, np.ceil(S - ip))
            new_orders.append(order)
            e.orders_log.append(order)
            e.hand_log.append(e.on_hand)
            e.backlog_log.append(e.backlog)

        # 4. orders become upstream demand next week; factory production arrives t+LEAD
        pending_orders = new_orders
        for i, e in enumerate(echelons):
            # unprocessed queue: order placed now is processed upstream next week
            e.unprocessed = [new_orders[i]]
            if e.is_factory:
                # factory replenishment: 1-week processing delay plus 2-week
                # production, so its own order arrives at t + 3 like any other
                # echelon's replenishment
                _schedule(e.arrivals, t + ORDER_DELAY + LEAD, new_orders[i])

        for e in echelons:
            e.supply_line_log.append(e.supply_line(t))

    # ---- measures over evaluation window (weeks WARMUP+1 .. WEEKS) ----
    ev = slice(WARMUP, WEEKS)
    dem_var = float(np.var(demand[ev], ddof=1))
    ratios = {e.name: (float(np.var(e.orders_log[ev], ddof=1)) / dem_var)
              for e in echelons}
    avg_inv = sum(float(np.mean(e.hand_log[ev])) for e in echelons)
    avg_back = sum(float(np.mean(e.backlog_log[ev])) for e in echelons)
    cost = sum(float(np.sum(HOLD_C * np.maximum(e.hand_log[ev], 0.0) +
                            BACKLOG_C * np.array(e.backlog_log[ev])))
               for e in echelons)
    r = echelons[0]
    backlog_weeks = float(np.mean(np.array(r.backlog_log[ev]) > 0))
    total_backlog_path = np.sum([np.array(e.backlog_log) for e in echelons], axis=0)
    peak_backlog = float(np.max(total_backlog_path[ev]))

    return {
        'ratios': ratios, 'avg_inventory': avg_inv, 'avg_backlog': avg_back,
        'cost': cost, 'retailer_backlog_weeks': backlog_weeks,
        'peak_backlog': peak_backlog,
        'backlog_path': total_backlog_path.tolist(),
        'factory_orders': echelons[3].orders_log,
        'demand': demand.tolist(),
    }


def run_experiment(scenario, n_reps, seed=SEED, demand_kind='stationary',
                   detect_lag=None):
    """Paired replications: same demand sequences across scenarios."""
    rng = np.random.default_rng(seed)
    out = []
    for r in range(n_reps):
        if demand_kind == 'stationary':
            d = demand_stationary(rng)
        elif demand_kind == 'step':
            d = demand_step(rng)
        elif demand_kind == 'trend':
            d = demand_trend(rng)
        else:
            raise ValueError(demand_kind)
        out.append(run_one(d, scenario, rng, detect_lag=detect_lag))
    return out


def summarise(reps):
    keys = ['avg_inventory', 'avg_backlog', 'cost', 'retailer_backlog_weeks',
            'peak_backlog']
    s = {}
    for k in keys:
        v = np.array([r[k] for r in reps], dtype=float)
        s[k] = {'mean': float(v.mean()),
                'ci95': float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))}
    names = list(reps[0]['ratios'].keys())
    s['ratios'] = {}
    for n in names:
        v = np.array([r['ratios'][n] for r in reps], dtype=float)
        s['ratios'][n] = {'mean': float(v.mean()),
                          'ci95': float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))}
    return s


if __name__ == '__main__':
    # quick reproduction smoke test: baseline + three twin configurations
    scenarios = {
        'baseline': {'signal': 'local'},
        'ideal': {'signal': 'shared', 'latency': 0, 'noise': 0.0},
        'realistic': {'signal': 'shared', 'latency': 1, 'noise': 0.10},
        'degraded': {'signal': 'shared', 'latency': 3, 'noise': 0.30},
    }
    res = {}
    for name, sc in scenarios.items():
        reps = run_experiment(sc, N_REPS_MAIN, seed=SEED)
        res[name] = summarise(reps)
    print(json.dumps(res, indent=2))
