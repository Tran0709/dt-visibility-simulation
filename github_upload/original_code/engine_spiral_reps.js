// Replicated backlog-spiral scenario: the deterministic Table IX exhibit re-run
// over 500 randomised demand/dip/intervention seeds using the unmodified game
// engine. node engine_spiral_reps.js  ->  out/spiral_reps_results.json
const fs = require('fs');
const E = require('./engine.js');
const CHAIN = E.CHAIN;
const REPS = 500;

function mulberry32(a) { return function () { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
function normal(rng) { let u = 0, v = 0; while (u === 0) u = rng(); v = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
function mean(x) { return x.reduce((a, b) => a + b, 0) / x.length; }
function variance(x) { const m = mean(x); return x.reduce((a, b) => a + (b - m) ** 2, 0) / (x.length - 1); }
function ci(x) { const m = mean(x); return [m, 1.96 * Math.sqrt(variance(x) / x.length)]; }

// Randomised spiral parameters per seed (same draw shared across the five arms
// so arms are paired). Mirrors the deterministic script: dip weeks 3-6 depth 2,
// recovery demand 8, intervention from week 7.
function spiralParams(seed) {
  const rng = mulberry32(200000 + seed);
  const D2 = Math.max(2, Math.round(8 + 1.5 * normal(rng)));   // recovery demand level
  const dipDepth = 1 + Math.floor(rng() * 3);                  // 1..3 (was 2)
  const dipStart = 3 + Math.floor(rng() * 3);                  // 3..5 (was 3)
  const dipLen = 2 + Math.floor(rng() * 4);                    // 2..5 (was 4)
  const from = 6 + Math.floor(rng() * 3);                      // intervention week 6..8 (was 7)
  return { D2, dipDepth, dipStart, dipLen, from };
}

function spiralRun(p, iv) {
  const W2 = 16;
  const ra = { facilitator: { id: 'H', name: 'F', isBot: false }, retailer: { id: 'R', name: 'R', isBot: false }, wholesaler: { id: 'B', name: 'W', isBot: true }, distributor: { id: 'B', name: 'D', isBot: true }, manufacturer: { id: 'B', name: 'M', isBot: true } };
  const g = new E.BeerGameEngine({ roleAssignments: ra, totalWeeks: W2 });
  // Consumer demand stays at the recovery level; only the retailer's ORDER dips
  // below demand (weeks dipStart..dipStart+dipLen-1), which is what builds the
  // backlog and triggers the panic spiral - exactly as in the deterministic exhibit.
  const script = (w, r) => (w <= 2 ? 4 : (w >= p.dipStart && w < p.dipStart + p.dipLen) ? p.dipDepth : (r.backlog > 0 ? Math.min(80, 2 * r.backlog + 8) : p.D2));
  for (let w = 1; w <= W2; w++) {
    if (iv && w === p.from) g.setInterventions(iv);
    g.processWeek({ facilitator: w <= 2 ? 4 : p.D2, retailer: script(w, g.roles.retailer) });
  }
  const orders = r => g.roles[r].history.map(h => h.orderPlaced);
  const total = CHAIN.reduce((s, r) => s + g.roles[r].totalCost, 0);
  return { total, peakM: Math.max(...orders('manufacturer').slice(2)), peakD: Math.max(...orders('distributor').slice(2)), peakW: Math.max(...orders('wholesaler').slice(2)) };
}

const arms = {
  'No intervention': null,
  'Sharing, Wholesaler only': { infoScope: 'wholesaler' },
  'Sharing, whole chain': { infoScope: 'chain' },
  'Order ceiling 12 for 4 weeks': 'caps',
  'Ceiling plus whole-chain sharing': 'caps_chain',
};

const runs = {};
for (const name of Object.keys(arms)) runs[name] = [];
for (let r = 0; r < REPS; r++) {
  const p = spiralParams(r);
  for (const [name, iv] of Object.entries(arms)) {
    // ceiling lasts 4 weeks from the intervention week, as in the deterministic exhibit
    let ivv = iv;
    if (iv === 'caps') ivv = { caps: { retailer: { max: 12, untilWeek: p.from + 3 } } };
    if (iv === 'caps_chain') ivv = { infoScope: 'chain', caps: { retailer: { max: 12, untilWeek: p.from + 3 } } };
    runs[name].push(spiralRun(p, ivv));
  }
}

const out = { params: { REPS, randomisation: 'dip depth U{1..3}, dip start U{3..5}, dip length U{2..5}, recovery demand ~round(N(8,1.5)) clipped >=2, intervention week U{6..8}; arms paired on seed' }, arms: {}, paired: {} };
const none = runs['No intervention'].map(x => x.total);
for (const [name] of Object.entries(arms)) {
  const rr = runs[name];
  out.arms[name] = {
    total: ci(rr.map(x => x.total)),
    peakW: ci(rr.map(x => x.peakW)),
    peakD: ci(rr.map(x => x.peakD)),
    peakM: ci(rr.map(x => x.peakM)),
  };
  if (name !== 'No intervention') {
    const tot = rr.map(x => x.total);
    const pct = tot.map((t, i) => 100 * (none[i] - t) / none[i]);
    out.paired[name] = {
      meanPctReduction: ci(pct),
      shareOfGamesCheaper: tot.filter((t, i) => t < none[i]).length / REPS,
    };
  }
}
fs.writeFileSync('out/spiral_reps_results.json', JSON.stringify(out, null, 1));
const f = (a) => a[0].toFixed(1) + ' ±' + a[1].toFixed(1);
for (const [n, s] of Object.entries(out.arms)) console.log(n, '| total', f(s.total), '| peaks W/D/M', f(s.peakW), f(s.peakD), f(s.peakM));
console.log(JSON.stringify(out.paired, null, 1));
