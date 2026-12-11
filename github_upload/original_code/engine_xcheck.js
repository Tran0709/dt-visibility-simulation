// Cross-check: run the beer game's real engine (source/engine.js, unmodified) over many
// random demand sequences with the Facilitator "information sharing" lever off / wholesaler / chain.
// All four chain seats are the game's built-in AI. Demand is supplied through the Facilitator
// slot, exactly as a live Facilitator would. node engine_xcheck.js  ->  out/engine_results.json
const fs = require('fs');
const E = require('./engine.js');
const CHAIN = E.CHAIN;
const WEEKS = 52, REPS = 500, MEAN = 8, SD = 2;

function mulberry32(a) { return function () { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
function normal(rng) { let u = 0, v = 0; while (u === 0) u = rng(); v = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
function demandSeq(seed) {
  const rng = mulberry32(seed), d = [];
  for (let w = 1; w <= WEEKS; w++) d.push(w <= 2 ? 4 : Math.max(0, Math.round(MEAN + SD * normal(rng))));
  return d;
}
function variance(x) { const m = x.reduce((a, b) => a + b, 0) / x.length; return x.reduce((a, b) => a + (b - m) ** 2, 0) / (x.length - 1); }
function mean(x) { return x.reduce((a, b) => a + b, 0) / x.length; }
function ci(x) { const m = mean(x); return [m, 1.96 * Math.sqrt(variance(x) / x.length)]; }

function play(demand, iv) {
  const g = new E.BeerGameEngine({ totalWeeks: WEEKS });  // every seat defaults to the built-in AI
  if (iv) g.setInterventions(iv);
  for (let w = 0; w < WEEKS; w++) g.processWeek({ facilitator: demand[w] });
  const dem = demand.slice(2);                             // weeks 3..52 (weeks 1-2 are fixed at 4)
  const vd = variance(dem);
  const bw = CHAIN.map(r => variance(g.roles[r].history.slice(2).map(h => h.orderPlaced)) / vd);
  const cost = CHAIN.map(r => g.roles[r].totalCost);
  const endBacklog = CHAIN.reduce((s, r) => s + g.roles[r].backlog, 0);
  const avgStock = CHAIN.reduce((s, r) => s + mean(g.roles[r].history.map(h => h.stock)), 0);
  const retailerBacklogWeeks = g.roles.retailer.history.filter(h => h.backlog > 0).length / WEEKS;
  return { bw, cost, total: cost.reduce((a, b) => a + b, 0), endBacklog, avgStock, retailerBacklogWeeks, baseline: g.baseline.total };
}

const scen = {
  'Information sharing off (game default)': null,
  'Sharing with Wholesaler only': { infoScope: 'wholesaler' },
  'Sharing with whole chain': { infoScope: 'chain' },
};
const out = { params: { WEEKS, REPS, MEAN, SD }, scenarios: {} };
const paired = {};
for (const [name, iv] of Object.entries(scen)) {
  const runs = [];
  for (let r = 0; r < REPS; r++) runs.push(play(demandSeq(100000 + r), iv));
  paired[name] = runs;
  const s = {};
  CHAIN.forEach((role, i) => { s['bw_' + role] = ci(runs.map(x => x.bw[i])); s['cost_' + role] = ci(runs.map(x => x.cost[i])); });
  s.total = ci(runs.map(x => x.total));
  s.endBacklog = ci(runs.map(x => x.endBacklog));
  s.avgStock = ci(runs.map(x => x.avgStock));
  s.retailerBacklogWeeks = ci(runs.map(x => x.retailerBacklogWeeks));
  s.baselinePassThrough = ci(runs.map(x => x.baseline));
  out.scenarios[name] = s;
}
// paired difference in total cost (sharing minus off), same demand sequences
const off = paired['Information sharing off (game default)'];
out.paired = {};
for (const name of ['Sharing with Wholesaler only', 'Sharing with whole chain']) {
  const d = paired[name].map((x, i) => x.total - off[i].total);
  const share = paired[name].filter((x, i) => x.total < off[i].total).length / REPS;
  out.paired[name] = { meanDiff: ci(d), shareOfGamesCheaper: share };
}

// Deterministic backlog-spiral scenario (same script as analysis/intervention-scenario.js)
const W2 = 16, D2 = 8;
function spiralRun(iv, from) {
  const ra = { facilitator: { id: 'H', name: 'F', isBot: false }, retailer: { id: 'R', name: 'R', isBot: false }, wholesaler: { id: 'B', name: 'W', isBot: true }, distributor: { id: 'B', name: 'D', isBot: true }, manufacturer: { id: 'B', name: 'M', isBot: true } };
  const g = new E.BeerGameEngine({ roleAssignments: ra, totalWeeks: W2 });
  const script = (w, r) => (w <= 2 ? 4 : w <= 6 ? 2 : (r.backlog > 0 ? Math.min(80, 2 * r.backlog + 8) : D2));
  for (let w = 1; w <= W2; w++) {
    if (iv && w === from) g.setInterventions(iv);
    g.processWeek({ facilitator: D2, retailer: script(w, g.roles.retailer) });
  }
  const orders = r => g.roles[r].history.map(h => h.orderPlaced);
  const total = CHAIN.reduce((s, r) => s + g.roles[r].totalCost, 0);
  return { total, retailer: g.roles.retailer.totalCost, peakM: Math.max(...orders('manufacturer').slice(2)), peakD: Math.max(...orders('distributor').slice(2)), peakW: Math.max(...orders('wholesaler').slice(2)) };
}
out.spiral = {
  'No intervention': spiralRun(null),
  'Sharing, Wholesaler only (from week 7)': spiralRun({ infoScope: 'wholesaler' }, 7),
  'Sharing, whole chain (from week 7)': spiralRun({ infoScope: 'chain' }, 7),
  'Order ceiling 12 for 4 weeks (from week 7)': spiralRun({ caps: { retailer: { max: 12, untilWeek: 10 } } }, 7),
  'Ceiling plus whole-chain sharing (from week 7)': spiralRun({ infoScope: 'chain', caps: { retailer: { max: 12, untilWeek: 10 } } }, 7),
};
fs.writeFileSync('out/engine_results.json', JSON.stringify(out, null, 1));
const f = (a) => a[0].toFixed(2) + ' ±' + a[1].toFixed(2);
for (const [n, s] of Object.entries(out.scenarios)) {
  console.log(n);
  console.log('  bw R/W/D/M:', CHAIN.map(r => f(s['bw_' + r])).join(' | '));
  console.log('  total cost', f(s.total), ' end backlog', f(s.endBacklog), ' avg stock', f(s.avgStock), ' retailer backlog weeks', f(s.retailerBacklogWeeks), ' passthrough baseline', f(s.baselinePassThrough));
}
console.log(JSON.stringify(out.paired));
console.log(JSON.stringify(out.spiral));
