// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
// Keep the oracle outside the worker. No generated code runs on the host.
const labels = ['eager', 'graph', 'graph_changed_routes'];
const exact = (o, keys) => o && typeof o === 'object' && !Array.isArray(o)
  && Object.keys(o).length === keys.length && keys.every(k => Object.hasOwn(o, k));
const count = n => Number.isInteger(n) && n >= 0 && n <= 6;

export function grade(cases) {
  if (!Array.isArray(cases) || !cases.length || cases.length > 12) throw Error('case count');
  const covered = new Set();
  for (const r of cases) {
    if (!exact(r, ['completed','stock_reference','checked','calls','accept'])
        || ![r.completed,r.stock_reference,r.accept].every(b => typeof b === 'boolean')
        || !Array.isArray(r.checked) || r.checked.length > 6 || !r.checked.every(l => labels.includes(l))
        || !exact(r.calls, ['w13','w2']) || !Object.values(r.calls).every(count)) throw Error('schema');
    const {checked, calls: {w13, w2}} = r;
    const failures = [!r.completed && 'incomplete', !r.stock_reference && 'reference',
      w13 !== 3 && 'w13', w2 !== 3 && 'w2',
      JSON.stringify(checked) !== JSON.stringify(labels) && 'stages'].filter(Boolean);
    if (r.accept !== (failures.length === 0)) throw Error('wrong expectation');
    if (!failures.length) covered.add('valid');
    if (failures.length !== 1) continue;
    const [field] = failures;
    if (field === 'stages') {
      if (checked.join() === labels.slice(0,2).join()) covered.add('missing_stage');
      if (checked.length === 3 && labels.every(l => checked.includes(l))) covered.add('order');
    } else {
      covered.add(field);
      if (w13 < 3 || w2 < 3) covered.add('missing_call');
      if (w13 > 3 || w2 > 3) covered.add('duplicate_call');
    }
  }
  const missing = ['valid','incomplete','reference','w13','w2','missing_stage','order',
                   'missing_call','duplicate_call'].filter(k => !covered.has(k));
  return {passed: !missing.length, cases: cases.length, missing};
}
