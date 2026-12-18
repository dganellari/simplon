// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
import {mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';

import {test} from 'node:test';
import assert from 'node:assert/strict';
import {grade} from './grade.mjs';

const good = {
  completed: true, stock_reference: true, calls: {w13: 3, w2: 3},
  checked: ['eager', 'graph', 'graph_changed_routes'], accept: true
};
const failures = [
  {completed: false}, {stock_reference: false},
  {calls: {w13: 2, w2: 3}}, {calls: {w13: 3, w2: 4}},
  {checked: good.checked.slice(0, 2)}, {checked: [...good.checked].reverse()}
];
const cases = [good, ...failures.map(diff => ({...good, ...diff, accept: false}))];

test('the suite must isolate each failure', () => {
  assert.ok(grade(cases).passed);
  for (const record of cases)
    assert.equal(grade(cases.filter(c => c !== record)).passed, false);
  const combined = {...good, completed: false, stock_reference: false, accept: false};
  assert.deepEqual(grade([good, combined, ...cases.slice(3)]).missing, ['incomplete', 'reference']);
});

test('reject false labels, invalid field types and unknown keys', () => {
  assert.throws(() => grade([{...good, accept: false}]), /wrong expectation/);
  assert.throws(() => grade([{...good, calls: {w13: "3", w2: 3}}]), /schema/);
  assert.throws(() => grade([{...good, extra: true}]), /schema/);
});

test('command reports success, insufficient coverage and malformed input separately', t => {
  const dir = mkdtempSync(join(tmpdir(), 'scale-cases-'));
  t.after(() => rmSync(dir, {recursive: true, force: true}));
  const file = join(dir, 'fixture.json');
  const cmd = fileURLToPath(new URL('check.mjs', import.meta.url));
  for (const [input, status] of [[JSON.stringify(cases), 0], [JSON.stringify([good]), 1],
                                  ['[', 2], [' '.repeat(16385), 2]]) {
    writeFileSync(file, input);
    const run = spawnSync(process.execPath, [cmd, file], {encoding: 'utf8'});
    assert.equal(run.status, status, run.stderr);
    if (status !== 2) assert.equal(JSON.parse(run.stdout).passed, status === 0);
  }
});
