// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
import {readFileSync, statSync} from 'node:fs';
import {grade} from './grade.mjs';

const file = process.argv[2];
try {
  if (!file || process.argv.length !== 3) throw Error('Usage: node agents/check.mjs fixtures.json');
  const stat = statSync(file);
  if (!stat.isFile() || stat.size > 16384) throw Error('Expected a regular JSON file up to 16 KiB');
  const result = grade(JSON.parse(readFileSync(file, 'utf8')));
  console.log(JSON.stringify(result));
  if (!result.passed) process.exitCode = 1;
} catch (error) {
  console.error(error instanceof SyntaxError ? 'Invalid JSON' : error.message);
  process.exitCode = 2;
}
