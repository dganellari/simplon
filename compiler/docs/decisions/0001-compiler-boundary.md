# 0001. Share the compiler at the operation boundary

Accepted on 2026-12-16.

## Context

The scalar scale and store layout experiments used separate compiler hooks and
launch guards. Each addressed the same two expert matrix multiplies. Combining
them required a reproducible way to decide which code should run.

## Options and decision

Per-experiment hooks keep each prototype independent but duplicate cache and
fallback logic. A separate serving engine would also take on scheduling, model
loading and attention. Instead, keep the vLLM callable as the fallback and
wrap one operation in a dedicated worker. Compile only during warmup. The
same pipeline runs on recorded IR for offline verification.

## Consequences

A new operation needs its own argument checks and reference outputs. The
compiler stages, cache identity, verified handle preparation and evidence
format are shared. Hardware-specific kernels can enter through the adapter
without changing the scheduler. Start with the pinned GLM shapes. Widen them
only with an explicit legality argument and fresh correctness tests. A result
on the isolated expert computation still needs an independent serving test.
