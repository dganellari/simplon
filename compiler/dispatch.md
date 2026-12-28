# Selecting expert decode schedules

The offline selector in `simplon.dispatch` takes measured, paired CUDA
timings from each tensor-parallel worker. The calling experiment must
verify source identity, actual kernel launches, full decode graph replay,
routing and byte-exact local outputs before admitting a schedule to
`RankSamples.exact`. A `Schedule` specifies warp count and pipeline depth.
It does not change the matrix dimensions or the weight layout.

Build a `DecodeSite` from an existing `Workload`, the captured graph width,
the assignment mode and both actual stock launch dictionaries. Include
tile sizes, block counts, memory access flags and stock settings. The
workload's token count is the number of active rows. Preserve the routing
identity in the workload. Use a distinct key for each runtime and source.

```python
from simplon.dispatch import DecodeSite, select

site = DecodeSite.from_launches(workload, graph_rows, assignment, stock_launches)
decision = select(site, paired_rank_samples)
options = decision.compile_options(observed_site)
```

A decision returns the two Triton options for the matching offline
experiment or an empty dictionary to retain stock. A new model revision,
compiler build, layout, assignment, graph width or route sample requires
new evidence. Padded batches are declined. Never install this lookup in
a server request path. It selects a candidate for another experiment.

The two stock measurements must agree within 3% on every rank. Each
candidate must save at least 5% in paired median time and win at least
80% of rounds on every rank. Among passing choices the selector minimizes
the worst rank's median ratio. Re-run the same workloads on a separate
build to test transfer. A matching choice on both builds does not imply
equal elapsed time or a service throughput improvement.

## Planning an isolated graph capture

For an experiment with a fixed set of active request counts, call
`capture_options(target, active_counts, samples)` before graph capture.
The target describes the stock launch pair at full physical width with
routing set to `"unrouted"`. Each sample supplies a measured site and
its rank timings, with a routing identifier derived from actual assignments.
Include only verified, byte-exact candidates. Pass every sample from the
predeclared experiment, including failed candidates with no exact timings.

The planner requires four or more distinct routing samples for each
active count, including the full width. Every sample must choose the
same schedule. The target must match every field except routing and active
count. Missing coverage or disagreement returns no overrides.

Once captured, a graph also serves padded batches. The caller must restrict
replay to the declared counts or retain a separate stock graph for other
batches. This interface is for closed experiments. The single-snapshot
selector still declines padding and requires the original routing identity.
