# Forwarding recurrent inputs in MLIR

This standalone experiment moves the optimization boundary before a kernel
launch. A Triton pass on the consumer alone cannot delete copies already
issued by its caller. The optimizer here sees a normalized input region
and a declaration for a stride-aware consumer. It has no serving hook.

`region.py` imports two row-major BF16 projections into the standard MLIR
function and memory-reference dialects. It models five logical copies,
regardless of how a backend might pack or concatenate buffers. The call
takes query, key, value and gates A and B. B precedes A in storage.
This is a hand-specified importer, not a reconstruction of application IR
from a GPU trace.

`--simplon-forward-gdn-views` proves that every temporary has one copy-in,
one cast for the single call and one release. It replaces the five cast
inputs with the source views. Offsets and row strides travel in the
descriptors. The five allocations, copies and releases disappear together.
An opaque operation, unexpected use, unsupported stride or extra parameter
contract leaves the function unchanged.

## Trust boundary

The frontend must establish the mixed non-speculative call, correct state
mapping, source lifetime and stability through the read on the ordered
stream. Only attach the two markers to a verified implementation of
`simplon_gdn_read_v1`. Its inputs are read-only, writes go to disjoint
storage, and it cannot observe pointer identity, retain addresses or require
stronger alignment. These semantics are assumed, not inferred. The pass
does not legalize arbitrary user annotations or a different kernel.

The native check links a CPU test consumer after optimization. It checks
the raw BF16 bits of every logical element of all five inputs against
independently computed addresses for both implementations. It neither
executes the recurrence nor checks GPU performance. The tool is separate
from the Triton driver and requires no Triton installation.

## Reproduce

Use Python 3.10+ and LLVM/MLIR 19 with shared libraries, clang++, mlir-opt,
mlir-cpu-runner and the C runner utilities. Run in this directory.

```sh
export LLVM_PREFIX="$(llvm-config --prefix)"
work=$(mktemp -d)
export GDN_OPT="$work/gdn-opt"
bash build.sh "$GDN_OPT"
python3 -B -m unittest -v test_views
python3 -B native.py "$GDN_OPT" "$LLVM_PREFIX"
python3 -B -c 'from region import Region; print(Region(13,16,24,3).module())' \
    | "$GDN_OPT" --simplon-forward-gdn-views --verify-each
```

The only build artifact needed by these commands is `$GDN_OPT`.
A live backend would still need to bind the actual device consumer, check
the launch contract before capture, compare the state pool and subsequent
tokens, and retain the original dispatch on any guard failure.
