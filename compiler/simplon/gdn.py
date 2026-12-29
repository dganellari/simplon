# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Specialize the host launch sequence of FlashInfer's SM90 GDN prefill."""
import ast
from hashlib import sha256
from pathlib import Path
from types import CodeType, FunctionType

SOURCE = "e99b237f2ffd9c5b1b2589568760fe597625a308ae662eb455507861e7e2c68c"
ENTRY = "cp_delta_rule_dsl_sm90"
STAGES = tuple(f"cp_delta_rule_{s}_dsl_sm90" for s in
               ("t_precompute", "mn_precompute", "fixup", "prefill"))


def workspace_rows(lengths, total, sequences, chunk):
    """Require actual host lengths for this call, in the same units as cu_seqlens."""
    if (type(chunk) is not int or chunk <= 0 or chunk % 64 or not lengths
            or len(lengths) != sequences
            or any(type(n) is not int or not 0 < n <= chunk for n in lengths)
            or sum(lengths) != total):
        return 0
    # Match FlashInfer's allocation bound, including holes between sequences.
    return sequences + (total - sequences) // chunk


def _rewrite(fn):
    # The producer and its consumer must stay together on the fallback path.
    t, mn, fix, final = fn.body[-4:]
    def call_name(node):
        return node.value.func.id if isinstance(node, (ast.Assign, ast.Expr)) and (
            isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)) else None

    if (tuple(map(call_name, (t, mn, fix, final))) != STAGES
            or not isinstance(fix, ast.Assign) or fix.targets[0].id != "fixed_state"):
        raise ValueError("Unexpected GDN launch sequence")
    guard = ast.parse(
        "fixed_state = _simplon_workspace(total_seqlen, num_seqs, cp_chunk_len, "
        "num_sab_heads, d, q, cu_seqlens, initial_state, state, state_indices, "
        "state_checkpoints, checkpoint_cu_starts, checkpoint_every_n_tokens)\n"
        "if fixed_state is None:\n    pass"
    ).body
    guard[1].body = [mn, fix]
    fn.body[-3:-1] = guard
    return ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))


def specialize(module, workspace):
    """Compile only a verified wrapper. The underlying device programs are unchanged.

    The caller owns a per-worker workspace and supplies a fresh guard for each
    step. Returning None retains both original stages. Never retry after launch.
    """
    path = Path(module.__file__)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Unsupported FlashInfer source")
    original = getattr(module, ENTRY)
    if original.__globals__ is not vars(module) or original.__closure__:
        raise ValueError("Unexpected FlashInfer binding")
    fn, = (n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == ENTRY)
    tree = _rewrite(fn)
    compiled = compile(tree, str(path), "exec", dont_inherit=True)
    # Construct just the function, without executing module initialization again.
    code, = (c for c in compiled.co_consts if isinstance(c, CodeType) and c.co_name == ENTRY)
    namespace = dict(vars(module), _simplon_workspace=workspace)
    variant = FunctionType(code, namespace, ENTRY, original.__defaults__)
    variant.__kwdefaults__ = original.__kwdefaults__
    return variant
