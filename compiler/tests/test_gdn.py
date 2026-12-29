# SPDX-License-Identifier: BSD-3-Clause
import ast
from itertools import product
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from simplon.gdn import STAGES, _rewrite, specialize, workspace_rows


class TestShortPrefill(unittest.TestCase):
    def test_same_total_different_partition(self):
        self.assertEqual(workspace_rows([64,112],176,2,128),3)
        self.assertEqual(workspace_rows([47,129],176,2,128),0)
        self.assertEqual(workspace_rows([48,128],176,2,128),3)
        for args in (([],0,0,64),([0,5],5,2,64),([4],4,2,64),
                     ([4],5,1,64),([4],4,1,65),([True],1,1,64)):
            self.assertEqual(workspace_rows(*args),0)

    def test_chunk_indices_fit(self):
        for chunk in (64,128,192):
            for lengths in product((1,2,63,64,65,112,128,129,192,193),repeat=4):
                size=workspace_rows(lengths,sum(lengths),len(lengths),chunk)
                self.assertEqual(bool(size),all(n<=chunk for n in lengths))
                if size:
                    for i in range(len(lengths)):
                        self.assertLess(i+(sum(lengths[:i])-i)//chunk,size)

    def test_rewrite_preserves_outer_calls(self):
        a,b,c,d=STAGES
        f=ast.parse(f"def f():\n t={a}()\n x,y={b}(t)\n fixed_state={c}(x,y)\n {d}(t,fixed_state)").body[0]
        before=list(map(ast.dump,f.body))
        fn=_rewrite(f).body[0]
        self.assertEqual(before,[ast.dump(n) for n in (fn.body[0],*fn.body[2].body,fn.body[-1])])
        with self.assertRaises(ValueError):
            _rewrite(fn)

    def test_source_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"cp.py"
            p.write_text("raise AssertionError()")
            with self.assertRaisesRegex(ValueError,"Unsupported"):
                specialize(SimpleNamespace(__file__=str(p)),lambda *a:None)
