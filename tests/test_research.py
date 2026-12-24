"""Protect discovery, reference provenance and signed cross-engine checks."""
import ast
import copy
import json
from pathlib import Path
import re
import tempfile
import unittest
from urllib.parse import unquote

import numpy as np
from numpy.testing import assert_allclose

from molprops import axial_stencil
from tools import catalog, evidence, replay, tensor_panel as panel

ROOT = catalog.ROOT


def read(name):
    return json.loads((panel.ROOT/name).read_text())


class ResearchTests(unittest.TestCase):
    def test_search(self):
        rows = catalog.records()
        def search(**kw):
            return [r["number"] for r in rows if catalog.matches(r,**kw)]
        self.assertEqual(search(molecule="water",method="PBE0"),["15"])
        self.assertEqual(search(molecule="O2",multiplicity=3),["02"])
        self.assertEqual(search(molecule="water",multiplicity=3),[])
        self.assertEqual(search(molecule="fluoride",charge=-1),["58"])
        self.assertEqual(search(molecule="ferrocene",charge=-1),[])
        self.assertNotIn("08",search(molecule="CO"))
        self.assertEqual({r["evidence"] for r in rows},set("ADLIE"))
        self.assertTrue(all(r["prerequisites"] for r in rows[1:]))

    def test_routes_and_dois(self):
        rows = catalog.records()
        bib = (ROOT/"REFERENCES.bib").read_text().lower()
        indices = [(ROOT/p).read_text() for p in ("README.md","LEARNING.md","INDEX.md",
                                                    "chapters/README.md","notebooks/README.md")]
        for i,r in enumerate(rows):
            with self.subTest(chapter=r["number"]):
                for text in indices:
                    self.assertIn(r["path"],text)
                    self.assertIn(catalog.COLAB+r["book"],text)
                page = (ROOT/r["path"]).read_text()
                for neighbor in (i-1,i+1):
                    if 0<=neighbor<len(rows):
                        self.assertTrue(rows[neighbor]["path"] in page,rows[neighbor]["number"])
                for doi in re.findall(r"\]\(https?://(?:dx\.)?doi.org/([^)]+)\)",page,re.I):
                    self.assertIn(unquote(doi).lower(),bib)

    def test_shards(self):
        paths = sorted((ROOT/"notebooks").glob("*.ipynb"))
        self.assertEqual(sorted(p.name[:2] for p in paths),sorted(replay.CASES))
        groups = [replay.shard(paths,i,4) for i in range(1,5)]
        self.assertEqual(sorted(sum(groups,[])),paths)
        self.assertEqual([len(g) for g in groups],[15]*4)
        for n,k in [(0,4),(1,0),(5,4),(1,61)]:
            with self.assertRaises(ValueError):
                replay.shard(paths,n,k)

    def test_archived_evidence(self):
        self.assertEqual(evidence.evidence(),json.loads((ROOT/"data/evidence.json").read_text()))
        self.assertEqual(evidence.residuals(),read("residuals.json"))

    def test_gas_sources(self):
        data = json.loads((ROOT/"data/gas.json").read_text())
        book = json.loads(next((ROOT/"notebooks").glob("59-*.ipynb")).read_text())
        cell = next("".join(c["source"]) for c in book["cells"] if "def target(" in "".join(c["source"]))
        tree = ast.parse(cell)
        coeff = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                     and ast.unparse(n.targets[0])=="coeff")
        temps = next(ast.literal_eval(n.value.args[0]) for n in tree.body if isinstance(n,ast.Assign)
                     and ast.unparse(n.targets[0])=="temps")
        values = next(ast.literal_eval(n) for n in ast.walk(tree) if isinstance(n,ast.Dict)
                      and n.keys and isinstance(n.keys[0],ast.Constant) and n.keys[0].value==500)
        self.assertEqual(temps,data["temperatures_K"])
        for name,rec in data["records"].items():
            self.assertIn(rec["source"],str(book))
            if "ABCDE" in rec:
                self.assertEqual(rec["ABCDE"],coeff[name])
            else:
                self.assertEqual(rec["Cp"],[values[t] for t in temps])

    def test_field_records_and_sign(self):
        h = read("inputs.json")["step"]
        for name,r in read("psi4.json")["records"].items():
            with self.subTest(system=name):
                assert_allclose(panel.slopes(r["dipoles"],h),r["alpha_z"],atol=1.e-12,rtol=0)
                assert_allclose(r["dipoles"][0],r["mu"],atol=0,rtol=0)
                mu,alpha = axial_stencil(r["energies"],h)[-1]
                self.assertAlmostEqual(mu,r["mu"][2],delta=2.e-6)
                self.assertAlmostEqual(alpha,r["alpha_z"][2],delta=3.e-5)

    def test_rotation_and_reflection(self):
        table = read("pyscf.json")["records"]
        c,s = np.cos(np.deg2rad(31)),np.sin(np.deg2rad(31))
        rot = np.array([[c,0,s],[0,1,0],[-s,0,c]])
        for x,y,U in [("H2O","H2O-31deg",rot),("CO","CO-31deg",rot),
                      ("epoxide","mirror",np.diag([-1,1,1]))]:
            assert_allclose(U@table[x]["mu"],table[y]["mu"],atol=2.e-6,rtol=0)
            assert_allclose(U@table[x]["alpha"]@U.T,table[y]["alpha"],atol=3.e-5,rtol=0)

    def test_basis_variant(self):
        from pyscf import gto
        spec = read("inputs.json")
        li = gto.basis.load("cc-pvdz","Li")
        self.assertEqual(li[-1],[2,[.1239,1.]])
        li[-1][1][0] = .1144
        reverse = panel.pyscf_case(spec["cases"]["LiH"],dict(spec,basis={"Li":li,"H":"cc-pvdz"}))
        default = read("pyscf.json")["records"]["LiH"]
        original = read("psi4.json")["records"]["LiH"]["name_only"]
        self.assertEqual(default["nao"],reverse["nao"])
        for key,tol in spec["thresholds"].items():
            self.assertGreater(abs(original[key][2]-default[key][2]),tol)
            assert_allclose(reverse[key],original[key],atol=tol,rtol=0)

    def test_invalid_panels(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/"prediction.json"
            good = read("pyscf.json")
            for change in (lambda a:a.update(inputs_sha256="edited"),
                           lambda a:a["records"].pop("OH"),
                           lambda a:a["records"]["LiH"]["mu"].__setitem__(2,-a["records"]["LiH"]["mu"][2])):
                data = copy.deepcopy(good)
                change(data)
                p.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    panel.compare(p,panel.ROOT/"psi4.json")
