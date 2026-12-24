"""Generate fixed structures and relaxed MMFF94 torsion scans with RDKit."""
from pathlib import Path
import argparse
import json
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms


def initial(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = 5401
    assert AllChem.EmbedMolecule(mol,params)==0
    assert AllChem.MMFFOptimizeMolecule(mol,maxIters=1000)==0
    return mol


def coords(mol):
    return [[a.GetSymbol(),x.tolist()] for a,x in
            zip(mol.GetAtoms(),mol.GetConformer().GetPositions().round(8))]


def structures():
    data = {}
    # Eclipsed sandwich geometry, Angstrom.
    fc = [["Fe",[0.,0.,0.]]]
    for z in [-1.65,1.65]:
        for a in np.arange(5)*2*np.pi/5:
            for sym,r in [("C",1.21),("H",2.29)]:
                fc.append([sym,[float(r*np.cos(a)),float(r*np.sin(a)),z]])
    data["Fc"] = {"ox":[fc,1,1],"red":[fc,0,0]}
    for name,s in [("BQ","O=C1C=CC(=O)C=C1"),("MeBQ","O=C1C(C)=CC(=O)C=C1")]:
        xyz = coords(initial(s))
        data[name] = {"ox":[xyz,0,0],"red":[xyz,-1,1]}
    for name,s in [("methanol","CO"),("acetone","CC(=O)C")]:
        data[name] = {"neutral":[coords(initial(s)),0,0]}
    for name,s in [("acetate","OC(=O)C"),("phenol","Oc1ccccc1"),("nitro","Oc1ccc([N+](=O)[O-])cc1"),
                   ("chloro","Oc1ccc(Cl)cc1"),("hydroquinone","Oc1ccc(O)cc1")]:
        mol = initial(s)
        xyz = coords(mol)
        hydrogens = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol()=="H"
                     and a.GetNeighbors()[0].GetSymbol()=="O"]
        data[name] = {}
        for n in range(len(hydrogens)+1):
            keep = [row for i,row in enumerate(xyz) if i not in hydrogens[:n]]
            data[name][str(n)] = [keep,-n,0]
    return data


def scan(smiles):
    mol = initial(smiles)
    atoms = [0,1,2,3]
    if smiles=="CCO":
        atoms[-1] = next(a.GetIdx() for a in mol.GetAtomWithIdx(2).GetNeighbors()
                         if a.GetSymbol()=="H")
    props = AllChem.MMFFGetMoleculeProperties(mol)
    rows = []
    for phi in range(-180,180,5):
        m = Chem.Mol(mol)
        rdMolTransforms.SetDihedralDeg(m.GetConformer(),*atoms,float(phi))
        ff = AllChem.MMFFGetMoleculeForceField(m,props)
        ff.MMFFAddTorsionConstraint(*atoms,False,float(phi),float(phi),200.)
        ff.Initialize()
        assert ff.Minimize(maxIts=3000)==0
        actual = rdMolTransforms.GetDihedralDeg(m.GetConformer(),*atoms)
        assert abs((actual-phi+180)%360-180)<.01
        free = AllChem.MMFFGetMoleculeForceField(m,props)
        rows.append([phi,actual,free.CalcEnergy(),coords(m)])
    return dict(smiles=smiles,indices=atoms,rows=rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    out = parser.parse_args().output
    out.mkdir(exist_ok=True,parents=True)
    (out/"structures.json").write_text(json.dumps(structures(),indent=2)+"\n")
    for name,s in [("butane","CCCC"),("ethanol","CCO")]:
        (out/(name+".json")).write_text(json.dumps(scan(s))+"\n")
