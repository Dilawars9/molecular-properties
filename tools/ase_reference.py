"""Independent ideal-gas checks for Chapter 49, using ASE 3.30.0."""
import json
from pathlib import Path
from ase import Atoms,units
from ase.thermochemistry import IdealGasThermo
import numpy as np

data = json.loads((Path(__file__).resolve().parents[1]/"molecules/thermochemistry/gas.json").read_text())
for name,shape in [("N2","linear"),("H2O","nonlinear")]:
    item = data[name]
    symbols,R = zip(*item["atoms"])
    atoms = Atoms(symbols,positions=np.array(R)*units.Bohr,masses=item["masses"])
    m = IdealGasThermo(vib_energies=np.array(item["freq"])*units.invcm,
                       geometry=shape,atoms=atoms,symmetrynumber=2,spin=0,potentialenergy=0.)
    for T in [298.15,700.]:
        S = m.get_entropy(T,1.e5,verbose=False)
        G = m.get_gibbs_energy(T,1.e5,verbose=False)
        print(name,T,"S (J/mol/K), G-Eel (kJ/mol)",S*units.mol/units.J,G*units.mol/units.kJ)
