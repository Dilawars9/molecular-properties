# Reproduce the density topology comparison

[Chapter 42](../../chapters/07-real-space-analysis-and-bonding/42-density-topology.md) · [Molecular inputs](../../molecules/README.md) · [Reference runner](../../tools/critic2_reference.py)

The occupied RHF/cc-pVDZ orbitals were exported with PySCF 2.15.0 using the `export_wfn` function in Chapter 42. Each control file reads the geometry and density from the same WFN file. The saved files fix the order of atoms, primitives and orbitals. A fresh SCF run may choose different phases or rotate occupied orbitals while leaving the density unchanged.

| System | Wavefunction | Critic2 input | What to inspect |
|:---|:---|:---|:---|
| H₂ | [h2.wfn](h2.wfn) | [h2.cri](h2.cri) | Symmetric saddle and two equal half-spaces |
| Ethene | [ethene.wfn](ethene.wfn) | [ethene.cri](ethene.cri) | Central C–C saddle and four C–H saddles |
| Water dimer | [water-dimer.wfn](water-dimer.wfn) | [water-dimer.cri](water-dimer.cri) | Identify the H···O saddle using its position and low density |
| CO | [co.wfn](co.wfn) | [co.cri](co.cri) | Displaced saddle and unequal basin populations |

With [Critic2 1.7](https://github.com/aoterodelaroza/critic2/releases/tag/1.7) on your path, run the following command from the repository root. Choose a new destination so prior results remain available.

```bash
python tools/critic2_reference.py /tmp/critic2-replay
```

The Python runner uses the standard library and launches each calculation in its own temporary directory. To keep a complete raw report, run `critic2 co.cri co.cro` from this directory. Consult the manuals for the [automatic search](https://aoterodelaroza.github.io/critic2/manual/cpsearch/) and [bisection method](https://aoterodelaroza.github.io/critic2/manual/integrate/).

- [saddles.csv](saddles.csv) contains all twelve bond critical points reported for these four inputs. Positions are in ångström. Density, gradient norm and Laplacian use atomic units. Match coordinates and connectivity across runs because automatic labels may change.
- [basins.csv](basins.csv) gives the integrated electron count and Laplacian per attractor in the two diatomics. Indices here start at one. The notebook's Python atom indices start at zero. Both systems lie on z. Polar orders 320, 640 and 1280 use azimuthal setting 4, with 220 radial nodes and a bisection precision setting of 0.0000001. Use more azimuthal directions for molecules without axial symmetry.

Allow 0.001 electron for the individual populations at the stated resolution. Check the highest-order total against 2 or 14 electrons and inspect the flux residual on each basin. Ethene and the water dimer are used for critical points only. The notebook includes the reference values and runs independently of Critic2.
