# Conventions for molecular properties

[Find a property](INDEX.md) · [Full derivations](THEORY.md) · [Geometry records](molecules/README.md) · [Numerical examples](benchmarks/README.md)

## Before comparing two numbers

Record atom order, coordinates, **units**, charge, multiplicity, electronic state and axes. Keep isotope masses for nuclear motion. Water in the [rotation example](examples/README.md) lies in the xz plane with the two hydrogens toward positive z. CO in Chapters 01 and 13 has a 1.1282 Å bond. Chapter 55 uses 1.128 Å. Align the bond lengths before assigning a discrepancy to correlation. Check basis exponents and spherical versus Cartesian functions even when the AO counts match.

## From orbitals to a dipole

The orbital matrix has AO rows and MO columns. Use occupations once. For a spin-summed density in a nonorthogonal basis,

```math
D=C\,\mathrm{diag}(n_p) C^\dagger,\qquad N=\mathrm{Tr}(DS),\qquad
\mu_i=\sum_A Z_A(R_{Ai}-O_i)-\mathrm{Tr}(D r_i^O).
```

Here the position integrals measure from origin O in bohr. Coordinates passed to PySCF can use ångström if declared. Use bohr inside the contraction. The dipole in atomic units is in e bohr. Moving the origin by a vector a changes the components by −Q a for net charge Q. Translating the nuclei and electrons by a at fixed origin gives the opposite change. For unrestricted states use the sum of alpha and beta densities for charge and their difference for spin. PySCF spin counts excess alpha electrons. For a highest-weight state the multiplicity is that count plus one.

## Fields, axes and indices

For a physical static field F along z,

```math
E(F)=E(0)-\mu_z F-\frac{\alpha_{zz}}{2}F^2
-\frac{\beta_{zzz}}{6}F^3-\frac{\gamma_{zzzz}}{24}F^4+\cdots,\qquad
\alpha_{ij}=\frac{\partial\mu_i}{\partial F_j}.
```

The electronic one-particle operator gains +Fz. Include the nuclear field energy when using total slopes. Pair each field with its negative before removing odd terms. Compare step sizes and SCF convergence. An energy coefficient of order four must be multiplied by −24 to obtain the derivative convention in Chapter 34.

An active orthogonal transformation R acts on column vectors. A dipole becomes Rμ and a polarizability becomes RαRᵀ. A magnetic dipole also picks up det(R). In the [signed comparison](benchmarks/tensors/README.md), the z column means xz, yz, zz with the field held in the lab. In Chapter 14 an occupied–virtual pair occupies row i × nvirtual + a using zero-based indices. The three right-hand sides use x, y, z order.

## Response and spectra

- **Magnetism.** State the gauge and origin. Test translations before interpreting a small difference. Keep absolute shielding separate from a shift relative to a named reference, with units in ppm. See [magnetic derivatives](THEORY.md#which-two-magnetic-perturbations-are-being-differentiated).
- **Light.** With time dependence exp(−iωt), the damped response uses the complex argument ω + iη. In atomic units ℏ = 1. Convert photon energies before solving. Name all input and output frequencies. A static derivative and a harmonic amplitude can carry different factorials. State whether a plotted width is a full width or half width.
- **States and modes.** Check overlaps before comparing roots at displaced geometries. Compare projectors or summed strengths across a degenerate group. The CIS helpers in Chapters 43–47 use real coefficients. An arbitrary complex phase needs a consistent conjugation convention throughout.
- **Thermochemistry.** Record T, pressure or standard concentration, phase, solvent model and reference electrode where needed. Keep the standard-state correction separate from the electronic energy. Group repeated temperatures from one evaluation together in validation.
