# Theory and conventions

[Learning guide](LEARNING.md) · [Numerical kernels](src/molprops/core.py) · [Worked calculations](chapters/README.md)

## 1. Which space does each index live in?

| Symbol | Array shape | Meaning |
|---|---|---|
| C | K × L | MO coefficients, basis functions down rows |
| S, D | K × K | AO overlap and density in the original nonorthogonal basis |
| A | G × K | Values of K AOs at G points |
| r | 3 × K × K | Position integrals with Cartesian axis first |
| g | L × L × L × L | Chemists' two-electron integrals, grouped by electron |
| Γ | L × L × L × L | Ordered pairs in the same contraction order as g |
| Q, Ω | 3 × 3 and 3 × 3 × 3 | Traceless moments in the laboratory frame |

In Chapter 03 only, U is the AO-to-MO matrix and C is the two-electron amplitude array. The basis functions in the examples are real. Use a conjugate transpose for complex orbitals. The small pair solver assumes real amplitudes and a two-electron singlet.

```math
C^\dagger S C=I,\qquad D=C\,\mathrm{diag}(f)\,C^\dagger,\qquad N=\mathrm{Tr}(DS).
```

An AO operator already contains the overlap of bra and ket with its kernel. The identity operator has AO integrals S. A one-electron property has contraction Tr(DA) with its own matrix A. To obtain natural occupations from an AO density, diagonalize the Hermitian matrix below in a linearly independent space. The reduced matrices in Chapter 03 are already in orthonormal orbitals.

```math
\widetilde D=S^{1/2}DS^{1/2},\qquad \mathrm{Tr}(\widetilde D)=N.
```

## 2. Decide whether a property is a derivative

A positive field points in the direction of force on a positive charge. The total energy includes the nuclei. Its first derivative gives the negative dipole, and its second derivative gives the negative static polarizability at fixed geometry.

```math
E(\mathbf F)=E_0-\sum_i\mu_i F_i-\frac12\sum_{ij}\alpha_{ij}F_iF_j+O(\|\mathbf F\|^3).
```

The first derivative at a stationary state can avoid explicit orbital derivatives. The second generally requires orbital relaxation. A nuclear displacement also changes atom-centered functions. For a normalized one-electron eigenpair with moving overlap, use

```math
\frac{d\epsilon}{dR}=c^\dagger\left(\frac{dh}{dR}-\epsilon\frac{dS}{dR}\right)c .
```

Add the nuclear slope to get a total gradient. Negate the gradient to obtain a force. See [Chapter 05](chapters/01-foundations/05-perturbation-theory.md) and [Chapter 06](chapters/01-foundations/06-stationarity.md).

## 3. Keep the axes and the origin explicit

Active rotations act on column vectors on the left. For a row table of coordinates use `xyz @ U.T`. Shifting the expansion origin by a changes every source coordinate to x − a. These are different operations.

```math
\mu_{\rm rot}=U\mu,\quad Q_{\rm rot}=UQU^{\mathsf T},\quad
\mu_{\rm shift}=\mu-qa,\quad
Q=\frac{3M-I\,\mathrm{Tr}(M)}2 .
```

Use signed charge moments. Electronic number density is positive. Its contribution to the electric moments has a minus sign. Nuclear charges here correspond to all-electron models. All units below are atomic unless marked otherwise.

| Quantity | Atomic unit | Common mistake |
|---|---|---|
| Position | bohr | Reading `atom_coords()` as ångström |
| Energy | hartree | Comparing electronic energy with total energy |
| Dipole | e bohr ≈ 2.541746 D | Comparing a signed projection with a magnitude |
| Quadrupole | e bohr² | Omitting the half factor or a length conversion |
| Polarizability | e² bohr² per hartree | Confusing clamped nuclei with a relaxed geometry |
| Force | hartree per bohr | Using the sign of the gradient |

See [Chapter 04](chapters/01-foundations/04-frames-and-origins.md) for the symmetry tests and [Chapter 08](chapters/02-electrostatics/08-higher-moments.md) for a physical check using the potential.

## 4. From a field to an interaction

Moving a probe P at fixed density measures a spatial derivative. Changing the applied field F at fixed nuclei measures an electronic response. The first involves a three-component gradient. The second uses three columns of dipole changes.

```math
\mathbf E(P)=-\nabla_P V(P),\qquad
\alpha_{ij}=\left.\frac{\partial\mu_i}{\partial F_j}\right|_{F=0}.
```

[Chapter 09](chapters/02-electrostatics/09-potential-and-field.md) evaluates the first quantity by differentiating the Coulomb operator. [Chapter 10](chapters/02-electrostatics/10-distributed-multipoles.md) approximates its source by distributed moments. To translate local dipoles to the common origin retain both terms in the sum below.

```math
\mu=\sum_A(q_A R_A+p_A).
```

[Chapter 11](chapters/02-electrostatics/11-static-polarizability.md) calculates the response of one isolated molecule. For a pair with isolated response blocks A, off-diagonal dipolar coupling B and permanent fields f, [Chapter 12](chapters/02-electrostatics/12-induction.md) solves

```math
K=A^{-1}-B,\qquad Kp=f,\qquad U_{\min}=-\tfrac12p^{\mathsf T}f .
```

The final equality assumes positive definite stiffness K. An invertible K guarantees a unique stationary point but does not ensure a minimum. Test the smallest eigenvalue as well as the residual. The energy above excludes permanent electrostatics and deformation of nuclear geometry.

## 5. Which derivative requires orbital response?

For real closed-shell orbitals let O and V hold occupied and virtual columns. Store a response amplitude in row i, column a. The independent pair index is i times the virtual count plus a. Each perturbation contributes a column to B. With zero metric derivative the unknown rotation X and the derivative of a scalar target obey

```math
H X=-B,\qquad T'=t+g^{\mathsf T}X=t-z^{\mathsf T}B,\qquad H^{\mathsf T}z=g .
```

Here g is the target gradient with respect to orbital rotations and t is its explicit partial derivative. H denotes the response matrix, distinct from the nuclear Cartesian Hessian K. For a field perturbation B contains position integrals in the occupied–virtual block. The static polarizability is obtained by contracting the induced density with the dipole operator.

| Question | Appropriate calculation | Main failure to test |
|---|---|---|
| How large a field is weak enough? | [Generate a numerical derivative](chapters/03-response-and-derivatives/13-numerical-differentiation.md) | Noise amplification and changing electronic states |
| How does the density relax? | Solve [CPHF](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) or [CPKS](chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md) | Exchange permutations, occupation factors and omitted kernel derivatives |
| How sensitive is one observable to many operators? | Solve [one adjoint equation](chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md) | Wrong transpose or missing explicit derivative |
| Which way do the nuclei move? | Compute [the negative stationary energy gradient](chapters/03-response-and-derivatives/17-analytical-forces.md) | Moving basis and quadrature terms |
| How does a nuclear displacement change another force? | Build [the Cartesian Hessian](chapters/03-response-and-derivatives/18-cartesian-hessians.md) | Mixed atom and axis indexing, missing relaxation and nonstationary rotational residuals |

For a nuclear displacement the AO overlap derivative fixes the symmetric occupied part of the orbital response. At fixed metric this term vanishes. At moving geometry it contributes to the density derivative and changes the driving term in the virtual equations.

```math
O_y=O U_y+V X_y^{\mathsf T},\qquad
U_y=-\tfrac12 O^{\mathsf T}S_y O,\qquad
D_y=2(O_yO^{\mathsf T}+OO_y^{\mathsf T}).
```

Translating all nuclei together leaves an isolated molecular energy unchanged. A rotation also rotates its gradient. This is why the three translational directions can be checked everywhere, whereas the full rotational null-space test belongs at a stationary geometry.

## From a Cartesian force constant to a spectral area

[19 · Normal modes](chapters/04-vibrations-and-spectra/19-harmonic-modes.md) · [20 · Isotopes](chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md)

Let M repeat each isotope mass three times. Let B span the complement of the mass-weighted translations and rotations. Use the Hessian K of the **total** electronic plus nuclear repulsion energy at a stationary point.

```math
B^T M^{-1/2} K M^{-1/2} B V=V\Lambda,\quad
D=M^{-1/2}BV,\qquad D^T M D=I,\qquad \Delta R=Dq.
```

The Cartesian columns D have inverse square root mass units. Their signs and bases within degenerate blocks are arbitrary. For isotope substitution, reuse K and rebuild M, the center of mass and B. To compare degenerate clusters compute principal angles after putting both in the same metric.

[21 · Infrared](chapters/04-vibrations-and-spectra/21-infrared-intensities.md) · [22 · Raman](chapters/04-vibrations-and-spectra/22-raman-activities.md)

```math
g_{is}=\sum_{Ak}\frac{\partial\mu_i}{\partial R_{Ak}}D_{Ak,s},\quad
R_{ijs}=\sum_{Ak}\frac{\partial\alpha_{ij}}{\partial R_{Ak}}D_{Ak,s}.
```

The first contraction takes a 3 by 3N derivative into a three-vector per vibration. The second makes a symmetric matrix per vibration in the static limit. Inverting the sign of one D column reverses both derivatives. Infrared intensity and rotationally averaged Raman activity are quadratic, so both survive that phase choice. For a degenerate set, sum the strengths before comparing with an unresolved band.

[23 · Profiles](chapters/04-vibrations-and-spectra/23-spectral-lineshapes.md) · [24 · Resonances](chapters/04-vibrations-and-spectra/24-anharmonicity-and-resonances.md)

A unit-area line profile changes the distribution in frequency while retaining integrated strength. A resonance instead changes the states. If a real orthogonal U diagonalizes an interacting block, transform transition amplitudes before forming areas.

```math
U^T H U=\mathrm{diag}(E_i),\qquad a'=U^Ta,\qquad
\sum_i |a'_i|^2=\sum_i |a_i|^2.
```

The sum rule refers to squared amplitudes before energy-dependent factors. It is distinct from conservation of area under convolution. A useful diagnostic is to test each operation separately.
