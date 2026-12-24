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

## Which two magnetic perturbations are being differentiated?

[25 · Magnetic response](chapters/05-magnetic-response/25-magnetic-gauge.md) · [26 · Magnetizability](chapters/05-magnetic-response/26-magnetizability.md) · [27 · Shielding](chapters/05-magnetic-response/27-nuclear-shielding.md)

For the closed-shell orbital examples expand the energy using applied flux density B and nuclear magnetic moments. The bare nuclear Zeeman term is displayed separately. The last term represents an **indirect** interaction for one pair.

```math
E=E_0-\tfrac12 B^T\xi B-\sum_A B^T m_A+
\sum_A B^T\sigma_A m_A+m_A^T K_{AB}m_B+\cdots.
```

| Variables | Derivative | Reading |
|---|---|---|
| Applied field twice | Negative of the magnetizability | The energy curvature is positive along a diamagnetic axis. |
| Field and one nuclear moment | Electronic shielding after removing the bare nuclear term | Project along a field direction or take one third of the trace. |
| Two different nuclear moments | Reduced coupling | Supply the two isotope factors and convert energy to frequency before quoting J in Hz. |

At a real RHF reference write the field derivative of occupied coefficients as $iCU$. Orbital orthonormality fixes its occupied skew part. The induced spatial density is imaginary and has zero diagonal. The Hartree response vanishes while the exchange response remains. In a spin perturbation the opposite spin-density changes also cancel in the Hartree term, but now the separate spatial density derivatives are symmetric. Consequently the two exchange contractions change relative sign.

```math
L^\pm_{ai,bj}=(\epsilon_a-\epsilon_i)\delta_{ab}\delta_{ij}
-(ab|ij)\mp(aj|ib).
```

[28 · Chemical shifts](chapters/05-magnetic-response/28-chemical-shifts.md) · [29 · Spin coupling](chapters/05-magnetic-response/29-spin-spin-couplings.md) · [30 · EPR](chapters/05-magnetic-response/30-electron-paramagnetic-resonance.md)

Shifts require a reference for the same isotope. Rapid interconversion averages frequencies with thermodynamic populations. Couplings require a signed product of nuclear g factors. Hyperfine interactions instead couple a nuclear spin to an **electron** spin. In Chapter 30 magnetic fields are in tesla, hyperfine constants in MHz and spin matrices dimensionless.

```math
H_\mathrm{EPR}/h=(\mu_B/h)B^T g S-\sum_A(g_A\mu_N/h)B^T I_A+\sum_A S^T A_A I_A.
```

A density at a nucleus supplies a contact estimate. It cannot supply the spin–orbit correction to the g tensor. The measured environment and the orientation conventions of both tensors are part of a spectrum's inputs.

## How does an oscillating field change the response?

Start with the occupied–virtual pair space from [Chapter 14](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md). In a real restricted singlet calculation the two response blocks are symmetric. The positive and negative frequency amplitudes combine into $P=X+Y$ and $Q=X-Y$. Adding and subtracting the two equations gives

```math
(A+B)P=Q\Omega,\qquad (A-B)Q=P\Omega,\qquad P^T Q=I .
```

For a stable reference, factor $A-B=LL^T$. The symmetric eigenproblem for $`L^T(A+B)L`$ gives squared frequencies. Its orthonormal eigenvectors $Z$ give $`P=LZ\Omega^{-1/2}`$. With $d$ the three occupied–virtual position columns, the electric transition moments are $`\mu=-\sqrt{2}P^T d`$. The two poles of each real oscillator combine to give

```math
\alpha_{ab}(z)=\sum_n\frac{2\Omega_n\mu_{na}\mu_{nb}}{\Omega_n^2-z^2},
\qquad z=\omega+i\eta .
```

[Chapter 31](chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md) also solves the driven linear system. Agreement at zero frequency alone leaves the signs of the frequency shifts untested. Use a complex frequency and compare the imaginary parts too. In a transparent isotropic dilute gas, [Chapter 32](chapters/06-optical-and-nonlinear-properties/32-refractive-index.md) uses the real trace average $`\bar\alpha`$ in atomic units and number density $N$ in inverse cubic metres.

```math
x=\frac{4\pi}{3}N a_0^3\bar\alpha,\qquad
n^2=\frac{1+2x}{1-x},\qquad n-1=\frac32 x+O(x^2).
```

### Why does each harmonic need another solve?

For a single positive frequency write the one-spin density as $`D(t)=\sum_{n\ge0}D_n F^n e^{-in\omega t}`$. Denote the induced Fock operator by $G$ and the position integral along the drive by $r$. Insert the expansion into the equation of motion and match coefficients. For positive orders,

```math
n\omega D_n=[F_0,D_n]+[G(D_n),D_0]+[r,D_{n-1}]
+\sum_{k=1}^{n-1}[G(D_k),D_{n-k}].
```

At each order the first two terms are linear in the unknown density. The last two use lower orders. Idempotency supplies the occupied and virtual diagonal blocks through $`S_n=\sum_{k=1}^{n-1}D_kD_{n-k}`$, with $`D_n^{oo}=-S_n^{oo}`$ and $`D_n^{vv}=S_n^{vv}`$. Include their induced field in the source before solving the off-diagonal equations. In the derivative convention the projected response is $`-2n!\,\mathrm{Tr}(rD_n)`$. The two counts spin and the factorial converts a power-series coefficient into a derivative.

[Chapter 33](chapters/06-optical-and-nonlinear-properties/33-second-harmonic-generation.md) follows the second harmonic and [Chapter 34](chapters/06-optical-and-nonlinear-properties/34-second-hyperpolarizability.md) the third. All input frequencies have the same sign here. A process with an incoming negative frequency needs different source terms. At zero frequency both calculations can be tested against derivatives of a stationary energy.

### What changes under reflection?

Use the same ground-to-state convention for both transition moments. Conjugating one factor cancels a common arbitrary state phase.

```math
R_n=\mathrm{Im}(\boldsymbol\mu_{0n}\cdot\mathbf m_{0n}^{*}),\qquad
f_n=\frac{2}{3}\Omega_n\lVert\boldsymbol\mu_{0n}\rVert^2 .
```

An orthogonal transformation $U$ maps a polar vector by $U$ and an axial vector by $`(\det U)U`$. Thus the signed strength changes sign for a reflection while the oscillator strength is invariant. [Optical rotation](chapters/06-optical-and-nonlinear-properties/35-optical-rotation.md) combines the signed strengths with dispersive denominators. [Electronic circular dichroism](chapters/06-optical-and-nonlinear-properties/36-circular-dichroism.md) places them at the transition energies with a frequency factor and a normalized line shape. Gauge agreement, origin dependence and mirror symmetry answer three different questions.

## What makes an atomic charge well defined?

Fix a molecular geometry and an all-electron AO density $D$. The overlap $S$ converts the density matrix into an electron count. Now choose what the assigned numbers must reproduce.

### Population and sharing in an orbital basis

In [Chapter 37](chapters/07-real-space-analysis-and-bonding/37-mulliken-and-lowdin.md), let $G$ have one row per AO and one column per atom, with a one at the parent atom. Two population matrices with the same trace are

```math
T_\mathrm{M}=DS,\qquad T_\mathrm{L}=S^{1/2}DS^{1/2},\qquad
N=G^T\mathrm{diag}(T),\quad q=Z-N.
```

Here `diag` extracts a vector. Symmetric orthogonalization mixes the original centers. Keeping the parent labels is part of this assignment. When measuring spin, apply the same population operator to the difference of spin densities and omit the nuclear term.

[Chapter 40](chapters/07-real-space-analysis-and-bonding/40-bond-indices.md) retains both indices of each interatomic block. For a real spin-paired determinant define

```math
K=G^T(T\odot T^T)G,\qquad
K_{AB}=\mathrm{Tr}(T_{AB}T_{BA}),\qquad
\sum_B K_{AB}=2N_A.
```

The product inside the parentheses is elementwise. The sum rule follows from $`T^2=2T`$ and includes the same-atom term. For an unrestricted determinant, sum the two spin-specific block products and multiply by two. Do this before removing the diagonal. Fractional occupations can invalidate the determinant sum rule.

### A spatial partition and a potential fit answer different questions

For [stockholder atoms](chapters/07-real-space-analysis-and-bonding/38-stockholder-atoms.md), $`p_A`$ is a spherical reference density. For [QTAIM](chapters/07-real-space-analysis-and-bonding/42-density-topology.md), the weight is the indicator of the basin of an attractor. Both satisfy

```math
\sum_A w_A(\mathbf r)=1,\qquad
N_A=\int w_A\rho\,d^3r,\qquad
w_A^\mathrm{H}=\frac{p_A}{\sum_Bp_B}.
```

Insert $`\mathbf r=\mathbf R_A+(\mathbf r-\mathbf R_A)`$ into the electronic dipole integral. The point-charge term and the internal fragment dipoles then separate exactly,

```math
\boldsymbol\mu=\sum_A q_A\mathbf R_A-
\sum_A\int(\mathbf r-\mathbf R_A)w_A(\mathbf r)\rho(\mathbf r)\,d^3r .
```

This is why an exact electron count need not give an accurate dipole from point charges. [Chapter 39](chapters/07-real-space-analysis-and-bonding/39-restrained-esp-charges.md) optimizes the potential outside the molecule instead. With equality constraints $Cq=d$, write $q=p+Uz$ where $Cp=d$ and $CU=0$. Inspect the singular values of $AU$ with $`A_{gA}=1/|\mathbf x_g-\mathbf R_A|`$. A small singular value measures poor determination of a feasible charge combination at the chosen sample points.

### Which field are we analyzing?

[Chapter 41](chapters/07-real-space-analysis-and-bonding/41-electron-localization.md) compares the kinetic energy density above the single-orbital limit to a homogeneous gas. With real, doubly occupied spatial orbitals,

```math
\tau=\sum_{i\in\mathrm{occ}}|\nabla\phi_i|^2,\qquad
\chi=\frac{\tau-|\nabla\rho|^2/(8\rho)}
{(3/10)(3\pi^2)^{2/3}\rho^{5/3}},\qquad
\mathrm{ELF}=\frac{1}{1+\chi^2}.
```

ELF and density have different stationary points. A high ELF value can occur at very low density. Use a density mask and report the cutoff. For the density topology in Chapter 42, the Hessian eigenvalue signs classify a stationary point. Integrating the normalized gradient away from a bond saddle checks connectivity. Integrating the density over a basin additionally requires its boundary, where $`\hat n\cdot\nabla\rho=0`$. Report electron-count closure and the integrated Laplacian of each basin separately.

## Electronic transitions and vibronic structure

[Chapters 43–48](chapters/08-electronic-transitions-and-vibronic-structure) use real restricted singlet amplitudes. For a CIS excitation the occupied-by-virtual matrix $`X`$ has unit Frobenius norm. PySCF’s single-spin block for the corresponding TDA state is $`X/\sqrt{2}`$. Use AO overlap $`S`$, occupied columns $`O`$ and virtual columns $`V`$. The directed transition matrix and unrelaxed density change are

```math
T=\sqrt{2}OXV^\mathsf{T},\qquad
\Delta D=VX^\mathsf{T}XV^\mathsf{T}-OXX^\mathsf{T}O^\mathsf{T}.
```

Both have zero metric trace. A phase reversal flips the transition and leaves the density change invariant. The singular vectors of $`X`$ give paired hole and particle orbitals. Squared singular values sum to one. Contract the transition with a position integral to get a transition moment, or contract the density change to obtain the change in a frozen-orbital permanent moment.

```math
f_{0k}=\frac{2\omega_k}{3}\sum_{u=x,y,z}|\mu_{0k,u}|^2,
\qquad
\mu_{kk,u}=\mu_{00,u}-\frac{d\omega_k}{dF_u}.
```

The derivative includes the change of the RHF orbitals with field. Verify the state at both field signs by many-electron overlaps. In TDHF use the sum of forward and backward amplitudes for a real length moment and enforce $`X^\mathsf{T}X-Y^\mathsf{T}Y=I`$ on columns of flattened amplitudes. The CIS formulas for normalized hole and particle densities cannot be carried over without specifying a density convention.

### Geometry and vibrational coordinates

Vertical absorption and emission are differences at fixed nuclear positions. Add the ground and excited relaxation energies to recover their separation. The harmonic origin shifts the adiabatic gap by the difference of zero-point energies. With aligned mass-weighted coordinates $`q_e=Jq_g+K`$, the cold-band stick positions and overlap factors are

```math
E_{\mathbf n}=E_{00}+\sum_i n_i\hbar\omega_{e,i},
\qquad p_{\mathbf n}=\left|\int \psi^e_{\mathbf n}(Jq+K)^*\psi^g_0(q)\,dq\right|^2.
```

Completeness requires the sum of probabilities over all final states to be one for orthogonal mixing. This tests the vibrational overlap engine. An electronic moment of zero in the Condon approximation still gives zero electric dipole intensity. Terms linear in the normal coordinates can activate otherwise forbidden bands.

## Thermochemistry and environment

[Chapters 49–54](chapters/09-thermochemistry-and-environment) connect a molecular Hamiltonian to an equilibrium measurement. Specify the energy zero, the states included in each sum and the physical reference before combining numbers.

### One molecule and a reaction

Use one molecular volume $`k_BT/p`$ in the translational factor for the ideal-gas chemical potential. Factor out the electronic minimum and the zero-point level. Define $`L`$ as the sum of the remaining translational, rotational, vibrational and electronic log factors. With molar energies and the derivative taken at fixed pressure,

```math
G=E_{\rm el}+E_{\rm ZP}-RTL,\qquad
H=E_{\rm el}+E_{\rm ZP}+RT^2 L',\qquad
S=R(L+TL').
```

A proper rotational symmetry number divides out orientations that represent the same physical configuration. Distinct equivalent wells can instead contribute multiplicity to a conformer sum. When a full-turn torsion calculation includes the wells explicitly, count each once and remove the superseded harmonic factor.

For signed stoichiometric numbers $`\nu_i`$ with products positive, use dimensionless activities in the quotient. A change of gas standard pressure modifies both the standard reaction free energy and the numerical quotient, leaving the physical driving force invariant.

```math
\Delta G^\circ=\sum_i \nu_i G_i^\circ,\qquad
\Delta G=\Delta G^\circ+RT\ln\prod_i a_i^{\nu_i},\qquad
K=\exp[-\Delta G^\circ/(RT)].
```

### Solvent transfer and coupled states

The ideal-gas cost of changing the reference from pressure $`p^\circ`$ in Pa to concentration $`c^\circ`$ in mol/L is $`RT\ln(1000c^\circ RT/p^\circ)`$. Add it to an equal-concentration solvation free energy to obtain the gas-pressure to solution-concentration value. If a model already includes that change, do not add it twice.

Let $`p_i`$ be gas probabilities and $`d_i`$ the transfer energies for matching basins. Taking the ratio of partition functions gives

```math
\Delta G_{\rm ens}=-RT\ln\sum_i p_i\exp[-d_i/(RT)],\qquad
p_i^{\rm sol}=p_i\exp[(\Delta G_{\rm ens}-d_i)/(RT)] .
```

### Referencing electrons and protons

For a one-electron reduction define $`D_X=G_{X,\rm red}-G_{X,\rm ox}`$. Subtract the reduction of a second couple to eliminate the electron reference. For a deprotonation define $`B_X=G_{X^-}-G_{\rm HX}`$. Subtract a second acid to eliminate the proton reference. The signs and scales differ,

```math
E_X-E_Y=-\frac{D_X-D_Y}{F},\qquad
\mathrm{p}K_a(X)-\mathrm{p}K_a(Y)=\frac{B_X-B_Y}{RT\ln10}.
```

Group microstates by proton count with a log sum of their Boltzmann weights before evaluating the second equation. A single electronic structure can represent multiple labeled possibilities. Relative cycles cancel shared constants exactly. Structural, spin, solvation and sampling errors cancel only to the extent that the paired calculations share them.

## Which derivative does the density represent?

[Chapters 55–60](chapters/10-correlated-properties-and-research-validation) use one physical-field convention. Add the electronic position matrix times the field and subtract the nuclear moment times the field. Differentiate the same energy that was optimized, reporting the molecular frame.

```math
E(s)=E(0)-\mu_zs-\frac{1}{2}\alpha_{zz}s^2-\frac{1}{6}\beta_{zzz}s^3+\cdots .
```

For a nonvariational energy, denote the defining equations by a residual vector and the unknown orbital or amplitude coordinates by $`x`$. Implicit differentiation and the adjoint give the same result.

```math
J x_s=-r_s,\qquad J^T y=-E_x,\qquad \frac{dE}{ds}=E_s+y^T r_s,\qquad J=\frac{\partial r}{\partial x}.
```

At MP2 the occupied–virtual response of the HF reference can change a dipole's sign. At CCSD solve the amplitude adjoint and still account for orbital changes. The right state alone need not yield the energy derivative. In a determinant basis the projected Jacobian shortcut in Chapter 56 assumes converged singles and doubles residuals.

For scalar relativistic decoupling let $`X`$ map the large components to the small components, and let $`K`$ be the small-component overlap. The embedding and a block-diagonal observable obey

```math
B=\binom{R}{XR},\qquad R^T(S+X^TKX)R=S,\qquad O_+=R^T(O_L+X^TO_SX)R.
```

Transform the identity and a translated position before comparing physical dipoles. The state and operator contributions depend on the chosen path. Separate a fixed-density operator correction from any change of contraction.

For inference, label each residual by molecule, method, basis, property, units, frame and averaging convention. Compare matched rows before aggregating. Pair model errors within molecules, then resample whole molecules. An independent code checks the specified Hamiltonian. Evaluated gas data additionally probe the physical approximations.
