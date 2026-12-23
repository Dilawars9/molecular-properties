# Research exercises

[Chapters](chapters/README.md) · [Theory](THEORY.md) · [References](REFERENCES.md)

Start each study with a copy of the linked notebook. Reproduce its baseline first. Preserve the geometry, basis, SCF threshold, state, units, program versions and any failed calculations with each data table.

## How much correlation can a dipole miss?

Use [Chapter 03](chapters/01-foundations/03-reduced-densities.md). For H₂ at 0.75, 1.5 and 2.4 Å compare RHF with singlet FCI in STO-3G and cc-pVDZ. Transform the correlated one-body matrix to the AO basis with U D Uᵀ. Plot the first two occupations, their missing trace, correlation energy and signed dipole.

**Control.** Inversion forces the centered dipole to vanish in both models. Compare the second moment and pair repulsion to see what the dipole cannot distinguish. Keep all occupation numbers when increasing the basis. Record any near degeneracy before assigning the state.

## Can a good count hide a bad dipole?

Use [Chapter 07](chapters/02-electrostatics/07-permanent-dipoles.md). Keep the CO density fixed. For grid levels 0–4 integrate the count and the z moment, then evaluate both at an origin displaced by five bohr. Keep the same quadrature nodes in absolute coordinates.

**Control.** Write the approximate net charge as Z − Ngrid. The difference of the two numerical dipoles should equal minus five times this charge along z. If it does, the observed origin drift is explained by quadrature. A more accurate count need not imply a more accurate first moment at the original point.

## Does the lowest excited state dominate at every separation?

Use [Chapter 05](chapters/01-foundations/05-perturbation-theory.md). Repeat the H₂⁺ calculation at 1.5, 2, 3 and 4 bohr with cc-pVDZ and aug-cc-pVDZ. Tabulate the gap, transition matrix elements, accumulated parallel fraction and curvature error for four decreasing field strengths.

**Control.** Group degenerate levels. Verify that the product of field strength and transition length is small compared with the gap. A fixed field step that works at equilibrium may leave the linear regime when the gap shrinks.

## Does including another multipole always help?

Use [Chapter 08](chapters/02-electrostatics/08-higher-moments.md). Place probes on a sphere of radius 6, 12 and 24 bohr around water and CO₂. Sample uniformly in azimuth and cosine of polar angle. For each origin and truncation report RMS and maximum absolute errors against the direct Coulomb potential.

**Control.** Fix the probe in the laboratory when translating the expansion center. Plot the error distribution and mark the axial value. A small axial error can come from cancellation. Explain why relative errors become unstable near a nodal direction.
