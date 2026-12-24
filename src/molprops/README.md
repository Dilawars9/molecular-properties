# Python functions by subject

[Home](../../README.md) · [Property index](../../INDEX.md) · [Examples](../../examples) · [Conventions](../../CONVENTIONS.md)

Both `from molprops import density` and `from molprops.core import density` resolve to the same function as `from molprops.foundations import density`. Existing scripts can keep their imports. Each chapter carries its own copy for Colab. Tests compare the executable definitions.

Search by function name below. Follow the source link for the numerical implementation and the chapter numbers for its derivation. Use the [installation instructions](../../README.md#run-locally) before running electronic calculations.

## [bonding](bonding.py)

Real-space densities, populations, charge models and topology. Atomic units unless specified.

| Function | Standalone chapters |
|:---|:---|
| [population_matrix](bonding.py#L5) | [37](../../chapters/07-real-space-analysis-and-bonding/37-mulliken-and-lowdin.md) · [40](../../chapters/07-real-space-analysis-and-bonding/40-bond-indices.md) |
| [group_map](bonding.py#L19) | [37](../../chapters/07-real-space-analysis-and-bonding/37-mulliken-and-lowdin.md) · [40](../../chapters/07-real-space-analysis-and-bonding/40-bond-indices.md) |
| [pair_indices](bonding.py#L27) | [40](../../chapters/07-real-space-analysis-and-bonding/40-bond-indices.md) |
| [stock_weights](bonding.py#L35) | [38](../../chapters/07-real-space-analysis-and-bonding/38-stockholder-atoms.md) |
| [stock_iteration](bonding.py#L49) | [38](../../chapters/07-real-space-analysis-and-bonding/38-stockholder-atoms.md) |
| [surface_points](bonding.py#L62) | [39](../../chapters/07-real-space-analysis-and-bonding/39-restrained-esp-charges.md) |
| [restrained_fit](bonding.py#L75) | [39](../../chapters/07-real-space-analysis-and-bonding/39-restrained-esp-charges.md) |
| [orbital_fields](bonding.py#L105) | [41](../../chapters/07-real-space-analysis-and-bonding/41-electron-localization.md) |
| [localization](bonding.py#L115) | [41](../../chapters/07-real-space-analysis-and-bonding/41-electron-localization.md) |
| [density_jet](bonding.py#L128) | [42](../../chapters/07-real-space-analysis-and-bonding/42-density-topology.md) |
| [density_stationary](bonding.py#L138) | [42](../../chapters/07-real-space-analysis-and-bonding/42-density-topology.md) |
| [ascent_paths](bonding.py#L153) | [42](../../chapters/07-real-space-analysis-and-bonding/42-density-topology.md) |

## [correlated](correlated.py)

MP2 densities and determinant-space coupled-cluster adjoints. Atomic units unless specified.

| Function | Standalone chapters |
|:---|:---|
| [mp2_pairs](correlated.py#L5) | [55](../../chapters/10-correlated-properties-and-research-validation/55-mp2-dipoles.md) |
| [cluster_matrix](correlated.py#L26) | [56](../../chapters/10-correlated-properties-and-research-validation/56-coupled-cluster-response.md) |
| [similarity](correlated.py#L59) | [56](../../chapters/10-correlated-properties-and-research-validation/56-coupled-cluster-response.md) |
| [projected_adjoint](correlated.py#L71) | [56](../../chapters/10-correlated-properties-and-research-validation/56-coupled-cluster-response.md) |

## [electric](electric.py)

Permanent multipoles, potentials and induction. Atomic units unless specified.

| Function | Standalone chapters |
|:---|:---|
| [dipole](electric.py#L9) | [04](../../chapters/01-foundations/04-frames-and-origins.md) · [05](../../chapters/01-foundations/05-perturbation-theory.md) · [07](../../chapters/02-electrostatics/07-permanent-dipoles.md) · [09](../../chapters/02-electrostatics/09-potential-and-field.md) · [10](../../chapters/02-electrostatics/10-distributed-multipoles.md) |
| [moments](electric.py#L19) | [08](../../chapters/02-electrostatics/08-higher-moments.md) |
| [quadrupole](electric.py#L37) | [04](../../chapters/01-foundations/04-frames-and-origins.md) · [08](../../chapters/02-electrostatics/08-higher-moments.md) |
| [shift_moments](electric.py#L45) | [08](../../chapters/02-electrostatics/08-higher-moments.md) |
| [octupole](electric.py#L60) | [08](../../chapters/02-electrostatics/08-higher-moments.md) |
| [potential_field](electric.py#L70) | [09](../../chapters/02-electrostatics/09-potential-and-field.md) · [12](../../chapters/02-electrostatics/12-induction.md) |
| [smooth_sites](electric.py#L88) | [10](../../chapters/02-electrostatics/10-distributed-multipoles.md) |
| [site_potential](electric.py#L110) | [10](../../chapters/02-electrostatics/10-distributed-multipoles.md) |
| [static_tensor](electric.py#L123) | [11](../../chapters/02-electrostatics/11-static-polarizability.md) · [12](../../chapters/02-electrostatics/12-induction.md) |
| [invariants](electric.py#L137) | [11](../../chapters/02-electrostatics/11-static-polarizability.md) |
| [dipole_coupling](electric.py#L146) | [12](../../chapters/02-electrostatics/12-induction.md) · [18](../../chapters/03-response-and-derivatives/18-cartesian-hessians.md) |
| [polarization_system](electric.py#L156) | [12](../../chapters/02-electrostatics/12-induction.md) |
| [mutual_response](electric.py#L173) | [12](../../chapters/02-electrostatics/12-induction.md) |

## [foundations](foundations.py)

Density matrices, expectations and frames. Atomic units unless specified.

| Function | Standalone chapters |
|:---|:---|
| [density](foundations.py#L5) | [02](../../chapters/01-foundations/02-orbital-density.md) · [04](../../chapters/01-foundations/04-frames-and-origins.md) · [07](../../chapters/02-electrostatics/07-permanent-dipoles.md) · [08](../../chapters/02-electrostatics/08-higher-moments.md) · [09](../../chapters/02-electrostatics/09-potential-and-field.md) · [37](../../chapters/07-real-space-analysis-and-bonding/37-mulliken-and-lowdin.md) |
| [expectation](foundations.py#L15) | [03](../../chapters/01-foundations/03-reduced-densities.md) · [04](../../chapters/01-foundations/04-frames-and-origins.md) · [05](../../chapters/01-foundations/05-perturbation-theory.md) · [06](../../chapters/01-foundations/06-stationarity.md) · [07](../../chapters/02-electrostatics/07-permanent-dipoles.md) · [08](../../chapters/02-electrostatics/08-higher-moments.md) · [09](../../chapters/02-electrostatics/09-potential-and-field.md) · [10](../../chapters/02-electrostatics/10-distributed-multipoles.md) · [11](../../chapters/02-electrostatics/11-static-polarizability.md) · [12](../../chapters/02-electrostatics/12-induction.md) · [14](../../chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [16](../../chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md) |
| [rotate_y](foundations.py#L23) | [01](../../chapters/01-foundations/01-measuring-properties.md) · [04](../../chapters/01-foundations/04-frames-and-origins.md) · [12](../../chapters/02-electrostatics/12-induction.md) · [20](../../chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md) · [22](../../chapters/04-vibrations-and-spectra/22-raman-activities.md) · [24](../../chapters/04-vibrations-and-spectra/24-anharmonicity-and-resonances.md) |
| [singlet_rdms](foundations.py#L30) | [03](../../chapters/01-foundations/03-reduced-densities.md) |
| [eigen_slope](foundations.py#L40) | [06](../../chapters/01-foundations/06-stationarity.md) |
| [curvature](foundations.py#L45) | [05](../../chapters/01-foundations/05-perturbation-theory.md) · [11](../../chapters/02-electrostatics/11-static-polarizability.md) · [12](../../chapters/02-electrostatics/12-induction.md) |

## [magnetic](magnetic.py)

Magnetic response, shielding, couplings and spin Hamiltonians. Atomic units unless specified.

| Function | Standalone chapters |
|:---|:---|
| [magnetic_drive](magnetic.py#L9) | [25](../../chapters/05-magnetic-response/25-magnetic-gauge.md) · [26](../../chapters/05-magnetic-response/26-magnetizability.md) · [27](../../chapters/05-magnetic-response/27-nuclear-shielding.md) · [28](../../chapters/05-magnetic-response/28-chemical-shifts.md) |
| [exchange_block](magnetic.py#L27) | [25](../../chapters/05-magnetic-response/25-magnetic-gauge.md) · [26](../../chapters/05-magnetic-response/26-magnetizability.md) · [27](../../chapters/05-magnetic-response/27-nuclear-shielding.md) · [28](../../chapters/05-magnetic-response/28-chemical-shifts.md) · [29](../../chapters/05-magnetic-response/29-spin-spin-couplings.md) |
| [magnetic_response](magnetic.py#L42) | [25](../../chapters/05-magnetic-response/25-magnetic-gauge.md) · [26](../../chapters/05-magnetic-response/26-magnetizability.md) · [27](../../chapters/05-magnetic-response/27-nuclear-shielding.md) · [28](../../chapters/05-magnetic-response/28-chemical-shifts.md) |
| [magnetic_curvature](magnetic.py#L64) | [26](../../chapters/05-magnetic-response/26-magnetizability.md) |
| [shielding_terms](magnetic.py#L92) | [25](../../chapters/05-magnetic-response/25-magnetic-gauge.md) · [27](../../chapters/05-magnetic-response/27-nuclear-shielding.md) · [28](../../chapters/05-magnetic-response/28-chemical-shifts.md) |
| [ramsey_terms](magnetic.py#L118) | [29](../../chapters/05-magnetic-response/29-spin-spin-couplings.md) |
| [coupling_hz](magnetic.py#L130) | [29](../../chapters/05-magnetic-response/29-spin-spin-couplings.md) |
| [susceptibility](magnetic.py#L137) | [26](../../chapters/05-magnetic-response/26-magnetizability.md) |
| [shielding_axes](magnetic.py#L145) | [27](../../chapters/05-magnetic-response/27-nuclear-shielding.md) |
| [chemical_shift](magnetic.py#L156) | [28](../../chapters/05-magnetic-response/28-chemical-shifts.md) |
| [fit_shifts](magnetic.py#L161) | [28](../../chapters/05-magnetic-response/28-chemical-shifts.md) |
| [contact_mhz](magnetic.py#L173) | [30](../../chapters/05-magnetic-response/30-electron-paramagnetic-resonance.md) |
| [spin_operators](magnetic.py#L185) | [30](../../chapters/05-magnetic-response/30-electron-paramagnetic-resonance.md) |
| [spin_system](magnetic.py#L194) | [30](../../chapters/05-magnetic-response/30-electron-paramagnetic-resonance.md) |
| [epr_sweep](magnetic.py#L220) | [30](../../chapters/05-magnetic-response/30-electron-paramagnetic-resonance.md) |

## [optical](optical.py)

Optical and nonlinear response and chiral observables. Atomic units unless specified.

| Function | Standalone chapters |
|:---|:---|
| [paired_modes](optical.py#L9) | [31](../../chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md) · [32](../../chapters/06-optical-and-nonlinear-properties/32-refractive-index.md) · [34](../../chapters/06-optical-and-nonlinear-properties/34-second-hyperpolarizability.md) · [35](../../chapters/06-optical-and-nonlinear-properties/35-optical-rotation.md) · [36](../../chapters/06-optical-and-nonlinear-properties/36-circular-dichroism.md) · [43](../../chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md) |
| [driven_alpha](optical.py#L24) | [31](../../chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md) |
| [spectral_alpha](optical.py#L33) | [31](../../chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md) · [32](../../chapters/06-optical-and-nonlinear-properties/32-refractive-index.md) |
| [gas_index](optical.py#L43) | [32](../../chapters/06-optical-and-nonlinear-properties/32-refractive-index.md) |
| [harmonic_response](optical.py#L56) | [33](../../chapters/06-optical-and-nonlinear-properties/33-second-harmonic-generation.md) · [34](../../chapters/06-optical-and-nonlinear-properties/34-second-hyperpolarizability.md) |
| [energy_derivatives](optical.py#L97) | [34](../../chapters/06-optical-and-nonlinear-properties/34-second-hyperpolarizability.md) |
| [chiral_moments](optical.py#L119) | [35](../../chapters/06-optical-and-nonlinear-properties/35-optical-rotation.md) · [36](../../chapters/06-optical-and-nonlinear-properties/36-circular-dichroism.md) |
| [rotatory_strength](optical.py#L134) | [35](../../chapters/06-optical-and-nonlinear-properties/35-optical-rotation.md) · [36](../../chapters/06-optical-and-nonlinear-properties/36-circular-dichroism.md) |
| [specific_rotation](optical.py#L139) | [35](../../chapters/06-optical-and-nonlinear-properties/35-optical-rotation.md) |
| [ecd_bands](optical.py#L153) | [36](../../chapters/06-optical-and-nonlinear-properties/36-circular-dichroism.md) |

## [relativistic](relativistic.py)

Spin-free one-electron decoupling and even observables. Atomic units unless specified.

| Function | Standalone chapters |
|:---|:---|
| [scalar_decoupling](relativistic.py#L5) | [57](../../chapters/10-correlated-properties-and-research-validation/57-relativistic-picture-change.md) |
| [picture_even](relativistic.py#L26) | [57](../../chapters/10-correlated-properties-and-research-validation/57-relativistic-picture-change.md) |

## [response](response.py)

Perturbations, orbital response, grid kernels and nuclear derivatives. Atomic units unless specified.

| Function | Standalone chapters |
|:---|:---|
| [field_response](response.py#L9) | [05](../../chapters/01-foundations/05-perturbation-theory.md) |
| [finite_field](response.py#L23) | [07](../../chapters/02-electrostatics/07-permanent-dipoles.md) |
| [stencil](response.py#L32) | [13](../../chapters/03-response-and-derivatives/13-numerical-differentiation.md) |
| [occupied_match](response.py#L45) | [13](../../chapters/03-response-and-derivatives/13-numerical-differentiation.md) · [16](../../chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md) |
| [orbital_space](response.py#L55) | [14](../../chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [15](../../chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md) · [16](../../chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md) · [18](../../chapters/03-response-and-derivatives/18-cartesian-hessians.md) · [22](../../chapters/04-vibrations-and-spectra/22-raman-activities.md) · [25](../../chapters/05-magnetic-response/25-magnetic-gauge.md) · [26](../../chapters/05-magnetic-response/26-magnetizability.md) · [27](../../chapters/05-magnetic-response/27-nuclear-shielding.md) · [28](../../chapters/05-magnetic-response/28-chemical-shifts.md) · [29](../../chapters/05-magnetic-response/29-spin-spin-couplings.md) · [31](../../chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md) · [32](../../chapters/06-optical-and-nonlinear-properties/32-refractive-index.md) · [33](../../chapters/06-optical-and-nonlinear-properties/33-second-harmonic-generation.md) · [34](../../chapters/06-optical-and-nonlinear-properties/34-second-hyperpolarizability.md) · [35](../../chapters/06-optical-and-nonlinear-properties/35-optical-rotation.md) · [36](../../chapters/06-optical-and-nonlinear-properties/36-circular-dichroism.md) · [43](../../chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md) · [44](../../chapters/08-electronic-transitions-and-vibronic-structure/44-transition-and-difference-densities.md) · [45](../../chapters/08-electronic-transitions-and-vibronic-structure/45-natural-transition-orbitals.md) · [46](../../chapters/08-electronic-transitions-and-vibronic-structure/46-excited-state-dipoles.md) · [47](../../chapters/08-electronic-transitions-and-vibronic-structure/47-absorption-and-emission.md) · [55](../../chapters/10-correlated-properties-and-research-validation/55-mp2-dipoles.md) · [56](../../chapters/10-correlated-properties-and-research-validation/56-coupled-cluster-response.md) · [58](../../chapters/10-correlated-properties-and-research-validation/58-basis-and-model-convergence.md) · [60](../../chapters/10-correlated-properties-and-research-validation/60-property-benchmark.md) |
| [singlet_blocks](response.py#L67) | [14](../../chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [15](../../chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md) · [16](../../chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md) · [18](../../chapters/03-response-and-derivatives/18-cartesian-hessians.md) · [22](../../chapters/04-vibrations-and-spectra/22-raman-activities.md) · [33](../../chapters/06-optical-and-nonlinear-properties/33-second-harmonic-generation.md) · [34](../../chapters/06-optical-and-nonlinear-properties/34-second-hyperpolarizability.md) |
| [pair_vectors](response.py#L80) | [14](../../chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [15](../../chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md) · [16](../../chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md) · [22](../../chapters/04-vibrations-and-spectra/22-raman-activities.md) · [31](../../chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md) · [32](../../chapters/06-optical-and-nonlinear-properties/32-refractive-index.md) · [33](../../chapters/06-optical-and-nonlinear-properties/33-second-harmonic-generation.md) · [34](../../chapters/06-optical-and-nonlinear-properties/34-second-hyperpolarizability.md) · [35](../../chapters/06-optical-and-nonlinear-properties/35-optical-rotation.md) · [36](../../chapters/06-optical-and-nonlinear-properties/36-circular-dichroism.md) · [43](../../chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md) · [44](../../chapters/08-electronic-transitions-and-vibronic-structure/44-transition-and-difference-densities.md) · [45](../../chapters/08-electronic-transitions-and-vibronic-structure/45-natural-transition-orbitals.md) · [46](../../chapters/08-electronic-transitions-and-vibronic-structure/46-excited-state-dipoles.md) · [47](../../chapters/08-electronic-transitions-and-vibronic-structure/47-absorption-and-emission.md) · [55](../../chapters/10-correlated-properties-and-research-validation/55-mp2-dipoles.md) · [56](../../chapters/10-correlated-properties-and-research-validation/56-coupled-cluster-response.md) · [58](../../chapters/10-correlated-properties-and-research-validation/58-basis-and-model-convergence.md) · [60](../../chapters/10-correlated-properties-and-research-validation/60-property-benchmark.md) |
| [cg_response](response.py#L86) | [14](../../chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [15](../../chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md) |
| [property_adjoint](response.py#L114) | [16](../../chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md) |
| [grid_pairs](response.py#L120) | [15](../../chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md) |
| [kernel_action](response.py#L130) | [15](../../chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md) |
| [nuclear_gradient](response.py#L137) | [17](../../chapters/03-response-and-derivatives/17-analytical-forces.md) |
| [overlap_derivatives](response.py#L153) | [17](../../chapters/03-response-and-derivatives/17-analytical-forces.md) · [18](../../chapters/03-response-and-derivatives/18-cartesian-hessians.md) |
| [gradient_components](response.py#L162) | [17](../../chapters/03-response-and-derivatives/17-analytical-forces.md) |
| [nuclear_hessian](response.py#L187) | [18](../../chapters/03-response-and-derivatives/18-cartesian-hessians.md) |
| [external_space](response.py#L202) | [18](../../chapters/03-response-and-derivatives/18-cartesian-hessians.md) |
| [optical_blocks](response.py#L212) | [31](../../chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md) · [32](../../chapters/06-optical-and-nonlinear-properties/32-refractive-index.md) · [33](../../chapters/06-optical-and-nonlinear-properties/33-second-harmonic-generation.md) · [34](../../chapters/06-optical-and-nonlinear-properties/34-second-hyperpolarizability.md) · [35](../../chapters/06-optical-and-nonlinear-properties/35-optical-rotation.md) · [36](../../chapters/06-optical-and-nonlinear-properties/36-circular-dichroism.md) · [43](../../chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md) · [44](../../chapters/08-electronic-transitions-and-vibronic-structure/44-transition-and-difference-densities.md) · [45](../../chapters/08-electronic-transitions-and-vibronic-structure/45-natural-transition-orbitals.md) · [46](../../chapters/08-electronic-transitions-and-vibronic-structure/46-excited-state-dipoles.md) · [47](../../chapters/08-electronic-transitions-and-vibronic-structure/47-absorption-and-emission.md) · [55](../../chapters/10-correlated-properties-and-research-validation/55-mp2-dipoles.md) · [56](../../chapters/10-correlated-properties-and-research-validation/56-coupled-cluster-response.md) · [58](../../chapters/10-correlated-properties-and-research-validation/58-basis-and-model-convergence.md) · [60](../../chapters/10-correlated-properties-and-research-validation/60-property-benchmark.md) |
| [rhf_response](response.py#L227) | [55](../../chapters/10-correlated-properties-and-research-validation/55-mp2-dipoles.md) · [56](../../chapters/10-correlated-properties-and-research-validation/56-coupled-cluster-response.md) · [58](../../chapters/10-correlated-properties-and-research-validation/58-basis-and-model-convergence.md) · [60](../../chapters/10-correlated-properties-and-research-validation/60-property-benchmark.md) |

## [thermochemistry](thermochemistry.py)

Conformers, thermal functions, reaction and solution cycles. Atomic units unless specified.

| Function | Standalone chapters |
|:---|:---|
| [conformer_populations](thermochemistry.py#L5) | [28](../../chapters/05-magnetic-response/28-chemical-shifts.md) · [51](../../chapters/09-thermochemistry-and-environment/51-hindered-rotors.md) · [52](../../chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md) |
| [gas_logs](thermochemistry.py#L16) | [49](../../chapters/09-thermochemistry-and-environment/49-partition-functions.md) · [50](../../chapters/09-thermochemistry-and-environment/50-thermochemistry.md) · [59](../../chapters/10-correlated-properties-and-research-validation/59-experimental-uncertainty.md) |
| [gas_thermo](thermochemistry.py#L37) | [50](../../chapters/09-thermochemistry-and-environment/50-thermochemistry.md) · [59](../../chapters/10-correlated-properties-and-research-validation/59-experimental-uncertainty.md) |
| [rotor_levels](thermochemistry.py#L53) | [51](../../chapters/09-thermochemistry-and-environment/51-hindered-rotors.md) |
| [thermal_levels](thermochemistry.py#L71) | [51](../../chapters/09-thermochemistry-and-environment/51-hindered-rotors.md) |
| [cpcm_charge](thermochemistry.py#L84) | [52](../../chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md) |
| [standard_shift](thermochemistry.py#L92) | [52](../../chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md) |
| [transfer_ensemble](thermochemistry.py#L100) | [52](../../chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md) |
| [redox_terms](thermochemistry.py#L113) | [53](../../chapters/09-thermochemistry-and-environment/53-redox-potentials.md) |
| [relative_voltage](thermochemistry.py#L125) | [53](../../chapters/09-thermochemistry-and-environment/53-redox-potentials.md) |
| [proton_groups](thermochemistry.py#L131) | [54](../../chapters/09-thermochemistry-and-environment/54-acidity-and-microstates.md) |
| [proton_fractions](thermochemistry.py#L146) | [54](../../chapters/09-thermochemistry-and-environment/54-acidity-and-microstates.md) |

## [transitions](transitions.py)

Real singlet excited states, state tracking and vibronic overlaps. Atomic units unless specified.

| Function | Standalone chapters |
|:---|:---|
| [singlet_lines](transitions.py#L9) | [43](../../chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md) · [44](../../chapters/08-electronic-transitions-and-vibronic-structure/44-transition-and-difference-densities.md) · [45](../../chapters/08-electronic-transitions-and-vibronic-structure/45-natural-transition-orbitals.md) · [46](../../chapters/08-electronic-transitions-and-vibronic-structure/46-excited-state-dipoles.md) · [47](../../chapters/08-electronic-transitions-and-vibronic-structure/47-absorption-and-emission.md) |
| [cis_densities](transitions.py#L17) | [44](../../chapters/08-electronic-transitions-and-vibronic-structure/44-transition-and-difference-densities.md) · [45](../../chapters/08-electronic-transitions-and-vibronic-structure/45-natural-transition-orbitals.md) · [46](../../chapters/08-electronic-transitions-and-vibronic-structure/46-excited-state-dipoles.md) |
| [transition_pairs](transitions.py#L26) | [45](../../chapters/08-electronic-transitions-and-vibronic-structure/45-natural-transition-orbitals.md) |
| [cis_operator](transitions.py#L36) | [46](../../chapters/08-electronic-transitions-and-vibronic-structure/46-excited-state-dipoles.md) · [47](../../chapters/08-electronic-transitions-and-vibronic-structure/47-absorption-and-emission.md) |
| [cis_overlaps](transitions.py#L43) | [46](../../chapters/08-electronic-transitions-and-vibronic-structure/46-excited-state-dipoles.md) · [47](../../chapters/08-electronic-transitions-and-vibronic-structure/47-absorption-and-emission.md) |
| [duschinsky](transitions.py#L61) | [48](../../chapters/08-electronic-transitions-and-vibronic-structure/48-franck-condon-and-duschinsky.md) |
| [fc_amplitudes](transitions.py#L79) | [48](../../chapters/08-electronic-transitions-and-vibronic-structure/48-franck-condon-and-duschinsky.md) |

## [validation](validation.py)

Paired group resampling and finite-field reference checks. Atomic units unless specified.

| Function | Standalone chapters |
|:---|:---|
| [paired_interval](validation.py#L5) | [59](../../chapters/10-correlated-properties-and-research-validation/59-experimental-uncertainty.md) · [60](../../chapters/10-correlated-properties-and-research-validation/60-property-benchmark.md) |
| [axial_stencil](validation.py#L17) | [60](../../chapters/10-correlated-properties-and-research-validation/60-property-benchmark.md) |

## [vibrations](vibrations.py)

Normal modes, infrared and Raman spectra, anharmonic models. Atomic units unless specified.

| Function | Standalone chapters |
|:---|:---|
| [normal_modes](vibrations.py#L5) | [19](../../chapters/04-vibrations-and-spectra/19-harmonic-modes.md) · [20](../../chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md) · [21](../../chapters/04-vibrations-and-spectra/21-infrared-intensities.md) · [22](../../chapters/04-vibrations-and-spectra/22-raman-activities.md) · [23](../../chapters/04-vibrations-and-spectra/23-spectral-lineshapes.md) · [24](../../chapters/04-vibrations-and-spectra/24-anharmonicity-and-resonances.md) · [49](../../chapters/09-thermochemistry-and-environment/49-partition-functions.md) |
| [inertia_constants](vibrations.py#L33) | [20](../../chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md) · [49](../../chapters/09-thermochemistry-and-environment/49-partition-functions.md) · [50](../../chapters/09-thermochemistry-and-environment/50-thermochemistry.md) · [59](../../chapters/10-correlated-properties-and-research-validation/59-experimental-uncertainty.md) |
| [align_frame](vibrations.py#L47) | [20](../../chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md) · [48](../../chapters/08-electronic-transitions-and-vibronic-structure/48-franck-condon-and-duschinsky.md) |
| [match_modes](vibrations.py#L56) | [20](../../chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md) · [48](../../chapters/08-electronic-transitions-and-vibronic-structure/48-franck-condon-and-duschinsky.md) |
| [ir_strengths](vibrations.py#L78) | [21](../../chapters/04-vibrations-and-spectra/21-infrared-intensities.md) · [23](../../chapters/04-vibrations-and-spectra/23-spectral-lineshapes.md) |
| [raman_measures](vibrations.py#L86) | [22](../../chapters/04-vibrations-and-spectra/22-raman-activities.md) |
| [stokes_weights](vibrations.py#L99) | [22](../../chapters/04-vibrations-and-spectra/22-raman-activities.md) |
| [band_profile](vibrations.py#L109) | [23](../../chapters/04-vibrations-and-spectra/23-spectral-lineshapes.md) |
| [wavelength_density](vibrations.py#L131) | [23](../../chapters/04-vibrations-and-spectra/23-spectral-lineshapes.md) |
| [grid_levels](vibrations.py#L139) | [24](../../chapters/04-vibrations-and-spectra/24-anharmonicity-and-resonances.md) |
| [stretch_pt2](vibrations.py#L153) | [24](../../chapters/04-vibrations-and-spectra/24-anharmonicity-and-resonances.md) |
| [fermi_pair](vibrations.py#L169) | [24](../../chapters/04-vibrations-and-spectra/24-anharmonicity-and-resonances.md) |
