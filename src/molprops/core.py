"""Compatibility exports for the original notebooks and user scripts.

The implementations live in the subject modules below. See README.md for the
chapter map and conventions. New code may import any public function directly
from molprops or from its defining module.
"""
from .foundations import (
    density, expectation, rotate_y, singlet_rdms, eigen_slope, curvature,
)
from .electric import (
    dipole, moments, quadrupole, shift_moments, octupole, potential_field, smooth_sites,
    site_potential, static_tensor, invariants, dipole_coupling, polarization_system,
    mutual_response,
)
from .response import (
    field_response, finite_field, stencil, occupied_match, orbital_space, singlet_blocks,
    pair_vectors, cg_response, property_adjoint, grid_pairs, kernel_action,
    nuclear_gradient, overlap_derivatives, gradient_components, nuclear_hessian,
    external_space, optical_blocks, rhf_response,
)
from .vibrations import (
    normal_modes, inertia_constants, align_frame, match_modes, ir_strengths, raman_measures,
    stokes_weights, band_profile, wavelength_density, grid_levels, stretch_pt2, fermi_pair,
)
from .magnetic import (
    magnetic_drive, exchange_block, magnetic_response, magnetic_curvature, shielding_terms,
    ramsey_terms, coupling_hz, susceptibility, shielding_axes, chemical_shift, fit_shifts,
    contact_mhz, spin_operators, spin_system, epr_sweep,
)
from .optical import (
    paired_modes, driven_alpha, spectral_alpha, gas_index, harmonic_response,
    energy_derivatives, chiral_moments, rotatory_strength, specific_rotation, ecd_bands,
)
from .bonding import (
    population_matrix, group_map, pair_indices, stock_weights, stock_iteration,
    surface_points, restrained_fit, orbital_fields, localization, density_jet,
    density_stationary, ascent_paths,
)
from .transitions import (
    singlet_lines, cis_densities, transition_pairs, cis_operator, cis_overlaps, duschinsky,
    fc_amplitudes,
)
from .thermochemistry import (
    conformer_populations, gas_logs, gas_thermo, rotor_levels, thermal_levels, cpcm_charge,
    standard_shift, transfer_ensemble, redox_terms, relative_voltage, proton_groups,
    proton_fractions,
)
from .correlated import (
    mp2_pairs, cluster_matrix, similarity, projected_adjoint,
)
from .relativistic import (
    scalar_decoupling, picture_even,
)
from .validation import (
    paired_interval, axial_stencil,
)
