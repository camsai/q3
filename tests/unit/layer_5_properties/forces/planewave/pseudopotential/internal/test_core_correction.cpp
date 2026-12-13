/**
 * The force of a nonlinear core correction, against the energy it is the
 * derivative of: the core charge is moved with its atom while the valence
 * density and the orbitals' kinetic energy density stay where they are.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "io/pseudopotential/upf_reader.hpp"
#include "layer_0_core/types/constants.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_3_representation/basis/planewave/pseudopotential/init.hpp"
#include "layer_3_representation/basis/planewave/structure_factor_calculator_serial.hpp"
#include "layer_3_representation/pseudopotential/set.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/factory.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/kinetic_energy_density/detached.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/squared_kinetic_energy_density_functional.hpp"
#include "layer_4_computation/effective_potential/planewave/pseudopotential/init.hpp"
#include "layer_4_computation/effective_potential/planewave/result.hpp"
#include "layer_4_computation/iterator/kohn_sham/planewave/execution/serial.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/factory.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/von_weizsaecker.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/null.hpp"
#include "layer_5_properties/forces/planewave/pseudopotential/internal/core_correction.hpp"
#include "utils/silicon_with_core_charge.hpp"

using namespace q3;

namespace {

/// The atom that is moved and the central-difference step, in units of the lattice parameter.
constexpr int moved_atom = 1;
constexpr Real displacement_step = 1.0e-4;

/// A smooth, positive valence density that does not follow the atoms.
std::vector<std::vector<Real>> fixed_valence_density(const PlanewaveBasis& planewave_basis) {
    const FFTGrid& grid = planewave_basis.fft_rho();
    const int dimension_1 = grid.grid_dimension_1();
    const int dimension_2 = grid.grid_dimension_2();
    const int dimension_3 = grid.grid_dimension_3();
    std::vector<Real> density(static_cast<std::size_t>(grid.total_grid_points()));
    for (int index_1 = 0; index_1 < dimension_1; ++index_1) {
        for (int index_2 = 0; index_2 < dimension_2; ++index_2) {
            for (int index_3 = 0; index_3 < dimension_3; ++index_3) {
                const Real phase_1 = constants::two_pi * index_1 / dimension_1;
                const Real phase_2 = constants::two_pi * index_2 / dimension_2;
                const Real phase_3 = constants::two_pi * index_3 / dimension_3;
                density[(index_1 * dimension_2 + index_2) * dimension_3 + index_3] =
                    0.08 + 0.020 * std::cos(phase_1) + 0.012 * std::sin(phase_2) +
                    0.008 * std::cos(phase_1 - phase_3);
            }
        }
    }
    return {density};
}

/// A stored kinetic energy density for `valence_density`, fixed like it.
std::vector<std::vector<Real>>
fixed_kinetic_energy_density(const std::vector<std::vector<Real>>& valence_density) {
    std::vector<Real> kinetic_energy_density(valence_density[0].size());
    for (std::size_t point = 0; point < kinetic_energy_density.size(); ++point) {
        kinetic_energy_density[point] = 0.05 + 0.5 * valence_density[0][point];
    }
    return {kinetic_energy_density};
}

/**
 * E_xc of `functional` and the potentials of one evaluation with the second
 * atom `displacement` bohr off its site, at the fixed valence density and τ.
 */
EffectivePotentialResult evaluate_at(Real displacement, const XCFunctional& functional) {
    const test_support::SiliconWithCoreCharge silicon(displacement);
    const std::vector<std::vector<Real>> valence_density =
        fixed_valence_density(silicon.planewave_basis);
    DetachedExchangeCorrelationEvaluationKineticEnergyDensity kinetic_energy_density(
        fixed_kinetic_energy_density(valence_density));
    // The core τ a run of norm-conserving datasets gives its core charge, as the iterator does.
    const PseudopotentialPlanewaveEffectivePotentialCalculator calculator(
        silicon.planewave_basis,
        silicon.crystal_structure,
        functional,
        silicon.execution_policy,
        silicon.pseudopotential_basis.core_charge_density_reciprocal(),
        silicon.pseudopotential_basis.core_charge_density_real(),
        create_planewave_core_kinetic_energy_density(functional, [] {
            return std::make_unique<VonWeizsaeckerPlanewaveCoreKineticEnergyDensity>();
        }));
    return calculator.compute(valence_density,
                              1,
                              silicon.pseudopotential_basis.total_local_potential_g(),
                              kinetic_energy_density);
}

/// Where the moved atom is, Cartesian in bohr, at `displacement`.
Vector3D moved_atom_position(Real displacement) {
    const test_support::SiliconWithCoreCharge silicon(displacement);
    return silicon.crystal_structure.atomic_positions_bohr()[moved_atom];
}

/**
 * The core-correction force on the moved atom from `potential_g`, Rydberg per
 * bohr, along the line the atom is moved on and per unit of `displacement`:
 * F · dR/d(displacement), which is what minus the energy's derivative is.
 */
Real core_correction_force(const std::vector<Complex>& potential_g) {
    const test_support::SiliconWithCoreCharge silicon(0.0);
    const SerialStructureFactorCalculator structure_factor_calculator(silicon.crystal_structure,
                                                                      silicon.planewave_basis);
    CoreCorrectionForceCalculator calculator(silicon.crystal_structure,
                                             silicon.planewave_basis,
                                             silicon.pseudopotential_basis,
                                             structure_factor_calculator);
    const Vector3D force = calculator.compute(potential_g)[moved_atom];
    const Vector3D raised = moved_atom_position(displacement_step);
    const Vector3D lowered = moved_atom_position(-displacement_step);
    Real projected = 0.0;
    for (int direction = 0; direction < 3; ++direction) {
        projected +=
            force[direction] * (raised[direction] - lowered[direction]) / (2.0 * displacement_step);
    }
    return projected;
}

/// −dE_xc/d(displacement) of the moved atom by a central difference, in Rydberg.
Real finite_difference_force(const XCFunctional& functional) {
    const Real raised = evaluate_at(displacement_step, functional).exchange_correlation_energy;
    const Real lowered = evaluate_at(-displacement_step, functional).exchange_correlation_energy;
    return -(raised - lowered) / (2.0 * displacement_step);
}

} // namespace

/**
 * A functional of τ alone, so the whole of the force comes through the core
 * charge's share of τ, W[ρ_valence + ρ_core] − W[ρ_valence]. Moving the core at
 * a fixed valence density differentiates the first term only, which is what the
 * core-charge potential holds; V_xc also holds the slopes of −W[ρ_valence], and
 * the force taken with it is off by ∫ v_τ · δW/δρ[ρ_valence] · ∂ρ_core/∂R.
 */
TEST(CoreCorrectionForceCalculator, IsTheDerivativeOfTheEnergyOfAFunctionalOfTau) {
    const test_support::SquaredKineticEnergyDensityFunctional functional;
    const EffectivePotentialResult at_rest = evaluate_at(0.0, functional);
    const Real expected = finite_difference_force(functional);

    const Real force = core_correction_force(at_rest.core_charge_exchange_correlation_potential_g);
    const Real with_valence_potential =
        core_correction_force(at_rest.exchange_correlation_potential_g);

    RecordProperty("finite_difference_force", std::to_string(expected));
    RecordProperty("core_charge_potential_force", std::to_string(force));
    RecordProperty("valence_potential_force", std::to_string(with_valence_potential));
    ASSERT_GT(std::abs(expected), 1.0e-4) << "the core must feel a force for this to test anything";
    EXPECT_NEAR(force, expected, 1.0e-6 * std::abs(expected) + 1.0e-9);
    // The term the valence potential adds is not a rounding difference.
    EXPECT_GT(std::abs(with_valence_potential - expected), 1.0e-3 * std::abs(expected));
}

/**
 * For a functional of the density and its gradient there is no share of τ, the
 * two potentials are the same numbers, and the force is the derivative of the
 * energy as it always was.
 */
TEST(CoreCorrectionForceCalculator, AGradientCorrectedFunctionalFeelsOnePotential) {
    const std::unique_ptr<XCFunctional> functional = XCFunctionalFactory::create("pbe", 1);
    const EffectivePotentialResult at_rest = evaluate_at(0.0, *functional);

    EXPECT_EQ(at_rest.core_charge_exchange_correlation_potential_g,
              at_rest.exchange_correlation_potential_g);
    const Real expected = finite_difference_force(*functional);
    EXPECT_NEAR(core_correction_force(at_rest.core_charge_exchange_correlation_potential_g),
                expected,
                1.0e-6 * std::abs(expected) + 1.0e-9);
}
