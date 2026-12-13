/**
 * The stress of a nonlinear core correction contracts the core charge with
 * ∂E_xc/∂ρ_core, the state's core-charge potential, and not with V_xc: the two
 * differ for a functional that reads the kinetic energy density.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_3_representation/basis/planewave/structure_factor_calculator_serial.hpp"
#include "layer_4_computation/state/kohn_sham/planewave/norm_conserving/init.hpp"
#include "layer_5_properties/stress_tensor/planewave/contributions.hpp"
#include "layer_5_properties/stress_tensor/planewave/pseudopotential/internal/core_correction.hpp"
#include "utils/silicon_with_core_charge.hpp"

using namespace q3;

namespace {

/// A potential by G-vector that differs from one G-vector to the next, scaled by `scale`.
std::vector<Complex> varying_potential_g(std::size_t number_of_g_vectors, Real scale) {
    std::vector<Complex> potential_g(number_of_g_vectors);
    for (std::size_t g_vector_index = 0; g_vector_index < number_of_g_vectors; ++g_vector_index) {
        potential_g[g_vector_index] =
            scale * Complex(-0.3 + 0.01 * static_cast<Real>(g_vector_index % 11),
                            0.02 * static_cast<Real>(g_vector_index % 5));
    }
    return potential_g;
}

/// The core-correction stress of `silicon` for the state `scf_state`.
StressTensorContributions
core_correction_stress(const test_support::SiliconWithCoreCharge& silicon,
                       const NormConservingPlanewaveKohnShamSCFState& scf_state) {
    const SerialStructureFactorCalculator structure_factor_calculator(silicon.crystal_structure,
                                                                      silicon.planewave_basis);
    StressTensorContributions result;
    CoreCorrectionStressTensorCalculator calculator(silicon.crystal_structure,
                                                    silicon.planewave_basis,
                                                    silicon.pseudopotential_basis,
                                                    scf_state,
                                                    structure_factor_calculator,
                                                    result);
    calculator.compute();
    return result;
}

} // namespace

TEST(CoreCorrectionStressTensorCalculator, ContractsTheCoreChargeWithItsOwnPotential) {
    // The second atom off its site, so that the off-diagonal terms do not vanish by symmetry.
    const test_support::SiliconWithCoreCharge silicon(0.03);
    const std::size_t number_of_g_vectors =
        static_cast<std::size_t>(silicon.planewave_basis.number_of_g_vectors());

    NormConservingPlanewaveKohnShamSCFState scf_state;
    scf_state.core_charge_exchange_correlation_potential_g =
        varying_potential_g(number_of_g_vectors, 1.0);
    scf_state.exchange_correlation_potential_g = varying_potential_g(number_of_g_vectors, 1.0);
    const StressTensorContributions reference = core_correction_stress(silicon, scf_state);
    Real largest = 0.0;
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            largest = std::max(largest, std::abs(reference.core_correction[row][column]));
            EXPECT_DOUBLE_EQ(reference.core_correction[row][column],
                             reference.core_correction[column][row]);
        }
    }
    ASSERT_GT(largest, 1.0e-6) << "the core charge must feel a stress for this to test anything";

    // V_xc is not read: whatever it holds, the term is the same.
    scf_state.exchange_correlation_potential_g = varying_potential_g(number_of_g_vectors, -7.0);
    const StressTensorContributions other_valence_potential =
        core_correction_stress(silicon, scf_state);
    // The core-charge potential is: the term is linear in it.
    scf_state.core_charge_exchange_correlation_potential_g =
        varying_potential_g(number_of_g_vectors, 2.0);
    const StressTensorContributions doubled = core_correction_stress(silicon, scf_state);
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            EXPECT_DOUBLE_EQ(other_valence_potential.core_correction[row][column],
                             reference.core_correction[row][column]);
            EXPECT_NEAR(doubled.core_correction[row][column],
                        2.0 * reference.core_correction[row][column],
                        1.0e-12 * largest);
        }
    }
}

TEST(CoreCorrectionStressTensorCalculator, LeavesTheTermAtZeroForAStateNoEvaluationFilled) {
    const test_support::SiliconWithCoreCharge silicon(0.03);
    NormConservingPlanewaveKohnShamSCFState scf_state;
    // V_xc alone, as a state restored for an export carries it: there is nothing to contract with.
    scf_state.exchange_correlation_potential_g = varying_potential_g(
        static_cast<std::size_t>(silicon.planewave_basis.number_of_g_vectors()), 1.0);
    const StressTensorContributions result = core_correction_stress(silicon, scf_state);
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            EXPECT_DOUBLE_EQ(result.core_correction[row][column], 0.0);
        }
    }
}
