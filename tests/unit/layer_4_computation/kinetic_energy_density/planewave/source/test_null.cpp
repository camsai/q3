#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "layer_4_computation/kinetic_energy_density/planewave/source/null.hpp"
#include "recording_planewave_diagonalizer.hpp"

using namespace q3;

TEST(NullPlanewaveKineticEnergyDensitySource, GivesNothingToSolveOrSave) {
    NullPlanewaveKineticEnergyDensitySource null_source;
    RecordingPlanewaveDiagonalizer solver;

    null_source.orbitals_changed({{1.0, 2.0}});
    null_source.begin_evaluation();
    null_source.hand_kinetic_potential_to(solver, 0);
    EXPECT_TRUE(solver.kinetic_potentials.empty());
    EXPECT_EQ(null_source.potential_energy(), 0.0);
    // No τ to settle: the cycle's convergence is the density's alone.
    EXPECT_EQ(null_source.residual(), 0.0);

    std::vector<std::vector<Real>> kinetic_energy_density{{3.0}};
    std::vector<std::vector<Real>> derivative{{4.0}};
    null_source.last_evaluation(kinetic_energy_density, derivative);
    EXPECT_TRUE(kinetic_energy_density.empty());
    EXPECT_TRUE(derivative.empty());
}

/**
 * Without v_τ a local V_xc(r) is the whole exchange-correlation operator, so a
 * mean-field export has nothing to refuse; and dropping it for a functional
 * that does not read τ loses nothing.
 */
TEST(NullPlanewaveKineticEnergyDensitySource, LeavesTheLocalPotentialTheWholeOperator) {
    const NullPlanewaveKineticEnergyDensitySource null_source;
    EXPECT_FALSE(null_source.operator_beyond_local_potential().has_value());
    EXPECT_NO_THROW(null_source.dropped_for_functional_of_the_density("pbe"));
}

TEST(NullPlanewaveKineticEnergyDensitySource, RefusesAFunctionalThatReadsItAnyway) {
    NullPlanewaveKineticEnergyDensitySource null_source;
    EXPECT_THROW((void)null_source.values(0), std::logic_error);
    EXPECT_THROW(null_source.add_derivative(0, {1.0}), std::logic_error);
}

/// A one-off evaluation's copy is another null source, which refuses for the same reason.
TEST(NullPlanewaveKineticEnergyDensitySource, DetachesToAnotherNullSource) {
    NullPlanewaveKineticEnergyDensitySource null_source;
    const auto detached = null_source.detached();
    EXPECT_NE(dynamic_cast<NullPlanewaveKineticEnergyDensitySource*>(detached.get()), nullptr);
    EXPECT_THROW((void)detached->values(0), std::logic_error);
    EXPECT_THROW(detached->add_derivative(0, {1.0}), std::logic_error);
}
