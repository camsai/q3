#include <gtest/gtest.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/checkpoint.hpp"
#include "recording_planewave_diagonalizer.hpp"

using namespace q3;

namespace {

/// A cell and a basis the checkpoint's fields can refer to; neither is read by these tests.
struct UnusedGeometry {
    Crystal crystal_structure;
    PlanewaveBasis basis;
};

} // namespace

TEST(CheckpointPlanewaveKineticEnergyDensitySource, HandsTheSavedPotentialToEverySolve) {
    UnusedGeometry geometry;
    CheckpointPlanewaveKineticEnergyDensitySource checkpoint_source(
        {{1.0, 2.0}}, {{0.25, 0.5}}, geometry.crystal_structure, geometry.basis);
    RecordingPlanewaveDiagonalizer solver;

    EXPECT_EQ(checkpoint_source.values(0), (std::vector<Real>{1.0, 2.0}));
    checkpoint_source.hand_kinetic_potential_to(solver, 0);

    // Frozen: new orbitals, a new evaluation and a pushed derivative change nothing.
    checkpoint_source.orbitals_changed({{9.0, 9.0}});
    checkpoint_source.begin_evaluation();
    // A frozen τ is stationary.
    EXPECT_EQ(checkpoint_source.residual(), 0.0);
    checkpoint_source.add_derivative(0, {7.0, 7.0});
    EXPECT_EQ(checkpoint_source.values(0), (std::vector<Real>{1.0, 2.0}));
    checkpoint_source.hand_kinetic_potential_to(solver, 0);
    EXPECT_EQ(solver.kinetic_potentials,
              (std::vector<std::vector<Real>>{{0.25, 0.5}, {0.25, 0.5}}));

    std::vector<std::vector<Real>> kinetic_energy_density;
    std::vector<std::vector<Real>> derivative;
    checkpoint_source.last_evaluation(kinetic_energy_density, derivative);
    EXPECT_EQ(kinetic_energy_density, (std::vector<std::vector<Real>>{{1.0, 2.0}}));
    EXPECT_EQ(derivative, (std::vector<std::vector<Real>>{{0.25, 0.5}}));
}

TEST(CheckpointPlanewaveKineticEnergyDensitySource,
     ADetachedEvaluationReadsTheSavedDensityAndLeavesThePotential) {
    UnusedGeometry geometry;
    CheckpointPlanewaveKineticEnergyDensitySource checkpoint_source(
        {{1.0, 2.0}}, {{0.25, 0.5}}, geometry.crystal_structure, geometry.basis);

    const auto detached = checkpoint_source.detached();
    EXPECT_EQ(detached->values(0), (std::vector<Real>{1.0, 2.0}));
    detached->add_derivative(0, {7.0, 7.0});

    RecordingPlanewaveDiagonalizer solver;
    checkpoint_source.hand_kinetic_potential_to(solver, 0);
    EXPECT_EQ(solver.kinetic_potentials, (std::vector<std::vector<Real>>{{0.25, 0.5}}));
}

TEST(CheckpointPlanewaveKineticEnergyDensitySource, RefusesACheckpointWithoutAPotential) {
    UnusedGeometry geometry;
    try {
        CheckpointPlanewaveKineticEnergyDensitySource(
            {}, {}, geometry.crystal_structure, geometry.basis);
        FAIL() << "a functional of tau without a saved v_tau must be refused";
    } catch (const std::runtime_error& refusal) {
        EXPECT_NE(std::string(refusal.what()).find("version 4"), std::string::npos);
    }
}

TEST(CheckpointPlanewaveKineticEnergyDensitySource, RefusesFieldsOfDifferentSpinChannels) {
    UnusedGeometry geometry;
    EXPECT_THROW(CheckpointPlanewaveKineticEnergyDensitySource(
                     {{1.0}, {1.0}}, {{0.5}}, geometry.crystal_structure, geometry.basis),
                 std::invalid_argument);
}

/// A τ shorter (or longer) than its v_τ would be read out of bounds by potential_energy().
TEST(CheckpointPlanewaveKineticEnergyDensitySource, RefusesFieldsOfDifferentLengths) {
    UnusedGeometry geometry;
    EXPECT_THROW(CheckpointPlanewaveKineticEnergyDensitySource(
                     {{1.0}}, {{0.5, 0.25}}, geometry.crystal_structure, geometry.basis),
                 std::invalid_argument);
    EXPECT_THROW(CheckpointPlanewaveKineticEnergyDensitySource({{1.0, 2.0}, {1.0}},
                                                               {{0.5, 0.25}, {0.5, 0.25}},
                                                               geometry.crystal_structure,
                                                               geometry.basis),
                 std::invalid_argument);
}

/**
 * The saved v_τ is applied by every solve, so the eigenvalues contain a term no
 * local V_xc(r) holds: the source names it, for whatever would export V_xc as
 * the whole operator.
 */
TEST(CheckpointPlanewaveKineticEnergyDensitySource, NamesTheTermBeyondTheLocalPotential) {
    UnusedGeometry geometry;
    const CheckpointPlanewaveKineticEnergyDensitySource checkpoint_source(
        {{1.0, 2.0}}, {{0.25, 0.5}}, geometry.crystal_structure, geometry.basis);
    const std::optional<std::string> term = checkpoint_source.operator_beyond_local_potential();
    ASSERT_TRUE(term.has_value());
    EXPECT_NE(term->find("v_tau"), std::string::npos) << *term;
}

/**
 * Dropped for a functional that does not read τ, the saved v_τ would be left
 * out of a Hamiltonian that converged with it: refused, naming the functional
 * and what to run instead.
 */
TEST(CheckpointPlanewaveKineticEnergyDensitySource, RefusesToBeDroppedForAFunctionalOfTheDensity) {
    UnusedGeometry geometry;
    const CheckpointPlanewaveKineticEnergyDensitySource checkpoint_source(
        {{1.0, 2.0}}, {{0.25, 0.5}}, geometry.crystal_structure, geometry.basis);
    try {
        checkpoint_source.dropped_for_functional_of_the_density("pbesol");
        FAIL() << "a saved v_tau must not be dropped";
    } catch (const std::runtime_error& refusal) {
        const std::string message = refusal.what();
        EXPECT_NE(message.find("'pbesol'"), std::string::npos) << message;
        EXPECT_NE(message.find("self_consistent_field"), std::string::npos) << message;
    }
}
