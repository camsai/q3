#include <gtest/gtest.h>

#include <vector>

#include "layer_4_computation/diagonalizer/planewave/internal/kinetic_potential/assigned.hpp"
#include "recording_hamiltonian_applicator.hpp"

using namespace q3;

/// The v_τ handed over is given, unchanged, to every applicator it is offered to.
TEST(AssignedPlanewaveKineticPotential, GivesItsValuesToEveryApplicator) {
    const AssignedPlanewaveKineticPotential kinetic_potential({0.5, 0.75, 1.25});
    RecordingHamiltonianApplicator first_solve;
    RecordingHamiltonianApplicator second_solve;
    kinetic_potential.give_to(first_solve);
    kinetic_potential.give_to(second_solve);
    kinetic_potential.give_to(second_solve);
    EXPECT_EQ(first_solve.kinetic_potentials, (std::vector<std::vector<Real>>{{0.5, 0.75, 1.25}}));
    EXPECT_EQ(second_solve.kinetic_potentials,
              (std::vector<std::vector<Real>>{{0.5, 0.75, 1.25}, {0.5, 0.75, 1.25}}));
}
