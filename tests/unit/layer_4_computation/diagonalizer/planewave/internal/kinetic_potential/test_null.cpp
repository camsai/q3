#include <gtest/gtest.h>

#include "layer_4_computation/diagonalizer/planewave/internal/kinetic_potential/null.hpp"
#include "recording_hamiltonian_applicator.hpp"

using namespace q3;

/// With no v_τ handed over, the applicator is given nothing and keeps its null term.
TEST(NullPlanewaveKineticPotential, GivesNothing) {
    const NullPlanewaveKineticPotential kinetic_potential;
    RecordingHamiltonianApplicator applicator;
    kinetic_potential.give_to(applicator);
    EXPECT_TRUE(applicator.kinetic_potentials.empty());
}
