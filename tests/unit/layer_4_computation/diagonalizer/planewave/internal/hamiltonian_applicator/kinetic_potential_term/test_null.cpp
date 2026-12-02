#include <gtest/gtest.h>

#include <complex>
#include <vector>

#include "layer_4_computation/diagonalizer/planewave/internal/hamiltonian_applicator/kinetic_potential_term/null.hpp"

using namespace q3;

/// The null term leaves H|ψ⟩ exactly as it found it.
TEST(NullPlanewaveKineticPotentialTerm, AddsNothing) {
    NullPlanewaveKineticPotentialTerm term;
    term.prepare_kpoint(0, 2, {0, 1});
    const std::vector<Complex> input = {Complex(1.0, 2.0), Complex(-0.5, 0.25)};
    std::vector<Complex> output = {Complex(3.0, -1.0), Complex(0.5, 0.5)};
    const std::vector<Complex> before = output;
    term.add_to(input.data(), output.data(), 1);
    EXPECT_EQ(output, before);
}
