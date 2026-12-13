#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "layer_4_computation/kinetic_energy_density/planewave/source/refusing.hpp"
#include "recording_planewave_diagonalizer.hpp"

using namespace q3;

namespace {

/// Expect `use` to throw a runtime error carrying `reason`.
template <typename Use> void expect_refusal(Use use, const std::string& reason) {
    try {
        use();
        ADD_FAILURE() << "expected a refusal";
    } catch (const std::runtime_error& refusal) {
        EXPECT_EQ(std::string(refusal.what()), reason);
    }
}

} // namespace

/// Every use is refused, with the reason the source was built with, before anything is solved.
TEST(RefusingPlanewaveKineticEnergyDensitySource, RefusesEveryUseWithItsReason) {
    const std::string reason = "the augmentation part is missing";
    RefusingPlanewaveKineticEnergyDensitySource refusing(reason);
    RecordingPlanewaveDiagonalizer solver;
    std::vector<std::vector<Real>> kinetic_energy_density_by_spin;
    std::vector<std::vector<Real>> derivative_by_spin;

    expect_refusal([&] { refusing.begin_evaluation(); }, reason);
    expect_refusal([&] { (void)refusing.residual(); }, reason);
    expect_refusal([&] { (void)refusing.values(0); }, reason);
    expect_refusal([&] { refusing.add_derivative(0, {1.0}); }, reason);
    expect_refusal([&] { refusing.orbitals_changed({{1.0}}); }, reason);
    expect_refusal([&] { refusing.hand_kinetic_potential_to(solver, 0); }, reason);
    expect_refusal([&] { (void)refusing.potential_energy(); }, reason);
    expect_refusal(
        [&] { refusing.last_evaluation(kinetic_energy_density_by_spin, derivative_by_spin); },
        reason);
    expect_refusal([&] { (void)refusing.detached(); }, reason);
    EXPECT_TRUE(solver.kinetic_potentials.empty());
}
