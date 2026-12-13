#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

#include "layer_4_computation/charge_density/planewave/brillouin_zone_sum_symmetrizer.hpp"
#include "layer_4_computation/charge_density/planewave/init.hpp"
#include "layer_4_computation/iterator/kohn_sham/planewave/execution/serial.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/accumulator.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/estimate/thomas_fermi_weizsaecker.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/residual.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/computed.hpp"
#include "recording_planewave_diagonalizer.hpp"
#include "utils/converged_silicon.hpp"

using namespace q3;
using test_support::ConvergedSilicon;

namespace {

/**
 * Converged silicon on a 2³ mesh, and what an orbital τ source borrows from a
 * run: the density it is made consistent with, and the Brillouin-zone sum over k-points
 * (on one process and a k-point set with no symmetry reduction: nothing to do).
 */
class ComputedSourceFixture : public ::testing::Test {
  protected:
    ComputedSourceFixture()
        : silicon_(2)
        , density_by_spin_{silicon_.scf_iterator->charge_density_real()}
        , orbital_density_by_spin_(density_by_spin_) {}

    [[nodiscard]] const PlanewaveBasis& basis() const {
        return silicon_.planewave().planewave_basis();
    }

    /// A source borrowing `density_by_spin_` as the SCF's density.
    [[nodiscard]] std::unique_ptr<ComputedPlanewaveKineticEnergyDensitySource> source() const {
        return std::make_unique<ComputedPlanewaveKineticEnergyDensitySource>(
            basis(),
            silicon_.crystal_structure,
            silicon_.planewave().kpoint_grid(),
            silicon_.planewave().quantum_system(),
            density_by_spin_,
            PlanewaveBrillouinZoneSumSymmetrizer(serial_policy_, symmetrizer_, basis(), 1));
    }

    /// The accumulator's τ of the converged orbitals.
    [[nodiscard]] std::vector<Real> orbital_kinetic_energy_density() const {
        const PlanewaveKineticEnergyDensityAccumulator accumulator(
            basis(),
            silicon_.crystal_structure,
            silicon_.planewave().kpoint_grid(),
            silicon_.planewave().quantum_system());
        return accumulator.accumulate(silicon_.planewave().quantum_system().number_of_bands(),
                                      1)[0];
    }

    /// ∫ v τ d³r on the density grid.
    [[nodiscard]] Real integral(const std::vector<Real>& potential,
                                const std::vector<Real>& kinetic_energy_density) const {
        Real sum = 0.0;
        for (std::size_t point = 0; point < potential.size(); ++point) {
            sum += potential[point] * kinetic_energy_density[point];
        }
        return sum * silicon_.crystal_structure.cell_volume() /
               static_cast<Real>(basis().fft_rho().total_grid_points());
    }

    /// A v_τ that varies across the cell.
    [[nodiscard]] std::vector<Real> kinetic_potential() const {
        std::vector<Real> potential(density_by_spin_[0].size());
        for (std::size_t point = 0; point < potential.size(); ++point) {
            potential[point] = 0.7 + 0.2 * std::cos(0.05 * static_cast<Real>(point));
        }
        return potential;
    }

    ConvergedSilicon silicon_;
    execution::PlanewaveSerialExecutionPolicy serial_policy_;
    PlanewaveChargeDensitySymmetrizer symmetrizer_;
    /// The density the source reads as the SCF's; a test may change it, as mixing does.
    std::vector<std::vector<Real>> density_by_spin_;
    /// The density of the converged orbitals.
    std::vector<std::vector<Real>> orbital_density_by_spin_;
};

} // namespace

/// Before any orbitals exist, τ is the Thomas-Fermi plus von Weizsäcker estimate of the density.
TEST_F(ComputedSourceFixture, StartsFromTheThomasFermiWeizsaeckerEstimate) {
    const auto computed_source = source();
    const ThomasFermiWeizsaeckerPlanewaveKineticEnergyDensityEstimate estimate(
        basis(), silicon_.crystal_structure);
    EXPECT_EQ(computed_source->values(0), estimate.values_for(density_by_spin_)[0]);
}

/**
 * Once the orbitals are reported, τ is theirs, complete over the k-points: for
 * a density equal to the orbitals' own the von Weizsäcker shift cancels and τ
 * is the accumulator's, exactly.
 */
TEST_F(ComputedSourceFixture, ReadsTheOrbitalsTauOnceTheyExist) {
    const auto computed_source = source();
    const std::vector<Real> estimate = computed_source->values(0);
    computed_source->orbitals_changed(orbital_density_by_spin_);
    const std::vector<Real> of_orbitals = orbital_kinetic_energy_density();
    EXPECT_EQ(computed_source->values(0), of_orbitals);
    EXPECT_NE(computed_source->values(0), estimate);
}

/**
 * For a density the orbitals do not have -- the mixed one -- the functional
 * reads the orbitals' τ with its von Weizsäcker part moved to that density,
 * while ∫ v_τ τ, which the band energy holds through ⟨ψ|H_τ|ψ⟩, keeps the
 * orbitals' own τ.
 */
TEST_F(ComputedSourceFixture, PotentialEnergyIntegratesTheOrbitalsOwnTau) {
    const auto computed_source = source();
    computed_source->orbitals_changed(orbital_density_by_spin_);
    for (Real& value : density_by_spin_[0]) {
        value *= 1.1;
    }
    computed_source->begin_evaluation();
    const std::vector<Real> adjusted = computed_source->values(0);
    const std::vector<Real> of_orbitals = orbital_kinetic_energy_density();
    EXPECT_NE(adjusted, of_orbitals);

    const std::vector<Real> potential = kinetic_potential();
    computed_source->add_derivative(0, potential);
    EXPECT_DOUBLE_EQ(computed_source->potential_energy(), integral(potential, of_orbitals));
    EXPECT_GT(std::abs(integral(potential, adjusted) - integral(potential, of_orbitals)), 1e-6);
}

/// v_τ exists only once the functional has returned it, and is forgotten by a new evaluation.
TEST_F(ComputedSourceFixture, RefusesTheKineticPotentialBeforeAnEvaluation) {
    const auto computed_source = source();
    RecordingPlanewaveDiagonalizer solver;
    EXPECT_THROW(computed_source->hand_kinetic_potential_to(solver, 0), std::logic_error);
    computed_source->orbitals_changed(orbital_density_by_spin_);
    EXPECT_THROW((void)computed_source->potential_energy(), std::logic_error);

    computed_source->add_derivative(0, kinetic_potential());
    computed_source->hand_kinetic_potential_to(solver, 0);
    EXPECT_EQ(solver.kinetic_potentials, (std::vector<std::vector<Real>>{kinetic_potential()}));

    computed_source->begin_evaluation();
    EXPECT_THROW(computed_source->hand_kinetic_potential_to(solver, 0), std::logic_error);
}

/// Before any orbitals, there is no orbital τ for the band energy to hold.
TEST_F(ComputedSourceFixture, RefusesThePotentialEnergyBeforeAnyOrbitals) {
    const auto computed_source = source();
    computed_source->add_derivative(0, kinetic_potential());
    EXPECT_THROW((void)computed_source->potential_energy(), std::logic_error);
}

/**
 * A detached copy reads the current τ and collects its own ∂e/∂τ, which never
 * reaches the source's v_τ.
 */
TEST_F(ComputedSourceFixture, DetachedCopyKeepsItsDerivativeApart) {
    const auto computed_source = source();
    computed_source->orbitals_changed(orbital_density_by_spin_);
    computed_source->add_derivative(0, kinetic_potential());

    const auto detached = computed_source->detached();
    EXPECT_EQ(detached->values(0), computed_source->values(0));
    detached->add_derivative(0, std::vector<Real>(kinetic_potential().size(), 5.0));

    RecordingPlanewaveDiagonalizer solver;
    computed_source->hand_kinetic_potential_to(solver, 0);
    EXPECT_EQ(solver.kinetic_potentials, (std::vector<std::vector<Real>>{kinetic_potential()}));
}

/// A checkpoint records the τ the functional read and the v_τ it returned.
TEST_F(ComputedSourceFixture, LastEvaluationIsTheTauReadAndTheKineticPotentialReturned) {
    const auto computed_source = source();
    computed_source->orbitals_changed(orbital_density_by_spin_);
    computed_source->add_derivative(0, kinetic_potential());
    std::vector<std::vector<Real>> kinetic_energy_density_by_spin;
    std::vector<std::vector<Real>> derivative_by_spin;
    computed_source->last_evaluation(kinetic_energy_density_by_spin, derivative_by_spin);
    EXPECT_EQ(kinetic_energy_density_by_spin,
              (std::vector<std::vector<Real>>{computed_source->values(0)}));
    EXPECT_EQ(derivative_by_spin, (std::vector<std::vector<Real>>{kinetic_potential()}));
}

/// The solver is handed v_τ, a term no local V_xc(r) holds: the source names it.
TEST_F(ComputedSourceFixture, NamesTheTermBeyondTheLocalPotential) {
    EXPECT_TRUE(source()->operator_beyond_local_potential().has_value());
    EXPECT_NO_THROW(source()->dropped_for_functional_of_the_density("pbe"));
}

/**
 * The residual says how far the orbitals' τ moved between two reports of the
 * orbitals. One report cannot show τ to be stationary, and neither can two
 * with no v_τ to weigh the change with; the same orbitals reported twice, with
 * a v_τ in force, have not moved at all.
 */
TEST_F(ComputedSourceFixture, ResidualIsUnconvergedUntilTwoSetsOfOrbitalsAreWeighed) {
    const Real unconverged = unmeasured_kinetic_energy_density_residual;

    const auto without_kinetic_potential = source();
    EXPECT_EQ(without_kinetic_potential->residual(), unconverged);
    without_kinetic_potential->orbitals_changed(orbital_density_by_spin_);
    without_kinetic_potential->orbitals_changed(orbital_density_by_spin_);
    EXPECT_EQ(without_kinetic_potential->residual(), unconverged);

    const auto computed_source = source();
    computed_source->add_derivative(0, kinetic_potential());
    computed_source->orbitals_changed(orbital_density_by_spin_);
    EXPECT_EQ(computed_source->residual(), unconverged);
    computed_source->orbitals_changed(orbital_density_by_spin_);
    EXPECT_EQ(computed_source->residual(), 0.0);
}
