/**
 * The orbital τ source of a run whose valence density is not a density of
 * orbitals alone: it keeps τ consistent with the valence density plus the core
 * charge, where the plain source uses the valence density.
 *
 * Checked on converged silicon with a synthetic core charge, against the von
 * Weizsäcker values computed directly, and on the case the class exists for: a
 * valence density that passes through zero where the core charge keeps the
 * density exchange-correlation sees positive.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

#include "layer_4_computation/charge_density/planewave/brillouin_zone_sum_symmetrizer.hpp"
#include "layer_4_computation/charge_density/planewave/init.hpp"
#include "layer_4_computation/iterator/kohn_sham/planewave/execution/serial.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/accumulator.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/internal/estimate/thomas_fermi_weizsaecker.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/computed.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/computed_core_corrected.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/von_weizsaecker.hpp"
#include "utils/converged_silicon.hpp"

using namespace q3;
using test_support::ConvergedSilicon;

namespace {

/// Converged silicon on a 2³ mesh, a core charge to go with it, and both kinds of source.
class CoreCorrectedComputedSourceFixture : public ::testing::Test {
  protected:
    CoreCorrectedComputedSourceFixture()
        : silicon_(2)
        , density_by_spin_{silicon_.scf_iterator->charge_density_real()}
        , orbital_density_by_spin_(density_by_spin_)
        , core_charge_(density_by_spin_[0].size()) {
        // A smooth positive charge of the size of the valence density.
        for (std::size_t point = 0; point < core_charge_.size(); ++point) {
            core_charge_[point] = 0.02 + 0.01 * std::cos(0.03 * static_cast<Real>(point));
        }
    }

    [[nodiscard]] const PlanewaveBasis& basis() const {
        return silicon_.planewave().planewave_basis();
    }

    [[nodiscard]] PlanewaveBrillouinZoneSumSymmetrizer symmetrizer() const {
        return PlanewaveBrillouinZoneSumSymmetrizer(serial_policy_, symmetrizer_, basis(), 1);
    }

    /**
     * The source under test, borrowing `density_by_spin_` as the run's valence
     * density and `core_charge`, which has to outlive it, as the core charge.
     */
    [[nodiscard]] std::unique_ptr<ComputedPlanewaveKineticEnergyDensitySource>
    core_corrected_source(const std::vector<Real>& core_charge) const {
        return std::make_unique<CoreCorrectedComputedPlanewaveKineticEnergyDensitySource>(
            basis(),
            silicon_.crystal_structure,
            silicon_.planewave().kpoint_grid(),
            silicon_.planewave().quantum_system(),
            density_by_spin_,
            symmetrizer(),
            core_charge);
    }

    /// The plain source on the same run.
    [[nodiscard]] std::unique_ptr<ComputedPlanewaveKineticEnergyDensitySource>
    plain_source() const {
        return std::make_unique<ComputedPlanewaveKineticEnergyDensitySource>(
            basis(),
            silicon_.crystal_structure,
            silicon_.planewave().kpoint_grid(),
            silicon_.planewave().quantum_system(),
            density_by_spin_,
            symmetrizer());
    }

    /// `density` plus the core charge, as one spin channel sees it here.
    [[nodiscard]] std::vector<std::vector<Real>> with_core(const std::vector<Real>& density) const {
        std::vector<Real> sum(density.size());
        for (std::size_t point = 0; point < density.size(); ++point) {
            sum[point] = density[point] + core_charge_[point];
        }
        return {sum};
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

    ConvergedSilicon silicon_;
    execution::PlanewaveSerialExecutionPolicy serial_policy_;
    PlanewaveChargeDensitySymmetrizer symmetrizer_;
    std::vector<std::vector<Real>> density_by_spin_;
    std::vector<std::vector<Real>> orbital_density_by_spin_;
    std::vector<Real> core_charge_;
    /// The core charge of datasets that bring none.
    const std::vector<Real> no_core_charge_;
};

} // namespace

/// Before any orbitals exist, the estimate is that of the valence density plus the core charge.
TEST_F(CoreCorrectedComputedSourceFixture, StartsFromTheEstimateOfTheDensityWithItsCore) {
    const auto source = core_corrected_source(core_charge_);
    const ThomasFermiWeizsaeckerPlanewaveKineticEnergyDensityEstimate estimate(
        basis(), silicon_.crystal_structure);
    EXPECT_EQ(source->values(0), estimate.values_for(with_core(density_by_spin_[0]))[0]);
}

/// At the orbitals' own density the shift cancels to the bit: τ is the orbitals'.
TEST_F(CoreCorrectedComputedSourceFixture, ReadsTheOrbitalsTauAtTheirOwnDensity) {
    const auto source = core_corrected_source(core_charge_);
    source->orbitals_changed(orbital_density_by_spin_);
    EXPECT_EQ(source->values(0), orbital_kinetic_energy_density());
}

/**
 * At another density, the mixed one, the von Weizsäcker part is moved from the
 * orbitals' density to it, both taken with the core charge.
 */
TEST_F(CoreCorrectedComputedSourceFixture, MovesTheVonWeizsaeckerPartWithTheCoreIncluded) {
    const auto source = core_corrected_source(core_charge_);
    source->orbitals_changed(orbital_density_by_spin_);
    for (Real& value : density_by_spin_[0]) {
        value *= 1.1;
    }
    source->begin_evaluation();
    const std::vector<Real> adjusted = source->values(0);

    const PlanewaveVonWeizsaeckerKineticEnergyDensity von_weizsaecker(basis(),
                                                                      silicon_.crystal_structure);
    const std::vector<Real> of_orbitals =
        von_weizsaecker.values(with_core(orbital_density_by_spin_[0]))[0];
    const std::vector<Real> of_density = von_weizsaecker.values(with_core(density_by_spin_[0]))[0];
    const std::vector<Real> orbital_values = orbital_kinetic_energy_density();
    Real largest_shift = 0.0;
    for (std::size_t point = 0; point < adjusted.size(); ++point) {
        ASSERT_DOUBLE_EQ(adjusted[point],
                         orbital_values[point] + (of_density[point] - of_orbitals[point]))
            << "point " << point;
        largest_shift = std::max(largest_shift, std::abs(adjusted[point] - orbital_values[point]));
    }
    EXPECT_GT(largest_shift, 1e-6);
}

/// With no core charge it is the plain source, to the bit.
TEST_F(CoreCorrectedComputedSourceFixture, WithoutACoreChargeItIsThePlainSource) {
    const auto source = core_corrected_source(no_core_charge_);
    const auto plain = plain_source();
    EXPECT_EQ(source->values(0), plain->values(0));
    source->orbitals_changed(orbital_density_by_spin_);
    plain->orbitals_changed(orbital_density_by_spin_);
    for (Real& value : density_by_spin_[0]) {
        value *= 0.9;
    }
    source->begin_evaluation();
    plain->begin_evaluation();
    EXPECT_EQ(source->values(0), plain->values(0));
}

/**
 * The case the class is for. The valence density handed to the source is the
 * orbitals' density minus a charge that exceeds it in places, so it passes
 * through zero there, as a PAW valence density with its compensation charge
 * does; the core charge is that same charge, so the density exchange-correlation
 * sees is the orbitals' own and positive. Moved to a slightly different
 * density, the plain source divides by the valence density and returns τ of
 * 10⁵ and more at such points; this one stays of the size of the orbitals' τ.
 */
TEST_F(CoreCorrectedComputedSourceFixture, StaysFiniteWhereTheValenceDensityPassesThroughZero) {
    std::vector<Real> charge(core_charge_.size());
    for (std::size_t point = 0; point < charge.size(); ++point) {
        // Between 0.6 and 1.4 of the orbitals' density: above it at about half the points.
        charge[point] = orbital_density_by_spin_[0][point] *
                        (1.0 + 0.4 * std::cos(0.37 * static_cast<Real>(point)));
    }
    std::vector<std::vector<Real>> valence_of_orbitals(1, std::vector<Real>(charge.size()));
    for (std::size_t point = 0; point < charge.size(); ++point) {
        valence_of_orbitals[0][point] = orbital_density_by_spin_[0][point] - charge[point];
        density_by_spin_[0][point] = valence_of_orbitals[0][point];
    }
    const auto source = core_corrected_source(charge);
    const auto plain = plain_source();
    source->orbitals_changed(valence_of_orbitals);
    plain->orbitals_changed(valence_of_orbitals);

    // The mixed density: the orbitals' moved by a hundredth of the core-inclusive density.
    for (std::size_t point = 0; point < charge.size(); ++point) {
        density_by_spin_[0][point] =
            valence_of_orbitals[0][point] + 0.01 * orbital_density_by_spin_[0][point];
    }
    source->begin_evaluation();
    plain->begin_evaluation();

    const std::vector<Real> orbital_values = orbital_kinetic_energy_density();
    const Real largest_orbital_value =
        *std::max_element(orbital_values.begin(), orbital_values.end());
    Real largest_core_corrected = 0.0;
    Real largest_plain = 0.0;
    for (std::size_t point = 0; point < charge.size(); ++point) {
        largest_core_corrected =
            std::max(largest_core_corrected, std::abs(source->values(0)[point]));
        largest_plain = std::max(largest_plain, std::abs(plain->values(0)[point]));
    }
    EXPECT_LT(largest_core_corrected, 2.0 * largest_orbital_value);
    EXPECT_GT(largest_plain, 1e5 * largest_orbital_value);
}
