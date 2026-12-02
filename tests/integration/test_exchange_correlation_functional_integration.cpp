#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/feature_builder/uniform_grid.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/kinetic_test_functionals.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/neighbour_coupling_energy_model.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/registry.hpp"
#include "utils/converged_silicon.hpp"

using namespace q3;
using namespace q3::test_support;

namespace {

/**
 * Register "pz_plus_coupling:<strength>": Perdew-Zunger LDA plus a non-local
 * correction of the given strength, the way an add-on registers a learned
 * correction to a base functional.
 */
void register_corrected_functional() {
    if (exchange_correlation_functional_registry().find("pz_plus_coupling") != nullptr) {
        return;
    }
    exchange_correlation_functional_registry().add(
        std::make_unique<RegisteredExchangeCorrelationFunctional>(
            std::vector<std::string>{"pz_plus_coupling"},
            [](const ExchangeCorrelationFunctionalRequest& request) {
                return perdew_zunger_plus(
                    std::make_unique<MachineLearnedExchangeCorrelationFunctional>(
                        "coupling-" + request.arguments,
                        std::make_unique<UniformGridExchangeCorrelationFeatureBuilder>(),
                        std::make_unique<NeighbourCouplingEnergyModel>(
                            std::stod(request.arguments))),
                    request);
            }));
}

/// The correction's energy at unit strength on `silicon`'s density, in Rydberg.
Real correction_energy_at_unit_strength(const ConvergedSilicon& silicon) {
    const std::vector<Real>& density = silicon.scf_iterator->charge_density_real();
    const std::size_t points = density.size();
    const std::size_t plane =
        points / static_cast<std::size_t>(
                     silicon.planewave().planewave_basis().fft_rho().grid_dimension_1());
    Real pair_sum = 0.0;
    for (std::size_t point = 0; point < points; ++point) {
        pair_sum += density[point] * density[(point + plane) % points];
    }
    // The model's Hartree energy, doubled: coupling 1 × point volume × Σ ρ(i) ρ(i + neighbour).
    return 2.0 * pair_sum * silicon.crystal_structure.cell_volume() / static_cast<Real>(points);
}

} // namespace

/**
 * A full SCF with a functional that is not point-by-point: Perdew-Zunger plus a
 * non-local correction of strength λ, selected by name through the registry.
 *
 * Four things are checked. The SCF converges. At λ = 0 it reproduces plain
 * Perdew-Zunger. The total energy responds to λ as the Hellmann-Feynman theorem
 * says: dE/dλ at λ = 0 is the correction's energy on the unperturbed density
 * (taken from E(+λ) − E(−λ), which cancels the second-order term), so the
 * energy reaches the total with the right units. And the second-order term is
 * negative: the density relaxes in the correction's potential and lowers the
 * energy below the frozen-density value, which is zero if the potential never
 * reaches the Hamiltonian and positive if it arrives with the wrong sign.
 *
 * The first-order check cannot see the potential at all -- that is what
 * "variational" means -- so that the potential is the derivative of the energy
 * is established point by point in the unit tests, by finite differences.
 */
TEST(ExchangeCorrelationFunctionalIntegration, SelfConsistentFieldWithAWholeCellCorrection) {
    register_corrected_functional();

    const ConvergedSilicon base(1, "pz", 1e-10);
    ASSERT_TRUE(base.scf_iterator->is_converged());
    const Real base_energy = base.scf_iterator->total_energy();
    EXPECT_NEAR(
        converged_silicon_total_energy(1, "pz_plus_coupling:0.0", 1e-10), base_energy, 1e-9);

    const Real strength = 0.02;
    const Real plus = converged_silicon_total_energy(1, "pz_plus_coupling:0.02", 1e-10);
    const Real minus = converged_silicon_total_energy(1, "pz_plus_coupling:-0.02", 1e-10);

    const Real expected_slope = correction_energy_at_unit_strength(base);
    const Real measured_slope = (plus - minus) / (2.0 * strength);
    EXPECT_GT(std::abs(expected_slope), 0.1) << "the correction should be a visible energy";
    EXPECT_NEAR(measured_slope, expected_slope, 1e-4 * std::abs(expected_slope));

    const Real relaxation = plus + minus - 2.0 * base_energy;
    EXPECT_LT(relaxation, -1e-6) << "the density should relax in the correction's potential";
}
