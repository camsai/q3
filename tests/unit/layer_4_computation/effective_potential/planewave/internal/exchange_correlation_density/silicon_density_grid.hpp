#pragma once

/**
 * SiliconDensityGrid — FCC silicon's density grid with a smooth synthetic
 * valence density on it, for the exchange-correlation density tests: they are
 * about which density a functional sees and its derivatives, which need a real
 * plane-wave grid but not a converged density.
 */

#include <cmath>
#include <vector>

#include "layer_0_core/types/constants.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/iterator/kohn_sham/planewave/execution/serial.hpp"

namespace q3::test_support {

/// Two-atom silicon, its plane-wave basis and a positive valence density per spin channel.
struct SiliconDensityGrid {
    /**
     * The cell with `number_of_spin_components` channels of the smooth density,
     * on the basis of `wavefunction_cutoff` and `density_cutoff` (Rydberg): a test
     * that needs a finer grid than the default asks for one.
     */
    explicit SiliconDensityGrid(int number_of_spin_components,
                                Real wavefunction_cutoff = 6.0,
                                Real density_cutoff = 24.0) {
        std::vector<AtomSpecies> species = {AtomSpecies{"Si", 28.0855, 4.0, "Si.upf"}};
        std::vector<Atom> atoms = {Atom{0, {0.875, 0.875, 0.875}}, Atom{0, {0.125, 0.125, 0.125}}};
        crystal = Crystal::from_input_data(2, 10.0, species, atoms);
        basis.generate(execution_policy, crystal, wavefunction_cutoff, density_cutoff);

        const FFTGrid& grid = basis.fft_rho();
        const int dimension_1 = grid.grid_dimension_1();
        const int dimension_2 = grid.grid_dimension_2();
        const int dimension_3 = grid.grid_dimension_3();
        valence_density.assign(number_of_spin_components,
                               std::vector<Real>(grid.total_grid_points()));
        for (int spin = 0; spin < number_of_spin_components; ++spin) {
            for (int index_1 = 0; index_1 < dimension_1; ++index_1) {
                for (int index_2 = 0; index_2 < dimension_2; ++index_2) {
                    for (int index_3 = 0; index_3 < dimension_3; ++index_3) {
                        const Real phase_1 = constants::two_pi * index_1 / dimension_1;
                        const Real phase_3 = constants::two_pi * index_3 / dimension_3;
                        valence_density[spin]
                                       [(index_1 * dimension_2 + index_2) * dimension_3 + index_3] =
                                           0.03 + 0.004 * spin + 0.01 * std::cos(phase_1) +
                                           0.005 * std::sin(phase_3 + 0.2 * spin);
                    }
                }
            }
        }
    }

    /// A uniform core charge of `per_channel` per spin channel: on the grid and by G-vector.
    void add_uniform_core_charge(Real per_channel) {
        core_charge_density_real.assign(
            static_cast<std::size_t>(basis.fft_rho().total_grid_points()),
            per_channel * static_cast<Real>(valence_density.size()));
        basis.rho_r_to_g(core_charge_density_real, core_charge_density_g);
    }

    execution::PlanewaveSerialExecutionPolicy execution_policy;
    Crystal crystal;
    PlanewaveBasis basis;
    std::vector<std::vector<Real>> valence_density;
    std::vector<Real> core_charge_density_real;
    std::vector<Complex> core_charge_density_g;
};

} // namespace q3::test_support
