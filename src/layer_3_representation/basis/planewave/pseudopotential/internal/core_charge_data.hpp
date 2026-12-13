#pragma once

/**
 * CoreChargeData — NLCC core charge density data and interpolation.
 *
 * Uses the pre-computed CoreChargeDensityTable for interpolation, avoiding
 * redundant Bessel transforms during initialization. Holds the charge in both
 * forms its readers want: by G-vector, and on the density grid points this
 * process owns, transformed once here so that every reader borrows the same
 * field instead of transforming it again.
 */

#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_3_representation/basis/planewave/internal/sum_of_atomic_radial_functions.hpp"
#include "layer_3_representation/basis/planewave/pseudopotential/internal/core_charge_density_table.hpp"
#include "layer_3_representation/pseudopotential/set.hpp"

namespace q3 {

class CoreChargeData {
  public:
    CoreChargeData() = default;

    /**
     * Initialize using the pre-built CoreChargeDensityTable to avoid
     * redundant Bessel transforms. Computes ρ_core(G) via interpolation.
     */
    void initialize(const Crystal& crystal_structure,
                    const PlanewaveBasis& planewave_basis,
                    const PseudopotentialSet& pseudopotential_set,
                    const CoreChargeDensityTable& core_charge_density_table) {
        const int number_of_species_types = static_cast<int>(pseudopotential_set.size());

        // Check if any species has NLCC
        has_nonlinear_core_correction_ = false;
        for (int type_index = 0; type_index < number_of_species_types; type_index++) {
            if (pseudopotential_set[type_index].has_nonlinear_core_correction) {
                has_nonlinear_core_correction_ = true;
                break;
            }
        }

        if (!has_nonlinear_core_correction_)
            return;

        /**
         * ρ_core(G) from the table, each rank its own density G-vectors, completed by one
         * reduction (sum_of_atomic_radial_functions()); a species without a core charge
         * adds nothing. One rank of a device build holds every G-vector, which made a
         * serial loop here a visible part of its setup, so the entries are threaded.
         */
        core_charge_density_reciprocal_ = sum_of_atomic_radial_functions(
            crystal_structure,
            planewave_basis,
            number_of_species_types,
            [&](int type_index, Real q_value) {
                return pseudopotential_set[type_index].has_nonlinear_core_correction
                           ? core_charge_density_table.interpolate(type_index, q_value)
                           : 0.0;
            });
        planewave_basis.rho_g_to_r(core_charge_density_reciprocal_, core_charge_density_real_);
    }

    [[nodiscard]] bool has_nonlinear_core_correction() const {
        return has_nonlinear_core_correction_;
    }

    [[nodiscard]] const std::vector<Complex>& core_charge_density_reciprocal() const {
        return core_charge_density_reciprocal_;
    }

    /// The same charge on the density grid points this process owns; empty when no dataset has one.
    [[nodiscard]] const std::vector<Real>& core_charge_density_real() const {
        return core_charge_density_real_;
    }

  private:
    bool has_nonlinear_core_correction_{false};
    std::vector<Complex> core_charge_density_reciprocal_;
    std::vector<Real> core_charge_density_real_;
};

} // namespace q3
