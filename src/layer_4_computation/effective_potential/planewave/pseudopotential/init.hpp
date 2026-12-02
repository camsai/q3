#pragma once

/**
 * NormConservingPlanewaveEffectivePotentialCalculator — extends the base
 * effective potential calculator to include the nonlinear core correction (NLCC)
 * core charge density in the exchange-correlation density.
 *
 * Which density exchange-correlation sees is decided by
 * create_planewave_exchange_correlation_density(): for pseudopotentials without
 * NLCC the core charge density vector is empty, and this class behaves
 * identically to the base class.
 */

#include <memory>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"
#include "layer_4_computation/effective_potential/planewave/init.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/factory.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/init.hpp"

namespace q3 {

class NormConservingPlanewaveEffectivePotentialCalculator
    : public PlanewaveEffectivePotentialCalculator {
  public:
    NormConservingPlanewaveEffectivePotentialCalculator(
        const PlanewaveBasis& planewave_basis,
        const Crystal& crystal_structure,
        const XCFunctional& exchange_correlation,
        const execution::PlanewaveExecutionPolicy& execution_policy,
        const std::vector<Complex>& core_charge_density_g)
        : PlanewaveEffectivePotentialCalculator(
              planewave_basis, crystal_structure, exchange_correlation, execution_policy)
        , core_charge_density_g_(core_charge_density_g) {}

  protected:
    /**
     * The valence density plus the NLCC core charge, split equally among spin
     * channels, or the valence density alone when the pseudopotentials carry
     * no core charge.
     */
    [[nodiscard]] std::unique_ptr<PlanewaveExchangeCorrelationDensity>
    build_exchange_correlation_density(const std::vector<std::vector<Real>>& charge_density_real,
                                       int number_of_spin_components) const override {
        return create_planewave_exchange_correlation_density(planewave_basis_,
                                                             crystal_structure_,
                                                             charge_density_real,
                                                             number_of_spin_components,
                                                             core_charge_density_g_,
                                                             core_charge_density_real());
    }

  private:
    /**
     * The core charge on the real-space grid, transformed the first time it is
     * asked for and kept, since it is constant throughout the SCF; empty when
     * there is no core charge.
     */
    [[nodiscard]] const std::vector<Real>& core_charge_density_real() const {
        if (!core_charge_density_g_.empty() && cached_core_charge_density_real_.empty()) {
            planewave_basis_.rho_g_to_r(core_charge_density_g_, cached_core_charge_density_real_);
        }
        return cached_core_charge_density_real_;
    }

    const std::vector<Complex>& core_charge_density_g_;
    mutable std::vector<Real> cached_core_charge_density_real_;
};

} // namespace q3
