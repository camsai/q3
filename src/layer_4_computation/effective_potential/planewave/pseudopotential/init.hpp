#pragma once

/**
 * PseudopotentialPlanewaveEffectivePotentialCalculator — extends the base
 * effective potential calculator to include the datasets' core charge in the
 * exchange-correlation density.
 *
 * Which density exchange-correlation sees is decided by
 * create_planewave_exchange_correlation_density(): for datasets without a core
 * charge the core charge density vector is empty, and this class behaves
 * identically to the base class. What τ the core charge carries for a
 * functional that reads τ is the PlanewaveCoreKineticEnergyDensity the run
 * builds it with: the least a density can have for a core charge that comes
 * with none (norm-conserving and ultrasoft datasets), the datasets' own for
 * PAW. A functional that does not read τ never asks, and is then given the
 * same potential whichever it is.
 */

#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"
#include "layer_4_computation/effective_potential/planewave/init.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/factory.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/init.hpp"

namespace q3 {

class PseudopotentialPlanewaveEffectivePotentialCalculator
    : public PlanewaveEffectivePotentialCalculator {
  public:
    /**
     * As the base calculator, with the datasets' core charge by global
     * G-vector index, `core_charge_density_g`, and on the density grid points
     * this process owns, `core_charge_density_real` (both empty when no
     * dataset has one, and borrowed for the lifetime of this object), and the
     * τ it carries, `core_kinetic_energy_density`, which this object keeps.
     */
    PseudopotentialPlanewaveEffectivePotentialCalculator(
        const PlanewaveBasis& planewave_basis,
        const Crystal& crystal_structure,
        const XCFunctional& exchange_correlation,
        const execution::PlanewaveExecutionPolicy& execution_policy,
        const std::vector<Complex>& core_charge_density_g,
        const std::vector<Real>& core_charge_density_real,
        std::unique_ptr<PlanewaveCoreKineticEnergyDensity> core_kinetic_energy_density)
        : PlanewaveEffectivePotentialCalculator(
              planewave_basis, crystal_structure, exchange_correlation, execution_policy)
        , core_charge_density_g_(core_charge_density_g)
        , core_charge_density_real_(core_charge_density_real)
        , core_kinetic_energy_density_(std::move(core_kinetic_energy_density)) {
        if (!core_kinetic_energy_density_) {
            throw std::invalid_argument(
                "The effective potential calculator needs the kinetic energy density of the "
                "datasets' core charge.");
        }
    }

  protected:
    /**
     * The valence density plus the datasets' core charge, split equally among
     * spin channels and carrying the core τ this calculator was given, or the
     * valence density alone when the datasets carry no core charge.
     */
    [[nodiscard]] std::unique_ptr<PlanewaveExchangeCorrelationDensity>
    build_exchange_correlation_density(const std::vector<std::vector<Real>>& charge_density_real,
                                       int number_of_spin_components) const override {
        return create_planewave_exchange_correlation_density(planewave_basis_,
                                                             crystal_structure_,
                                                             charge_density_real,
                                                             number_of_spin_components,
                                                             core_charge_density_g_,
                                                             core_charge_density_real_,
                                                             *core_kinetic_energy_density_);
    }

  private:
    const std::vector<Complex>& core_charge_density_g_;
    const std::vector<Real>& core_charge_density_real_;
    std::unique_ptr<PlanewaveCoreKineticEnergyDensity> core_kinetic_energy_density_;
};

} // namespace q3
