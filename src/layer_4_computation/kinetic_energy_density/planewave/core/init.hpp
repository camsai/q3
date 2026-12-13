#pragma once

/**
 * PlanewaveCoreKineticEnergyDensity — the kinetic energy density a dataset's
 * core charge carries, as exchange-correlation reads it on the plane-wave grid.
 *
 * Exchange-correlation sees the core charge beside the valence density
 * (CoreCorrectedPlanewaveExchangeCorrelationDensity). A functional that reads τ
 * reads it with that charge, so the charge needs a τ of its own, and where that
 * τ comes from is what the variants differ in:
 *
 *     VonWeizsaeckerPlanewaveCoreKineticEnergyDensity   a charge that comes
 *         with no τ (a norm-conserving or ultrasoft dataset's core
 *         correction): the least a density can have
 *     PseudizedPlanewaveCoreKineticEnergyDensity        a charge whose τ the
 *         datasets tabulate (PAW): their pseudized core τ̃_c
 *     NullPlanewaveCoreKineticEnergyDensity             a run whose functional
 *         does not read τ, which never asks
 *
 * The run's effective potential calculator is given one when it is built
 * (create_planewave_core_kinetic_energy_density() picks the null one for a
 * functional that does not read τ), and the core-corrected density asks it
 * for each spin channel's share and hands it the derivative with respect to τ.
 */

#include <vector>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/init.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/internal/valence_only_derivative.hpp"

namespace q3 {

/// The τ of the core charge, added to the valence τ channel by channel.
class PlanewaveCoreKineticEnergyDensity {
  public:
    virtual ~PlanewaveCoreKineticEnergyDensity() = default;

    /**
     * Add channel `spin_index`'s share of the core's τ to
     * `kinetic_energy_density`, on the owned grid points. `seen` is the density
     * exchange-correlation reads, valence plus core, and `valence` the valence
     * density alone; a variant reads them only if its τ depends on them.
     */
    virtual void add_share(int spin_index,
                           PlanewaveExchangeCorrelationDensity& seen,
                           PlanewaveExchangeCorrelationDensity& valence,
                           std::vector<Real>& kinetic_energy_density) const = 0;

    /**
     * Push into `evaluation` what `derivative`, ∂e/∂τ of channel `spin_index`
     * on the owned grid points, implies through that share: derivatives with
     * respect to the density where the share depends on the density, and a
     * derivative with respect to the atoms' positions where it moves with them.
     *
     * What the share's dependence on the valence density alone implies is not
     * pushed but returned: the valence density feels it and the core charge
     * does not, so the density that asked folds it into the potential and
     * keeps it apart (PlanewaveValenceOnlyDensityDerivative). Empty for a share
     * with no such part.
     */
    [[nodiscard]] virtual PlanewaveValenceOnlyDensityDerivative
    push_share_derivative(int spin_index,
                          PlanewaveExchangeCorrelationDensity& seen,
                          PlanewaveExchangeCorrelationDensity& valence,
                          const std::vector<Real>& derivative,
                          ExchangeCorrelationEvaluation& evaluation) const = 0;
};

} // namespace q3
