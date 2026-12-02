#pragma once

/**
 * MachineLearnedEnergyModel — a loaded model: feature tensors in, energy and its
 * gradients out.
 *
 * The narrowest thing Q3 needs from a machine-learned functional, and all it
 * knows about one. How the gradients are obtained is the model's business --
 * reverse-mode differentiation in a TorchScript or ONNX runtime, or a closed
 * form -- as long as they are the derivatives of the energy it returns, to
 * double precision. An SCF converges on the potential, so a gradient that is
 * only approximately the derivative of the energy shows up as an SCF that
 * stalls or a total energy that is not variational.
 *
 * Energies are in Hartree, the convention machine-learned functionals are
 * trained and published in; MachineLearnedExchangeCorrelationFunctional converts
 * to Q3's Rydberg.
 */

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/internal/output.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor_set.hpp"

namespace q3 {

/// A model that maps named feature tensors to an energy and its feature gradients.
class MachineLearnedEnergyModel {
  public:
    virtual ~MachineLearnedEnergyModel() = default;

    /// The energy for `features`, and its gradient with respect to each of them.
    [[nodiscard]] virtual MachineLearnedEnergyModelOutput
    evaluate(const NamedTensorSet& features) const = 0;
};

} // namespace q3
