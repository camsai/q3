#pragma once

/**
 * MachineLearnedEnergyModelOutput — what one evaluation of a model returns.
 *
 * The energy, and its gradient with respect to every feature tensor the model
 * was given, each under the feature's own name and with the feature's shape. A
 * feature the energy does not depend on may be left out; the feature builder
 * decides which gradients it needs and asks for them by name.
 */

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor_set.hpp"

namespace q3 {

/// Energy and feature gradients from one model evaluation, in Hartree atomic units.
struct MachineLearnedEnergyModelOutput {
    /// The model's energy, in Hartree.
    double energy{0.0};
    /// ∂energy/∂feature for each feature, named and shaped like the feature.
    NamedTensorSet feature_gradients;
};

} // namespace q3
