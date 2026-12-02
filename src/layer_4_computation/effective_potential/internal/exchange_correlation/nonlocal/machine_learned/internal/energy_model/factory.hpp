#pragma once

/**
 * create_machine_learned_energy_model() — the energy model stored in a model file.
 *
 * The one place a model file becomes a model: the runtime that reads its format is
 * looked up by name in machine_learned_model_runtime_registry(), so asking for one
 * this build does not have is an error that lists the ones it does, and the runtime
 * is handed the file's bytes only after they were checked against the pinned digest
 * (MachineLearnedModelAsset::verified_contents()). Which
 * MachineLearnedEnergyModel comes back (TorchScriptEnergyModel,
 * GradientExportedEnergyModel over an ONNX program, ...) is the runtime's choice.
 */

#include <memory>
#include <stdexcept>
#include <string>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_asset.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_runtime/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_runtime/registry.hpp"

namespace q3 {

/**
 * The model in `asset`, loaded by the runtime called `runtime_name`. `functional_name`
 * names the functional that needs it in a refusal.
 */
inline std::unique_ptr<MachineLearnedEnergyModel>
create_machine_learned_energy_model(const std::string& functional_name,
                                    const std::string& runtime_name,
                                    const MachineLearnedModelAsset& asset) {
    const auto* runtime_factory = machine_learned_model_runtime_registry().find(runtime_name);
    if (runtime_factory == nullptr) {
        const std::string available =
            machine_learned_model_runtime_registry().canonical_names(", ");
        throw std::runtime_error("The exchange-correlation functional '" + functional_name +
                                 "' needs the model runtime '" + runtime_name +
                                 "', which this build of Q3 does not have (available: " +
                                 (available.empty() ? "none" : available) + ")");
    }
    return runtime_factory->create()->load(asset.verified_contents());
}

} // namespace q3
