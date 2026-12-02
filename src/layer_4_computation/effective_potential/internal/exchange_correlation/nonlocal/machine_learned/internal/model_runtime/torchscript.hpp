#pragma once

/**
 * TorchScriptModelRuntime — loads machine-learned models stored as TorchScript
 * archives.
 *
 * Registered as `torchscript` when Q3 is configured with
 * -DQ3_WITH_TORCHSCRIPT=ON. A model it loads is a TorchScriptEnergyModel, which
 * differentiates the module at run time; the module only has to return the
 * energy. The method called is the asset's entry point, `forward` when it names
 * none.
 */

#include <memory>
#include <string>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/torchscript.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_contents.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_runtime/init.hpp"

namespace q3 {

/// The model runtime for TorchScript files.
class TorchScriptModelRuntime : public MachineLearnedModelRuntime {
  public:
    /// The TorchScript module in `contents`, differentiated by libtorch.
    [[nodiscard]] std::unique_ptr<MachineLearnedEnergyModel>
    load(const MachineLearnedModelContents& contents) const override {
        const std::string method_name =
            contents.entry_point().empty() ? std::string("forward") : contents.entry_point();
        return std::make_unique<TorchScriptEnergyModel>(contents, method_name);
    }
};

} // namespace q3
