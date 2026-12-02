#pragma once

/**
 * The model runtime registry: the formats this build can load a
 * machine-learned model from, by name.
 *
 * Core seeds it with the runtimes it was configured with, each behind its own
 * opt-in build flag because each brings a large library:
 *
 *   torchscript   -DQ3_WITH_TORCHSCRIPT=ON    libtorch; differentiates at run time
 *   onnx          -DQ3_WITH_ONNXRUNTIME=ON    ONNX Runtime; gradients exported in the graph
 *
 * A default build has neither and the registry is empty. An add-on may add a
 * runtime of its own from its registration function. Either way a runtime is
 * available to every functional under one name, so two add-ons that both ship
 * TorchScript models share one runtime rather than each linking its own.
 */

#include <memory>
#include <string>
#include <vector>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_runtime/init.hpp"
#include "utils/named_factory.hpp"
#include "utils/registry.hpp"

#ifdef Q3_WITH_TORCHSCRIPT
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_runtime/torchscript.hpp"
#endif
#ifdef Q3_WITH_ONNXRUNTIME
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_runtime/onnx.hpp"
#endif

namespace q3 {

/// The registry create_machine_learned_exchange_correlation_functional() finds runtimes in.
inline Registry<NamedFactory<MachineLearnedModelRuntime>>&
machine_learned_model_runtime_registry() {
    static Registry<NamedFactory<MachineLearnedModelRuntime>> registry = [] {
        Registry<NamedFactory<MachineLearnedModelRuntime>> seeded;
#ifdef Q3_WITH_TORCHSCRIPT
        seeded.add(std::make_unique<NamedFactory<MachineLearnedModelRuntime>>(
            std::vector<std::string>{"torchscript"},
            [] { return std::make_unique<TorchScriptModelRuntime>(); }));
#endif
#ifdef Q3_WITH_ONNXRUNTIME
        seeded.add(std::make_unique<NamedFactory<MachineLearnedModelRuntime>>(
            std::vector<std::string>{"onnx"}, [] { return std::make_unique<OnnxModelRuntime>(); }));
#endif
        return seeded;
    }();
    return registry;
}

} // namespace q3
