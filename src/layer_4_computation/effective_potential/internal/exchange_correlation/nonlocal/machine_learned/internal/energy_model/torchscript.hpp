#pragma once

/**
 * TorchScriptEnergyModel — a MachineLearnedEnergyModel run and differentiated
 * by libtorch.
 *
 * Loads a TorchScript module whose method takes the features as a
 * `Dict[str, Tensor]` and returns the energy in Hartree:
 *
 *     def forward(self, features: Dict[str, Tensor]) -> Tensor
 *
 * The gradients are not part of the module. evaluate() marks every feature as
 * requiring a gradient, runs the method, and back-propagates from the energy,
 * so the potential is the derivative of exactly the energy that was returned,
 * for any module, with nothing for its author to export. A feature the energy
 * does not depend on has no gradient and is left out of the result.
 *
 * Only this class's .cpp includes libtorch. It is compiled when Q3 is
 * configured with -DQ3_WITH_TORCHSCRIPT=ON.
 *
 * A TorchScript archive carries code that runs when it is loaded, so this class
 * loads only bytes whose digest was checked (MachineLearnedModelContents).
 */

#include <memory>
#include <string>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/internal/output.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_contents.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor_set.hpp"

namespace q3 {

/// A TorchScript module evaluated and differentiated by libtorch.
class TorchScriptEnergyModel : public MachineLearnedEnergyModel {
  public:
    /// Load the module in `contents`; `method_name` is the method that returns the energy.
    explicit TorchScriptEnergyModel(const MachineLearnedModelContents& contents,
                                    std::string method_name = "forward");
    ~TorchScriptEnergyModel() override;

    /// Run the method on `features` and back-propagate from the energy to each of them.
    [[nodiscard]] MachineLearnedEnergyModelOutput
    evaluate(const NamedTensorSet& features) const override;

  private:
    /// The libtorch module and the steps of an evaluation, defined where libtorch is included.
    class Module;
    std::unique_ptr<Module> module_;
};

} // namespace q3
