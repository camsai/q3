#pragma once

/**
 * GradientExportedEnergyModel — an energy model whose gradients are outputs of
 * the program itself.
 *
 * For runtimes that only evaluate a graph. The model's author exports, next to
 * the energy, the derivative of the energy with respect to each feature the
 * potential needs; this class reads them back by name:
 *
 *   energy              one value, Hartree
 *   <feature>_gradient  ∂energy/∂<feature>, shaped like <feature>
 *
 * So a model reading `density` returns `energy` and `density_gradient`. Every
 * output whose name ends in `_gradient` is taken as one; a feature with no such
 * output is one the energy is not differentiated with respect to.
 *
 * It works with any MachineLearnedTensorProgram, so a new inference-only
 * runtime gets the whole energy-model contract by implementing run().
 */

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/internal/output.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor_set.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/tensor_program/init.hpp"

namespace q3 {

/// Reads the energy and its feature gradients from a tensor program's outputs.
class GradientExportedEnergyModel : public MachineLearnedEnergyModel {
  public:
    /// The model computed by `program`, which must return `energy` and the gradients.
    explicit GradientExportedEnergyModel(std::unique_ptr<MachineLearnedTensorProgram> program)
        : program_(std::move(program)) {
        if (!program_) {
            throw std::invalid_argument("A gradient-exported energy model needs a tensor program");
        }
    }

    /// Run the program and sort its outputs into the energy and the feature gradients.
    [[nodiscard]] MachineLearnedEnergyModelOutput
    evaluate(const NamedTensorSet& features) const override {
        const NamedTensorSet outputs = program_->run(features);

        const NamedTensor& energy = outputs.at("energy");
        if (energy.values.size() != 1) {
            throw std::runtime_error("The model's 'energy' output has " +
                                     std::to_string(energy.values.size()) +
                                     " values; it must be the one total energy");
        }

        MachineLearnedEnergyModelOutput output;
        output.energy = energy.values.front();
        const std::string suffix = "_gradient";
        for (const NamedTensor& tensor : outputs.tensors()) {
            const bool is_gradient =
                tensor.name.size() > suffix.size() &&
                tensor.name.compare(tensor.name.size() - suffix.size(), suffix.size(), suffix) == 0;
            if (is_gradient) {
                NamedTensor gradient = tensor;
                gradient.name.resize(tensor.name.size() - suffix.size());
                output.feature_gradients.add(std::move(gradient));
            }
        }
        return output;
    }

  private:
    std::unique_ptr<MachineLearnedTensorProgram> program_;
};

} // namespace q3
