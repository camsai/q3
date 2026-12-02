#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/torchscript.hpp"

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <torch/script.h>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor.hpp"

namespace q3 {

/**
 * The libtorch side of one loaded model.
 *
 * Each step of an evaluation is a method of its own: turning a feature into a
 * tensor, running the entry point, and reading the gradients back. Keeping them
 * here, where libtorch is included, is what keeps libtorch out of the header.
 */
class TorchScriptEnergyModel::Module {
  public:
    /// Load the module in `contents`, whose method `method_name` returns the energy.
    Module(const MachineLearnedModelContents& contents, std::string method_name)
        : method_name_(std::move(method_name)) {
        try {
            std::istringstream archive(contents.bytes());
            module_ = torch::jit::load(archive, torch::kCPU);
            module_.eval();
            // Only the features are differentiated; the model's own weights are fixed.
            for (const torch::Tensor& parameter : module_.parameters()) {
                torch::Tensor(parameter).set_requires_grad(false);
            }
        } catch (const c10::Error& error) {
            throw std::runtime_error("libtorch could not load the TorchScript model '" +
                                     contents.file_path() + "': " + error.what_without_backtrace());
        }
    }

    /// The energy for `features`, and its gradient with respect to each feature it depends on.
    [[nodiscard]] MachineLearnedEnergyModelOutput evaluate(const NamedTensorSet& features) const {
        c10::Dict<std::string, torch::Tensor> inputs;
        std::vector<torch::Tensor> leaves;
        leaves.reserve(features.tensors().size());
        for (const NamedTensor& feature : features.tensors()) {
            torch::Tensor leaf = leaf_tensor(feature);
            inputs.insert(feature.name, leaf);
            leaves.push_back(leaf);
        }
        torch::Tensor energy = total_energy(inputs);
        energy.backward();

        MachineLearnedEnergyModelOutput output;
        output.energy = energy.item<double>();
        output.feature_gradients = feature_gradients(features, leaves);
        return output;
    }

  private:
    /**
     * `feature` as a tensor with storage of its own. A real feature is a leaf the
     * energy is differentiated with respect to; an integer one (a count, an index)
     * is passed as a 64-bit integer and never differentiated, since the energy is
     * not a function of it.
     */
    [[nodiscard]] torch::Tensor leaf_tensor(const NamedTensor& feature) const {
        const std::vector<std::int64_t> shape(feature.shape.begin(), feature.shape.end());
        // A tensor with a zero extent has no buffer to borrow; zeros() builds it from the shape.
        torch::Tensor leaf = torch::zeros(shape, torch::kFloat64);
        if (!feature.values.empty()) {
            // from_blob() borrows the buffer; clone() gives the tensor storage of its own.
            leaf =
                torch::from_blob(const_cast<double*>(feature.values.data()), shape, torch::kFloat64)
                    .clone();
        }
        if (feature.holds_integers) {
            return leaf.to(torch::kInt64);
        }
        leaf.set_requires_grad(true);
        return leaf;
    }

    /**
     * The entry point's value for `inputs`: one double-precision total energy. Anything
     * else is refused, since single precision leaves an energy good to about seven
     * digits and a potential worse than that.
     */
    [[nodiscard]] torch::Tensor
    total_energy(const c10::Dict<std::string, torch::Tensor>& inputs) const {
        torch::Tensor energy;
        try {
            energy = module_.get_method(method_name_)({inputs}).toTensor();
        } catch (const c10::Error& error) {
            throw std::runtime_error("The TorchScript model failed in '" + method_name_ +
                                     "': " + error.what_without_backtrace());
        }
        if (energy.scalar_type() != torch::kFloat64) {
            throw std::runtime_error(
                "The TorchScript model returned an energy that is not double precision. Keep the "
                "model in float64 throughout: single precision leaves an energy good to about "
                "seven digits.");
        }
        if (energy.numel() != 1) {
            throw std::runtime_error("The TorchScript model returned " +
                                     std::to_string(energy.numel()) +
                                     " values; it must return the one total energy");
        }
        return energy.sum();
    }

    /**
     * The gradient of the energy with respect to each leaf, under its feature's name.
     * A feature the energy does not depend on has no gradient and is left out.
     */
    [[nodiscard]] NamedTensorSet feature_gradients(const NamedTensorSet& features,
                                                   const std::vector<torch::Tensor>& leaves) const {
        NamedTensorSet gradients;
        for (std::size_t index = 0; index < leaves.size(); ++index) {
            const torch::Tensor gradient = leaves[index].grad();
            if (!gradient.defined()) {
                continue;
            }
            const torch::Tensor contiguous = gradient.contiguous();
            NamedTensor tensor;
            tensor.name = features.tensors()[index].name;
            tensor.shape = features.tensors()[index].shape;
            const double* data = contiguous.data_ptr<double>();
            tensor.values.assign(data, data + contiguous.numel());
            gradients.add(std::move(tensor));
        }
        return gradients;
    }

    /// get_method() is not const on a libtorch module, though running a method leaves it as it was.
    mutable torch::jit::script::Module module_;
    std::string method_name_;
};

TorchScriptEnergyModel::TorchScriptEnergyModel(const MachineLearnedModelContents& contents,
                                               std::string method_name)
    : module_(std::make_unique<Module>(contents, std::move(method_name))) {}

TorchScriptEnergyModel::~TorchScriptEnergyModel() = default;

MachineLearnedEnergyModelOutput
TorchScriptEnergyModel::evaluate(const NamedTensorSet& features) const {
    return module_->evaluate(features);
}

} // namespace q3
