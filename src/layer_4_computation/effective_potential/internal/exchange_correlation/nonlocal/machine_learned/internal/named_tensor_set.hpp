#pragma once

/**
 * NamedTensorSet — the tensors passed to or returned by a model, found by name.
 *
 * A feature builder fills one with the model's inputs; the model answers with
 * another holding the gradient of its energy with respect to each input, under
 * the same names. Looking a tensor up by a name that is absent is an error with
 * the names that are present, because the usual cause is a feature builder and
 * a model that disagree about what the model reads.
 */

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor.hpp"

namespace q3 {

/// An ordered set of tensors with distinct names.
class NamedTensorSet {
  public:
    /// Add `tensor`; throws when its name is taken or its shape does not match its values.
    void add(NamedTensor tensor) {
        if (tensor.number_of_elements() != tensor.values.size()) {
            throw std::invalid_argument(
                "Tensor '" + tensor.name + "' has " + std::to_string(tensor.values.size()) +
                " values but its shape describes " + std::to_string(tensor.number_of_elements()));
        }
        for (const NamedTensor& existing : tensors_) {
            if (existing.name == tensor.name) {
                throw std::invalid_argument("A tensor named '" + tensor.name +
                                            "' is already in the set");
            }
        }
        tensors_.push_back(std::move(tensor));
    }

    /// The tensor called `name`, or nullptr when the set holds none by that name.
    [[nodiscard]] const NamedTensor* find(const std::string& name) const {
        for (const NamedTensor& tensor : tensors_) {
            if (tensor.name == name) {
                return &tensor;
            }
        }
        return nullptr;
    }

    /// The tensor called `name`; throws, listing the names present, when there is none.
    [[nodiscard]] const NamedTensor& at(const std::string& name) const {
        if (const NamedTensor* tensor = find(name)) {
            return *tensor;
        }
        std::string present;
        for (const NamedTensor& tensor : tensors_) {
            present += (present.empty() ? "" : ", ") + tensor.name;
        }
        throw std::out_of_range("No tensor named '" + name + "' in the set (present: " +
                                (present.empty() ? "none" : present) + ")");
    }

    /// Every tensor, in the order added.
    [[nodiscard]] const std::vector<NamedTensor>& tensors() const {
        return tensors_;
    }

    /// Multiply every value of every tensor by `factor`.
    void scale(double factor) {
        for (NamedTensor& tensor : tensors_) {
            for (double& value : tensor.values) {
                value *= factor;
            }
        }
    }

  private:
    std::vector<NamedTensor> tensors_;
};

} // namespace q3
