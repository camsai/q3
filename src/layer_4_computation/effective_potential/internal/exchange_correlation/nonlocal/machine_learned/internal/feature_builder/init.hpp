#pragma once

/**
 * ExchangeCorrelationFeatureBuilder — the translation between Q3's fields and
 * one model's inputs.
 *
 * Models differ far more in what they read than in how they are run: one takes
 * the density on the whole uniform grid, another takes density, gradient and
 * kinetic energy density on grid points grouped by atom. That difference is
 * this class and nothing else. build() pulls the fields the model depends on
 * from the evaluation and lays them out as the named tensors the model expects;
 * pull_back() takes the model's gradients with respect to those tensors and
 * pushes the corresponding derivatives into the evaluation -- the chain rule
 * from features back to fields, including any weights or partitions the
 * features were built with.
 *
 * Supporting a new model is therefore usually one new feature builder, with the
 * functional, the runtime and the SCF untouched.
 *
 * Gradients arrive already converted to Rydberg.
 */

#include <optional>
#include <string>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor_set.hpp"

namespace q3 {

/// Builds a model's feature tensors and folds its gradients back into the potential.
class ExchangeCorrelationFeatureBuilder {
  public:
    virtual ~ExchangeCorrelationFeatureBuilder() = default;

    /// The model's inputs for this evaluation.
    [[nodiscard]] virtual NamedTensorSet build(ExchangeCorrelationEvaluation& evaluation) const = 0;

    /**
     * Push the derivatives implied by `feature_gradients` (∂E/∂feature, Rydberg) into
     * `evaluation`.
     */
    virtual void pull_back(const NamedTensorSet& feature_gradients,
                           ExchangeCorrelationEvaluation& evaluation) const = 0;

    /**
     * The force term left out when the features depend on the atomic positions
     * and pull_back() does not differentiate that completely; none for features
     * of the density alone. See XCFunctional::missing_force_term().
     */
    [[nodiscard]] virtual std::optional<std::string> missing_force_term() const {
        return std::nullopt;
    }

    /**
     * Whether build() reads the kinetic energy density; see XCFunctional. A builder
     * that does pushes a τ derivative from every pull_back(), zero where the model
     * does not depend on it.
     */
    [[nodiscard]] virtual bool reads_kinetic_energy_density() const {
        return false;
    }
};

} // namespace q3
