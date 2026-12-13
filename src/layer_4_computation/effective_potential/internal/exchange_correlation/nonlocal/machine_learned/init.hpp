#pragma once

/**
 * MachineLearnedExchangeCorrelationFunctional — E_xc from a trained model.
 *
 * One class for every learned functional, because what differs between them is
 * held by two collaborators rather than by subclasses:
 *
 *   ExchangeCorrelationFeatureBuilder   which fields the model reads, and in what layout
 *   MachineLearnedEnergyModel           the loaded model: features → energy and gradients
 *
 * evaluate() is the same three steps for all of them: build the features, run
 * the model, and hand the model's gradients back to the feature builder, which
 * applies the chain rule and pushes the result into the potential. The energy
 * and gradients come back in Hartree and are converted to Rydberg here, once.
 *
 * It has no pointwise form (XCFunctional::pointwise() refuses, and
 * give_pointwise_form_to() hands a receiver none). PAW datasets need one for
 * their one-center terms, so such a run stops there, with the one-center
 * terms' refusal. The stress tensor needs the form too, or a strain
 * derivative, which no feature builder computes yet: the run skips it, with the
 * reason XCFunctional::missing_stress_term() gives.
 */

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "layer_0_core/types/constants.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/internal/output.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/feature_builder/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor_set.hpp"

namespace q3 {

/// An exchange-correlation functional evaluated by a machine-learned model.
class MachineLearnedExchangeCorrelationFunctional : public XCFunctional {
  public:
    /**
     * The functional reported as `name`, reading features from `feature_builder`
     * into `model`. `dispersion_parameter_set` names the dispersion parameters
     * the model was trained to be used with, if it was trained with any.
     */
    MachineLearnedExchangeCorrelationFunctional(
        std::string name,
        std::unique_ptr<ExchangeCorrelationFeatureBuilder> feature_builder,
        std::unique_ptr<MachineLearnedEnergyModel> model,
        std::optional<std::string> dispersion_parameter_set = std::nullopt)
        : name_(std::move(name))
        , feature_builder_(std::move(feature_builder))
        , model_(std::move(model))
        , dispersion_parameter_set_(std::move(dispersion_parameter_set)) {
        if (!feature_builder_ || !model_) {
            throw std::invalid_argument("The machine-learned exchange-correlation functional '" +
                                        name_ + "' needs both a feature builder and a model");
        }
    }

    /// Build the features, run the model, and push the gradients back as derivatives.
    [[nodiscard]] Real evaluate(ExchangeCorrelationEvaluation& evaluation) const override {
        const NamedTensorSet features = feature_builder_->build(evaluation);
        MachineLearnedEnergyModelOutput output = model_->evaluate(features);
        // e² = 2 in Rydberg units is the Hartree → Rydberg factor, as in the LibXC wrapper.
        output.feature_gradients.scale(constants::electron_charge_squared_rydberg);
        feature_builder_->pull_back(output.feature_gradients, evaluation);
        return constants::electron_charge_squared_rydberg * output.energy;
    }

    /// What the feature builder says of the features it builds.
    [[nodiscard]] bool reads_kinetic_energy_density() const override {
        return feature_builder_->reads_kinetic_energy_density();
    }

    /// What the feature builder leaves out: the position dependence of its features, if any.
    [[nodiscard]] std::optional<std::string> missing_force_term() const override {
        return feature_builder_->missing_force_term();
    }

    /// The set the model was trained to be used with, as given at construction.
    [[nodiscard]] std::optional<std::string> dispersion_parameter_set() const override {
        return dispersion_parameter_set_;
    }

    /// The name given at construction.
    [[nodiscard]] std::string name() const override {
        return name_;
    }

  private:
    std::string name_;
    std::unique_ptr<ExchangeCorrelationFeatureBuilder> feature_builder_;
    std::unique_ptr<MachineLearnedEnergyModel> model_;
    std::optional<std::string> dispersion_parameter_set_;
};

} // namespace q3
