#pragma once

/**
 * create_machine_learned_exchange_correlation_functional() — assemble a learned
 * functional from a model file.
 *
 * What an add-on's registry entry calls: name the runtime the file needs, give
 * the file (with its pinned digest, if it has one) and the feature builder the
 * model was trained with. The model itself comes from
 * create_machine_learned_energy_model(), which finds the runtime and checks the
 * pin; this pairs it with the builder.
 */

#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/factory.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/feature_builder/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_asset.hpp"

namespace q3 {

/**
 * A learned functional called `name`, loaded from `asset` by the runtime called
 * `runtime_name`. `dispersion_parameter_set` names the dispersion parameters the
 * model was trained to be used with (XCFunctional::dispersion_parameter_set()),
 * if any.
 */
inline std::unique_ptr<XCFunctional> create_machine_learned_exchange_correlation_functional(
    const std::string& name,
    const std::string& runtime_name,
    const MachineLearnedModelAsset& asset,
    std::unique_ptr<ExchangeCorrelationFeatureBuilder> feature_builder,
    std::optional<std::string> dispersion_parameter_set = std::nullopt) {
    return std::make_unique<MachineLearnedExchangeCorrelationFunctional>(
        name,
        std::move(feature_builder),
        create_machine_learned_energy_model(name, runtime_name, asset),
        std::move(dispersion_parameter_set));
}

} // namespace q3
