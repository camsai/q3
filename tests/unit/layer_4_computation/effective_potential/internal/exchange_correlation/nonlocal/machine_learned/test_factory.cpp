#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <string>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/factory.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/feature_builder/uniform_grid.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_asset.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/text_coupling_model_runtime.hpp"

using namespace q3;
using q3::test_support::TextCouplingModelRuntime;

/// The functional pairs the builder with the model the named runtime loads, under the given name.
TEST(MachineLearnedExchangeCorrelationFunctionalFactory, LoadsTheModelThroughTheNamedRuntime) {
    TextCouplingModelRuntime::register_once();
    const std::string path = TextCouplingModelRuntime::write_model_file("0.25\n");

    auto functional = create_machine_learned_exchange_correlation_functional(
        "coupling-0.25",
        "text_coupling",
        MachineLearnedModelAsset(path),
        std::make_unique<UniformGridExchangeCorrelationFeatureBuilder>());
    EXPECT_EQ(functional->name(), "coupling-0.25");
}

/// A model the factory cannot load leaves no functional behind; the refusal names the functional.
TEST(MachineLearnedExchangeCorrelationFunctionalFactory, PassesOnTheModelsRefusal) {
    TextCouplingModelRuntime::register_once();
    const std::string path = TextCouplingModelRuntime::write_model_file("0.25\n");
    try {
        (void)create_machine_learned_exchange_correlation_functional(
            "needs-torch",
            "torchscript_not_in_this_build",
            MachineLearnedModelAsset(path),
            std::make_unique<UniformGridExchangeCorrelationFeatureBuilder>());
        FAIL() << "a missing runtime should have been refused";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("needs-torch"), std::string::npos) << error.what();
    }
}
