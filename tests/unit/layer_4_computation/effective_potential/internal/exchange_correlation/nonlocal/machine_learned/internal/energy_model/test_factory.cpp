#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/factory.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_asset.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor_set.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/text_coupling_model_runtime.hpp"
#include "utils/sha256.hpp"

using namespace q3;
using q3::test_support::TextCouplingModelRuntime;

/**
 * The runtime named for the file loads it: the model is the one the file describes.
 * Two points of a unit cell, ρ = (1, 2) and coupling 0.25 give
 * E = 0.25 · (1/2) · (1·2 + 2·1) = 0.5.
 */
TEST(MachineLearnedEnergyModelFactory, LoadsTheModelThroughTheNamedRuntime) {
    TextCouplingModelRuntime::register_once();
    const std::string path = TextCouplingModelRuntime::write_model_file("0.25\n");

    const auto model = create_machine_learned_energy_model(
        "coupling", "text_coupling", MachineLearnedModelAsset(path));
    NamedTensorSet features;
    features.add({"density", {1, 2, 1, 1}, {1.0, 2.0}});
    features.add({"lattice_vectors", {3, 3}, {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}});
    const MachineLearnedEnergyModelOutput output = model->evaluate(features);
    EXPECT_DOUBLE_EQ(output.energy, 0.5);
}

/// A build without the runtime says which functional needed it and what it does have.
TEST(MachineLearnedEnergyModelFactory, NamesAMissingRuntime) {
    TextCouplingModelRuntime::register_once();
    const std::string path = TextCouplingModelRuntime::write_model_file("0.25\n");
    try {
        (void)create_machine_learned_energy_model(
            "needs-torch", "torchscript_not_in_this_build", MachineLearnedModelAsset(path));
        FAIL() << "a missing runtime should have been refused";
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("needs-torch"), std::string::npos) << message;
        EXPECT_NE(message.find("torchscript_not_in_this_build"), std::string::npos) << message;
        EXPECT_NE(message.find("text_coupling"), std::string::npos) << message;
    }
}

/// A file that does not match its pin is refused before any runtime reads it.
TEST(MachineLearnedEnergyModelFactory, RefusesAFileThatDoesNotMatchItsPin) {
    TextCouplingModelRuntime::register_once();
    const std::string path = TextCouplingModelRuntime::write_model_file("0.25\n");
    const MachineLearnedModelAsset wrong_pin(path, SHA256::hexadecimal_digest("0.50\n"));
    EXPECT_THROW((void)create_machine_learned_energy_model("pinned", "text_coupling", wrong_pin),
                 std::runtime_error);
}
