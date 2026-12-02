#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <vector>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/gradient_exported.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/tensor_program/init.hpp"

using namespace q3;

namespace {

/// A tensor program that returns whatever it was built with, and records its inputs.
class FixedOutputTensorProgram : public MachineLearnedTensorProgram {
  public:
    explicit FixedOutputTensorProgram(NamedTensorSet outputs) : outputs_(std::move(outputs)) {}

    [[nodiscard]] NamedTensorSet run(const NamedTensorSet& inputs) const override {
        last_inputs = inputs;
        return outputs_;
    }

    mutable NamedTensorSet last_inputs;

  private:
    NamedTensorSet outputs_;
};

NamedTensorSet density_feature() {
    NamedTensorSet features;
    features.add({"density", {1, 2}, {0.25, 0.5}});
    return features;
}

} // namespace

/**
 * `energy` becomes the energy and every `<feature>_gradient` output becomes the
 * gradient of that feature; other outputs are not gradients and are ignored.
 */
TEST(GradientExportedEnergyModel, SortsOutputsIntoEnergyAndGradients) {
    NamedTensorSet outputs;
    outputs.add({"energy", {1}, {-1.5}});
    outputs.add({"density_gradient", {1, 2}, {3.0, 4.0}});
    outputs.add({"lattice_vectors_gradient", {3, 3}, std::vector<double>(9, 0.5)});
    outputs.add({"diagnostic", {1}, {7.0}});
    auto program = std::make_unique<FixedOutputTensorProgram>(std::move(outputs));
    const FixedOutputTensorProgram* program_view = program.get();
    const GradientExportedEnergyModel model(std::move(program));

    const MachineLearnedEnergyModelOutput output = model.evaluate(density_feature());

    EXPECT_EQ(program_view->last_inputs.at("density").values, (std::vector<double>{0.25, 0.5}));
    EXPECT_DOUBLE_EQ(output.energy, -1.5);
    EXPECT_EQ(output.feature_gradients.tensors().size(), 2u);
    EXPECT_EQ(output.feature_gradients.at("density").values, (std::vector<double>{3.0, 4.0}));
    EXPECT_EQ(output.feature_gradients.at("density").shape, (std::vector<std::size_t>{1, 2}));
    EXPECT_EQ(output.feature_gradients.at("lattice_vectors").values.size(), 9u);
    EXPECT_THROW((void)output.feature_gradients.at("diagnostic"), std::out_of_range);
}

/// A program that does not return the one total energy is not an energy model.
TEST(GradientExportedEnergyModel, RefusesAMissingOrNonScalarEnergy) {
    NamedTensorSet no_energy;
    no_energy.add({"density_gradient", {1, 2}, {3.0, 4.0}});
    const GradientExportedEnergyModel without_energy(
        std::make_unique<FixedOutputTensorProgram>(std::move(no_energy)));
    EXPECT_THROW((void)without_energy.evaluate(density_feature()), std::out_of_range);

    NamedTensorSet energy_per_point;
    energy_per_point.add({"energy", {2}, {-1.0, -0.5}});
    const GradientExportedEnergyModel per_point(
        std::make_unique<FixedOutputTensorProgram>(std::move(energy_per_point)));
    EXPECT_THROW((void)per_point.evaluate(density_feature()), std::runtime_error);

    EXPECT_THROW(GradientExportedEnergyModel(nullptr), std::invalid_argument);
}
