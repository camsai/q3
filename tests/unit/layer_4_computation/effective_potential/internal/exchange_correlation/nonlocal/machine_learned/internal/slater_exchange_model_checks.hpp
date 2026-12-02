#pragma once

/**
 * Checks shared by the model-runtime tests: every runtime loads the same
 * Slater-exchange model (fixtures/export_slater_exchange_models.py) and must
 * return the same closed-form energy and gradient.
 *
 *     E = C · w · Σ_σ Σ_i |n ρ_σ(i)|^(4/3) / n,      C = −(3/4)(3/π)^(1/3)
 *     ∂E/∂ρ_σ(i) = C · w · (4/3) · (n ρ_σ(i))^(1/3)
 *
 * with n the number of spin channels and w the volume of one grid point, in
 * Hartree.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "layer_0_core/types/constants.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/recording_exchange_correlation_evaluation.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/factory.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/energy_model/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/feature_builder/uniform_grid.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_asset.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_runtime/registry.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor_set.hpp"

namespace q3::test_support {

/// Where the exported test models live (Q3_MACHINE_LEARNED_FIXTURES_DIRECTORY, set by CMake).
inline std::string model_fixture_path(const std::string& file_name) {
    return std::string(Q3_MACHINE_LEARNED_FIXTURES_DIRECTORY) + "/" + file_name;
}

/// The `density` and `lattice_vectors` features of a small skewed cell.
inline NamedTensorSet slater_exchange_features(std::size_t spin_components) {
    NamedTensor density;
    density.name = "density";
    density.shape = {spin_components, 3, 4, 5};
    density.values.resize(spin_components * 60);
    for (std::size_t index = 0; index < density.values.size(); ++index) {
        density.values[index] = 0.01 + 0.002 * static_cast<double>((7 * index) % 31);
    }
    NamedTensorSet features;
    features.add(std::move(density));
    features.add({"lattice_vectors", {3, 3}, {6.0, 0.0, 0.0, 0.5, 5.0, 0.0, 0.0, 0.3, 4.0}});
    return features;
}

/// Compare `model` on one and two spin channels with the closed form, to rounding.
inline void expect_slater_exchange(const MachineLearnedEnergyModel& model) {
    const double prefactor = -0.75 * std::cbrt(3.0 / constants::pi);
    const double point_volume = 6.0 * 5.0 * 4.0 / 60.0;
    for (std::size_t spin_components : {std::size_t{1}, std::size_t{2}}) {
        const NamedTensorSet features = slater_exchange_features(spin_components);
        const std::vector<double>& density = features.at("density").values;
        const double channels = static_cast<double>(spin_components);

        const MachineLearnedEnergyModelOutput output = model.evaluate(features);
        const NamedTensor& gradient = output.feature_gradients.at("density");
        ASSERT_EQ(gradient.shape, features.at("density").shape);

        double expected_energy = 0.0;
        for (std::size_t index = 0; index < density.size(); ++index) {
            const double scaled = channels * density[index];
            expected_energy += prefactor * point_volume * std::pow(scaled, 4.0 / 3.0) / channels;
            EXPECT_NEAR(gradient.values[index],
                        prefactor * point_volume * (4.0 / 3.0) * std::cbrt(scaled),
                        1e-14)
                << spin_components << " spin channel(s), point " << index;
        }
        EXPECT_NEAR(output.energy, expected_energy, 1e-13) << spin_components << " channel(s)";
    }
}

/**
 * The runtime registered as `runtime_name` loads the fixture `file_name` through
 * create_machine_learned_exchange_correlation_functional(), and the functional it
 * makes returns Slater exchange on a small cell: in Rydberg, the energy
 * −(3/4) c Σ ρ^(4/3) w and the potential −c ρ^(1/3), c = 2 (3/π)^(1/3), to rounding.
 */
inline void expect_registered_runtime_yields_slater_exchange(const std::string& runtime_name,
                                                             const std::string& file_name) {
    ASSERT_NE(machine_learned_model_runtime_registry().find(runtime_name), nullptr);
    const auto functional = create_machine_learned_exchange_correlation_functional(
        "slater-" + runtime_name,
        runtime_name,
        MachineLearnedModelAsset(model_fixture_path(file_name)),
        std::make_unique<UniformGridExchangeCorrelationFeatureBuilder>());

    const ExchangeCorrelationEvaluationGrid grid(
        {3, 2, 2}, Matrix3x3({6.0, 0.0, 0.0}, {0.0, 4.0, 0.0}, {0.0, 0.0, 4.0}));
    std::vector<Real> density(12);
    for (std::size_t point = 0; point < density.size(); ++point) {
        density[point] = 0.02 + 0.005 * static_cast<Real>(point);
    }
    RecordingExchangeCorrelationEvaluation evaluation(grid, {density});

    const Real energy = functional->evaluate(evaluation);

    const Real prefactor = 2.0 * std::cbrt(3.0 / constants::pi);
    const Real point_volume = grid.cell_volume() / static_cast<Real>(density.size());
    Real expected_energy = 0.0;
    for (std::size_t point = 0; point < density.size(); ++point) {
        expected_energy -= 0.75 * prefactor * std::pow(density[point], 4.0 / 3.0) * point_volume;
        EXPECT_NEAR(evaluation.density_derivative_by_spin[0][point],
                    -prefactor * std::cbrt(density[point]),
                    1e-13);
    }
    EXPECT_NEAR(energy, expected_energy, 1e-13);
}

} // namespace q3::test_support
