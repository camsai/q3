/**
 * Compiled into the test binary of every build, so the test list in
 * CMakeLists.txt stays one list, and empty unless the build was configured
 * with TorchScript runtime: -DQ3_WITH_TORCHSCRIPT=ON.
 */
#ifdef Q3_WITH_TORCHSCRIPT

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/recording_exchange_correlation_evaluation.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/factory.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/feature_builder/uniform_grid.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_runtime/registry.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_runtime/torchscript.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/slater_exchange_model_checks.hpp"

using namespace q3;

/**
 * The exported module returns only the energy; libtorch's reverse-mode
 * differentiation must give the closed-form gradient, for one and two spin
 * channels, to rounding.
 */
TEST(TorchScriptModelRuntime, DifferentiatesTheSlaterExchangeModel) {
    const MachineLearnedModelAsset asset(test_support::model_fixture_path("slater_exchange.pt"));
    const auto model = TorchScriptModelRuntime().load(asset.verified_contents());
    test_support::expect_slater_exchange(*model);
}

/**
 * The whole path a registered functional takes: the runtime found by name in
 * the registry, the file loaded, and the model's Hartree gradient per grid
 * value turned into V_x = −2 (3/π)^(1/3) ρ^(1/3) Rydberg at every point.
 */
TEST(TorchScriptModelRuntime, IsRegisteredAndYieldsTheSlaterPotential) {
    test_support::expect_registered_runtime_yields_slater_exchange("torchscript",
                                                                   "slater_exchange.pt");
}

/// A file that is not a TorchScript archive is refused with the file's name.
TEST(TorchScriptModelRuntime, RefusesAFileThatIsNotAModel) {
    const MachineLearnedModelAsset not_a_model(
        test_support::model_fixture_path("export_slater_exchange_models.py"));
    try {
        (void)TorchScriptModelRuntime().load(not_a_model.verified_contents());
        FAIL() << "loading a Python source file as TorchScript should have failed";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("export_slater_exchange_models.py"),
                  std::string::npos)
            << error.what();
    }
}

#endif // Q3_WITH_TORCHSCRIPT
