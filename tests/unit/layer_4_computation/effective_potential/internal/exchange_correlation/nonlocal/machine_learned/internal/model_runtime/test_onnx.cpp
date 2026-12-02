/**
 * Compiled into the test binary of every build, so the test list in
 * CMakeLists.txt stays one list, and empty unless the build was configured
 * with ONNX runtime: -DQ3_WITH_ONNXRUNTIME=ON.
 */
#ifdef Q3_WITH_ONNXRUNTIME

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/recording_exchange_correlation_evaluation.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/factory.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/feature_builder/uniform_grid.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_runtime/onnx.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_runtime/registry.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/slater_exchange_model_checks.hpp"

using namespace q3;

/**
 * The exported graph returns the energy and its density gradient; both must be
 * the closed form, for one and two spin channels, to rounding -- in double
 * precision end to end.
 */
TEST(OnnxModelRuntime, EvaluatesTheSlaterExchangeModel) {
    const MachineLearnedModelAsset asset(test_support::model_fixture_path("slater_exchange.onnx"));
    const auto model = OnnxModelRuntime().load(asset.verified_contents());
    test_support::expect_slater_exchange(*model);
}

/**
 * The whole path a registered functional takes: the runtime found by name in
 * the registry, the file loaded, and the exported gradient turned into
 * V_x = −2 (3/π)^(1/3) ρ^(1/3) Rydberg at every point.
 */
TEST(OnnxModelRuntime, IsRegisteredAndYieldsTheSlaterPotential) {
    test_support::expect_registered_runtime_yields_slater_exchange("onnx", "slater_exchange.onnx");
}

#endif // Q3_WITH_ONNXRUNTIME
