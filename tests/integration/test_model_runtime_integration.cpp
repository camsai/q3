/**
 * Compiled into the test binary of every build, so the test list in
 * CMakeLists.txt stays one list, and empty unless the build was configured
 * with a model runtime: -DQ3_WITH_TORCHSCRIPT=ON or -DQ3_WITH_ONNXRUNTIME=ON.
 */
#if defined(Q3_WITH_TORCHSCRIPT) || defined(Q3_WITH_ONNXRUNTIME)

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/factory.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/feature_builder/uniform_grid.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/kinetic_test_functionals.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_runtime/registry.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/slater_exchange_energy_model.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/slater_exchange_model_checks.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/registry.hpp"
#include "utils/converged_silicon.hpp"

using namespace q3;
using namespace q3::test_support;

namespace {

/// The exported Slater-exchange model file each runtime loads.
struct RuntimeModelFile {
    std::string runtime_name;
    std::string file_name;
};

/// The runtimes of this build that have an exported model to load.
std::vector<RuntimeModelFile> available_runtime_model_files() {
    const std::vector<RuntimeModelFile> exported = {{"torchscript", "slater_exchange.pt"},
                                                    {"onnx", "slater_exchange.onnx"}};
    std::vector<RuntimeModelFile> available;
    for (const RuntimeModelFile& candidate : exported) {
        if (machine_learned_model_runtime_registry().find(candidate.runtime_name) != nullptr) {
            available.push_back(candidate);
        }
    }
    return available;
}

/**
 * Register three functionals that are the same physics by three routes:
 * Perdew-Zunger plus Slater exchange evaluated by the C++ stand-in, by the
 * exported model in each runtime this build has.
 */
void register_model_functionals() {
    if (exchange_correlation_functional_registry().find("pz_plus_slater_reference") != nullptr) {
        return;
    }
    exchange_correlation_functional_registry().add(
        std::make_unique<RegisteredExchangeCorrelationFunctional>(
            std::vector<std::string>{"pz_plus_slater_reference"},
            [](const ExchangeCorrelationFunctionalRequest& request) {
                return perdew_zunger_plus(
                    std::make_unique<MachineLearnedExchangeCorrelationFunctional>(
                        "slater-reference",
                        std::make_unique<UniformGridExchangeCorrelationFeatureBuilder>(),
                        std::make_unique<SlaterExchangeEnergyModel>()),
                    request);
            }));
    // Every runtime of this build, each loading the model file of its own format.
    for (const RuntimeModelFile& model_file : available_runtime_model_files()) {
        const std::string runtime_name = model_file.runtime_name;
        const std::string file_name = model_file.file_name;
        exchange_correlation_functional_registry().add(
            std::make_unique<RegisteredExchangeCorrelationFunctional>(
                std::vector<std::string>{"pz_plus_slater_" + runtime_name},
                [runtime_name, file_name](const ExchangeCorrelationFunctionalRequest& request) {
                    return perdew_zunger_plus(
                        create_machine_learned_exchange_correlation_functional(
                            "slater-" + runtime_name,
                            runtime_name,
                            MachineLearnedModelAsset(model_fixture_path(file_name)),
                            std::make_unique<UniformGridExchangeCorrelationFeatureBuilder>()),
                        request);
                }));
    }
}

} // namespace

/**
 * A whole SCF with a functional whose model is loaded from a file by a real
 * runtime. The exported Slater-exchange model, added to Perdew-Zunger, must
 * converge to the same total energy as the same exchange written in C++: the
 * model's energy and potential enter the SCF identically whichever library
 * evaluates them. It runs once per runtime this build was configured with.
 */
TEST(ModelRuntimeIntegration, SelfConsistentFieldAgreesWithTheAnalyticModel) {
    register_model_functionals();
    const std::vector<RuntimeModelFile> model_files = available_runtime_model_files();
    ASSERT_FALSE(model_files.empty());

    const Real plain = converged_silicon_total_energy(1, "pz", 1e-10);
    const Real reference = converged_silicon_total_energy(1, "pz_plus_slater_reference", 1e-10);
    EXPECT_LT(reference, plain - 1.0)
        << "a second exchange term should lower the energy by several Rydberg";

    for (const RuntimeModelFile& model_file : model_files) {
        EXPECT_NEAR(
            converged_silicon_total_energy(1, "pz_plus_slater_" + model_file.runtime_name, 1e-10),
            reference,
            1e-9)
            << model_file.runtime_name;
    }
}

#endif // a model runtime is configured
