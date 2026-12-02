/**
 * Compiled into the test binary of every build, so the test list in
 * CMakeLists.txt stays one list, and empty unless the build was configured
 * with ONNX runtime: -DQ3_WITH_ONNXRUNTIME=ON.
 */
#ifdef Q3_WITH_ONNXRUNTIME

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_asset.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor_set.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/slater_exchange_model_checks.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/tensor_program/onnx.hpp"

using namespace q3;

/**
 * The same model exported with its outputs narrowed to single precision is
 * refused: it would otherwise run and return an energy good to seven digits.
 */
TEST(OnnxTensorProgram, RefusesSinglePrecisionOutputs) {
    const OnnxTensorProgram program(
        MachineLearnedModelAsset(
            test_support::model_fixture_path("slater_exchange_single_precision.onnx"))
            .verified_contents());
    try {
        (void)program.run(test_support::slater_exchange_features(1));
        FAIL() << "single-precision outputs should have been refused";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("not double precision"), std::string::npos)
            << error.what();
    }
}

/// A graph input the features do not include is named, with the features that are present.
TEST(OnnxTensorProgram, NamesAMissingInput) {
    const OnnxTensorProgram program(
        MachineLearnedModelAsset(test_support::model_fixture_path("slater_exchange.onnx"))
            .verified_contents());
    NamedTensorSet only_density;
    only_density.add({"density", {1, 1, 1, 1}, {0.1}});
    try {
        (void)program.run(only_density);
        FAIL() << "a missing input should have been refused";
    } catch (const std::out_of_range& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("lattice_vectors"), std::string::npos) << message;
        EXPECT_NE(message.find("density"), std::string::npos) << message;
    }
}

/// A file that is not an ONNX graph is refused with the file's name.
TEST(OnnxTensorProgram, RefusesAFileThatIsNotAModel) {
    try {
        const OnnxTensorProgram program(
            MachineLearnedModelAsset(
                test_support::model_fixture_path("export_slater_exchange_models.py"))
                .verified_contents());
        FAIL() << "loading a Python source file as ONNX should have failed";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("export_slater_exchange_models.py"),
                  std::string::npos)
            << error.what();
    }
}

#endif // Q3_WITH_ONNXRUNTIME
