#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/model_asset.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/text_coupling_model_runtime.hpp"
#include "utils/sha256.hpp"

using namespace q3;
using q3::test_support::TextCouplingModelRuntime;

/**
 * The pin is what makes a model name mean one file: the matching digest gives
 * the bytes, any other file under the same path is refused, and so is a missing one.
 */
TEST(MachineLearnedModelAsset, RefusesAFileThatDoesNotMatchItsPin) {
    const std::string path = TextCouplingModelRuntime::write_model_file("0.25\n");
    const std::string digest = SHA256::hexadecimal_digest("0.25\n");

    EXPECT_EQ(MachineLearnedModelAsset(path).verified_contents().bytes(), "0.25\n");
    EXPECT_EQ(MachineLearnedModelAsset(path, digest, "energy").verified_contents().entry_point(),
              "energy");

    const MachineLearnedModelAsset wrong_pin(path, SHA256::hexadecimal_digest("0.50\n"));
    EXPECT_THROW((void)wrong_pin.verified_contents(), std::runtime_error);
    EXPECT_THROW((void)MachineLearnedModelAsset(path + ".absent").verified_contents(),
                 std::runtime_error);
}

/// The digest is a query: it reports the file's SHA-256 whatever the pin says.
TEST(MachineLearnedModelAsset, ReportsTheDigestWithoutCheckingThePin) {
    const std::string path = TextCouplingModelRuntime::write_model_file("0.25\n");
    const MachineLearnedModelAsset wrong_pin(path, SHA256::hexadecimal_digest("0.50\n"));
    EXPECT_EQ(wrong_pin.content_sha256(), SHA256::hexadecimal_digest("0.25\n"));
    EXPECT_THROW((void)MachineLearnedModelAsset(path + ".absent").content_sha256(),
                 std::runtime_error);
}
