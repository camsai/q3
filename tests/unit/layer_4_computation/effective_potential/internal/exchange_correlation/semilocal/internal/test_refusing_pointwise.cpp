/**
 * RefusingPointwiseExchangeCorrelation: every evaluation and every query that
 * picks one stops with the one reason it was given, whichever routine a
 * convention reaches for first.
 */

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/internal/refusing_pointwise.hpp"
#include <gtest/gtest.h>

#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace q3;

namespace {

/// Whether `call` throws a runtime error whose message is `reason`.
bool refuses_with(const std::function<void()>& call, const std::string& reason) {
    try {
        call();
    } catch (const std::runtime_error& error) {
        return std::string(error.what()) == reason;
    }
    return false;
}

} // namespace

TEST(RefusingPointwiseExchangeCorrelationTest, EveryUseRefusesWithItsReason) {
    const std::string reason =
        "this run's functional has no form to rebuild a reference state with";
    const RefusingPointwiseExchangeCorrelation functional(reason);
    const std::vector<Real> density{0.1};
    std::vector<Real> first_output;
    std::vector<Real> second_output;
    std::vector<Real> third_output;
    std::vector<Real> fourth_output;
    std::vector<Real> fifth_output;
    std::vector<Real> sixth_output;

    EXPECT_TRUE(refuses_with([&] { (void)functional.number_of_spin_components(); }, reason));
    EXPECT_TRUE(refuses_with([&] { (void)functional.requires_density_gradient(); }, reason));
    EXPECT_TRUE(
        refuses_with([&] { functional.compute(density, first_output, second_output); }, reason));
    EXPECT_TRUE(refuses_with(
        [&] {
            functional.compute_spin(density, density, first_output, second_output, third_output);
        },
        reason));
    EXPECT_TRUE(refuses_with(
        [&] {
            functional.compute_gradient_corrected(
                density, density, first_output, second_output, third_output);
        },
        reason));
    EXPECT_TRUE(refuses_with(
        [&] {
            functional.compute_gradient_corrected_spin(density,
                                                       density,
                                                       density,
                                                       density,
                                                       density,
                                                       first_output,
                                                       second_output,
                                                       third_output,
                                                       fourth_output,
                                                       fifth_output,
                                                       sixth_output);
        },
        reason));
    EXPECT_TRUE(refuses_with(
        [&] { functional.compute_exchange_correlation_kernel(density, first_output); }, reason));
    EXPECT_TRUE(refuses_with(
        [&] {
            functional.compute_exchange_correlation_kernel_spin(
                density, density, first_output, second_output, third_output);
        },
        reason));
}
