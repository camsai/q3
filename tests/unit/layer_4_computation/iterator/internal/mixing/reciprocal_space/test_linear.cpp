#include <gtest/gtest.h>

#include <complex>
#include <stdexcept>
#include <vector>

#include "layer_4_computation/iterator/internal/mixing/reciprocal_space/linear.hpp"

using namespace q3;

namespace {

/// One spin, three G-vectors, G = 0 excluded from the charge metric, no preconditioner.
MixerEnvironment three_vector_environment() {
    MixerEnvironment environment;
    environment.charge_metric_weights = {0.0, 1.0, 0.5};
    environment.first_nonzero_g_index = 1;
    environment.is_gamma_only = false;
    environment.number_of_smooth_g_vectors = 0;
    return environment;
}

} // namespace

TEST(LinearMixer, NameReturnsLinear) {
    LinearMixer mixer;
    EXPECT_EQ(mixer.name(), "linear");
}

/**
 * ρ_new = ρ_in + α (ρ_out − ρ_in) on every G ≠ 0, with the total charge at
 * G = 0 left where it was.
 */
TEST(LinearMixer, StepMovesTheDensityAFractionOfTheWay) {
    LinearMixer mixer(0.25);
    mixer.initialize(three_vector_environment());

    std::vector<std::vector<Complex>> rho_in = {
        {Complex(1.0, 0.0), Complex(2.0, 1.0), Complex(-1.0, 0.5)}};
    std::vector<std::vector<Complex>> rho_out = {
        {Complex(1.5, 0.0), Complex(4.0, -1.0), Complex(1.0, 0.5)}};
    mixer.mix_in_reciprocal_space(rho_in, rho_out, 1);

    EXPECT_NEAR(rho_in[0][0].real(), 1.0, 1e-14);
    EXPECT_NEAR(rho_in[0][1].real(), 2.5, 1e-14);
    EXPECT_NEAR(rho_in[0][1].imag(), 0.5, 1e-14);
    EXPECT_NEAR(rho_in[0][2].real(), -0.5, 1e-14);
    EXPECT_NEAR(rho_in[0][2].imag(), 0.5, 1e-14);
}

/**
 * The auxiliary vector takes the step the density takes, and its weighted
 * ‖output − input‖² joins the density's norm.
 */
TEST(LinearMixer, AuxiliaryVectorTakesTheSameStep) {
    LinearMixer mixer(0.25);
    mixer.initialize(three_vector_environment());

    std::vector<std::vector<Complex>> rho_in = {
        {Complex(1.0, 0.0), Complex(2.0, 0.0), Complex(-1.0, 0.0)}};
    std::vector<std::vector<Complex>> rho_out = {
        {Complex(1.0, 0.0), Complex(4.0, 0.0), Complex(1.0, 0.0)}};
    AuxiliaryMixingVector auxiliary;
    auxiliary.input = {0.0, 2.0};
    auxiliary.output = {4.0, 1.0};
    auxiliary.metric_weight = 3.0;
    mixer.mix_in_reciprocal_space(rho_in, rho_out, 1, auxiliary);

    EXPECT_NEAR(auxiliary.output[0], 1.0, 1e-14);
    EXPECT_NEAR(auxiliary.output[1], 1.75, 1e-14);
    // Density: 1.0·|2|² + 0.5·|2|² = 6; auxiliary: 3·(16 + 1) = 51.
    EXPECT_NEAR(mixer.last_residual_norm(), 6.0 + 51.0, 1e-12);
}

TEST(LinearMixer, AuxiliaryVectorWithMismatchedSidesIsRefused) {
    LinearMixer mixer(0.25);
    mixer.initialize(three_vector_environment());
    std::vector<std::vector<Complex>> rho_in = {
        {Complex(1.0, 0.0), Complex(2.0, 0.0), Complex(-1.0, 0.0)}};
    auto rho_out = rho_in;
    AuxiliaryMixingVector auxiliary{{1.0}, {1.0, 2.0}, 0.0};
    EXPECT_THROW(mixer.mix_in_reciprocal_space(rho_in, rho_out, 1, auxiliary),
                 std::invalid_argument);
}
