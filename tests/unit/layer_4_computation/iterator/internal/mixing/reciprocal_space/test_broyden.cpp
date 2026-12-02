#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>
#include <vector>

#include "layer_4_computation/iterator/internal/mixing/reciprocal_space/broyden.hpp"

using namespace q3;

// ── Construction and accessors ──────────────────────────────────────

TEST(BroydenMixer, DefaultConstructionSetsDefaults) {
    BroydenMixer mixer;
    EXPECT_DOUBLE_EQ(mixer.mixing_parameter(), 0.7);
    EXPECT_EQ(mixer.history_depth(), 8);
}

TEST(BroydenMixer, CustomParametersAreStored) {
    BroydenMixer mixer(0.3, 4);
    EXPECT_DOUBLE_EQ(mixer.mixing_parameter(), 0.3);
    EXPECT_EQ(mixer.history_depth(), 4);
}

TEST(BroydenMixer, NameReturnsBroyden) {
    BroydenMixer mixer;
    EXPECT_EQ(mixer.name(), "broyden");
}

TEST(BroydenMixer, LastResidualNormInitiallyNegative) {
    BroydenMixer mixer;
    EXPECT_LT(mixer.last_residual_norm(), 0.0);
}

// ── First iteration: linear mixing ─────────────────────────────────

/**
 * On the very first call, the Broyden mixer has no history and must
 * fall back to linear mixing: rho_new = rho_in + alpha * (rho_out - rho_in).
 *
 * We set up a trivial single-spin, single-G-vector scenario with no metric
 * complications to verify the linear mixing formula.
 */
TEST(BroydenMixer, FirstIterationAppliesLinearMixing) {
    Real mixing_parameter = 0.5;
    BroydenMixer mixer(mixing_parameter, 4);

    // Minimal environment: 1 G-vector (G=0 excluded), with unit metric.
    MixerEnvironment environment;
    environment.charge_metric_weights = {0.0, 1.0};
    environment.first_nonzero_g_index = 1;
    environment.is_gamma_only = false;
    environment.number_of_smooth_g_vectors = 0; // 0 means use all
    mixer.initialize(environment);

    // Single spin, 2 G-vectors (G=0 is zeroed out by metric)
    Complex rho_in_g0(0.5, 0.0);
    Complex rho_in_g1(1.0, 0.0);
    Complex rho_out_g0(0.5, 0.0);
    Complex rho_out_g1(3.0, 0.0);

    std::vector<std::vector<Complex>> rho_in_g = {{rho_in_g0, rho_in_g1}};
    std::vector<std::vector<Complex>> rho_out_g = {{rho_out_g0, rho_out_g1}};

    mixer.mix_in_reciprocal_space(rho_in_g, rho_out_g, 1);

    // For G=0: residual = 0, so result = rho_in + alpha * 0 = 0.5
    EXPECT_NEAR(rho_in_g[0][0].real(), 0.5, 1e-12);
    // For G=1: rho_in + alpha * (rho_out - rho_in) = 1.0 + 0.5 * (3.0 - 1.0) = 2.0
    EXPECT_NEAR(rho_in_g[0][1].real(), 2.0, 1e-12);
    EXPECT_NEAR(rho_in_g[0][1].imag(), 0.0, 1e-12);
}

TEST(BroydenMixer, FirstIterationSetsResidualNorm) {
    BroydenMixer mixer(0.7, 4);

    MixerEnvironment environment;
    environment.charge_metric_weights = {0.0, 1.0};
    environment.first_nonzero_g_index = 1;
    environment.is_gamma_only = false;
    environment.number_of_smooth_g_vectors = 0;
    mixer.initialize(environment);

    std::vector<std::vector<Complex>> rho_in_g = {{Complex(0.0, 0.0), Complex(1.0, 0.0)}};
    std::vector<std::vector<Complex>> rho_out_g = {{Complex(0.0, 0.0), Complex(2.0, 0.0)}};

    mixer.mix_in_reciprocal_space(rho_in_g, rho_out_g, 1);

    // Residual norm should be positive after mixing with a non-zero residual
    EXPECT_GT(mixer.last_residual_norm(), 0.0);
}

// ── Reset ───────────────────────────────────────────────────────────

/**
 * Verify that reset() allows the mixer to start fresh. After reset,
 * the next call should behave as a first iteration (linear mixing only).
 */
TEST(BroydenMixer, ResetAllowsFreshStart) {
    BroydenMixer mixer(0.5, 4);

    MixerEnvironment environment;
    environment.charge_metric_weights = {0.0, 1.0};
    environment.first_nonzero_g_index = 1;
    environment.is_gamma_only = false;
    environment.number_of_smooth_g_vectors = 0;
    mixer.initialize(environment);

    // Run two iterations to build up history
    std::vector<std::vector<Complex>> rho_in_g = {{Complex(0.0, 0.0), Complex(1.0, 0.0)}};
    std::vector<std::vector<Complex>> rho_out_g = {{Complex(0.0, 0.0), Complex(2.0, 0.0)}};
    mixer.mix_in_reciprocal_space(rho_in_g, rho_out_g, 1);

    rho_out_g = {{Complex(0.0, 0.0), Complex(2.5, 0.0)}};
    mixer.mix_in_reciprocal_space(rho_in_g, rho_out_g, 1);

    mixer.reset();

    // After reset, perform a first iteration that should be simple linear mixing
    std::vector<std::vector<Complex>> rho_in_fresh = {{Complex(0.0, 0.0), Complex(1.0, 0.0)}};
    std::vector<std::vector<Complex>> rho_out_fresh = {{Complex(0.0, 0.0), Complex(3.0, 0.0)}};
    mixer.mix_in_reciprocal_space(rho_in_fresh, rho_out_fresh, 1);

    // Linear mixing: 1.0 + 0.5 * (3.0 - 1.0) = 2.0
    EXPECT_NEAR(rho_in_fresh[0][1].real(), 2.0, 1e-12);
}

// ── Convergence test ────────────────────────────────────────────────

/**
 * Verify that repeated Broyden mixing steps converge toward a fixed-point
 * density. With linear mixing (alpha=0.5), after many iterations the
 * density should approach the target.
 */
TEST(BroydenMixer, ConvergesTowardFixedPoint) {
    Real mixing_parameter = 0.4;
    int history_depth = 4;
    BroydenMixer mixer(mixing_parameter, history_depth);

    int number_of_g_vectors = 5;

    // G=0 is excluded from the metric (set weight=0, first_nonzero_g_index=1)
    MixerEnvironment environment;
    environment.charge_metric_weights.resize(number_of_g_vectors, 1.0);
    environment.charge_metric_weights[0] = 0.0; // exclude G=0
    environment.first_nonzero_g_index = 1;
    environment.is_gamma_only = false;
    environment.number_of_smooth_g_vectors = 0;
    mixer.initialize(environment);

    // Target density (the fixed point), G=0 is neutral
    std::vector<Complex> target = {Complex(0.0, 0.0),
                                   Complex(1.0, 0.0),
                                   Complex(2.0, 0.0),
                                   Complex(3.0, 0.0),
                                   Complex(4.0, 0.0)};

    // Start with a poor initial guess for G>0
    std::vector<std::vector<Complex>> rho_in_g = {{Complex(0.0, 0.0),
                                                   Complex(0.1, 0.0),
                                                   Complex(0.2, 0.0),
                                                   Complex(0.3, 0.0),
                                                   Complex(0.4, 0.0)}};

    int number_of_iterations = 30;
    for (int iteration = 0; iteration < number_of_iterations; iteration++) {
        // rho_out is always the target (simulating a trivially linear problem)
        std::vector<std::vector<Complex>> rho_out_g = {target};
        mixer.mix_in_reciprocal_space(rho_in_g, rho_out_g, 1);
    }

    /**
     * After many iterations with alpha * (target - current) updates,
     * the density should converge close to the target.
     */
    for (int g_index = 1; g_index < number_of_g_vectors; g_index++) {
        EXPECT_NEAR(rho_in_g[0][g_index].real(), target[g_index].real(), 0.01)
            << "G-vector index " << g_index << " did not converge to target";
    }
}

// ── Gamma-only mode ─────────────────────────────────────────────────

TEST(BroydenMixer, GammaOnlyDoublesResidualNorm) {
    BroydenMixer mixer_gamma(0.5, 4);
    BroydenMixer mixer_no_gamma(0.5, 4);

    MixerEnvironment environment_gamma;
    environment_gamma.charge_metric_weights = {0.0, 1.0};
    environment_gamma.first_nonzero_g_index = 1;
    environment_gamma.is_gamma_only = true;
    environment_gamma.number_of_smooth_g_vectors = 0;
    mixer_gamma.initialize(environment_gamma);

    MixerEnvironment environment_no_gamma;
    environment_no_gamma.charge_metric_weights = {0.0, 1.0};
    environment_no_gamma.first_nonzero_g_index = 1;
    environment_no_gamma.is_gamma_only = false;
    environment_no_gamma.number_of_smooth_g_vectors = 0;
    mixer_no_gamma.initialize(environment_no_gamma);

    std::vector<std::vector<Complex>> rho_in_g1 = {{Complex(0.0, 0.0), Complex(1.0, 0.0)}};
    std::vector<std::vector<Complex>> rho_out_g1 = {{Complex(0.0, 0.0), Complex(3.0, 0.0)}};
    std::vector<std::vector<Complex>> rho_in_g2 = rho_in_g1;
    std::vector<std::vector<Complex>> rho_out_g2 = rho_out_g1;

    mixer_gamma.mix_in_reciprocal_space(rho_in_g1, rho_out_g1, 1);
    mixer_no_gamma.mix_in_reciprocal_space(rho_in_g2, rho_out_g2, 1);

    // Gamma-only residual norm should be 2x the non-gamma version
    EXPECT_NEAR(mixer_gamma.last_residual_norm(), 2.0 * mixer_no_gamma.last_residual_norm(), 1e-12);
}

/**
 * ── G-space BLAS acceleration regression (TODOs.md §2.1) ────────────
 *
 * BroydenMixer::mix_in_reciprocal_space precomputes a metric-scaled copy of
 * each history vector once, then reduces the Gram matrix / projection dot
 * products to plain complex conjugate dot products (BLAS Level-1 style) and
 * the gamma-correction / final mixing updates to BLAS ZAXPY calls, instead
 * of re-applying the per-G metric weight inside the O(history_depth^2) Gram
 * loop. This is mathematically equivalent to the original per-pair weighted
 * loop but NOT guaranteed bit-identical (floating-point multiplication does
 * not distribute exactly over addition for arbitrary, non-power-of-2 metric
 * weights) -- hence the tolerance-based (not exact-equality) checks below.
 *
 * The following test hand-computes the expected result of two mixing steps
 * with a non-uniform, non-unit metric (weights 2.0 and 5.0, deliberately
 * distinct from 1.0) so the metric_scale_factor()/build_metric_scaled_copy()
 * path is genuinely exercised, not trivially satisfied by weight==1.
 */

TEST(BroydenMixer, NonUniformMetricWeightsProduceHandVerifiedResult) {
    Real mixing_parameter = 0.5;
    int history_depth = 4;
    BroydenMixer mixer(mixing_parameter, history_depth);

    MixerEnvironment environment;
    environment.charge_metric_weights = {0.0, 2.0, 5.0};
    environment.first_nonzero_g_index = 1;
    environment.is_gamma_only = false;
    environment.number_of_smooth_g_vectors = 0;
    mixer.initialize(environment);

    std::vector<std::vector<Complex>> rho_in_g = {
        {Complex(0.0, 0.0), Complex(1.0, 0.0), Complex(2.0, 0.0)}};

    /**
     * Iteration 1: no history yet, falls back to linear mixing.
     * rho_in -> [0, 1 + 0.5*(3-1), 2 + 0.5*(5-2)] = [0, 2.0, 3.5]
     */
    std::vector<std::vector<Complex>> rho_out_g_1 = {
        {Complex(0.0, 0.0), Complex(3.0, 0.0), Complex(5.0, 0.0)}};
    mixer.mix_in_reciprocal_space(rho_in_g, rho_out_g_1, 1);
    EXPECT_NEAR(rho_in_g[0][1].real(), 2.0, 1e-9);
    EXPECT_NEAR(rho_in_g[0][2].real(), 3.5, 1e-9);

    /**
     * Iteration 2: exercises the full Gram-matrix/projection/correction path
     * (actual_history == 1, so the Gram "matrix" is the scalar 1.25, its
     * Bunch-Kaufman inverse is 0.8, gamma == -7.0) -- see the branch's PR
     * description / TODOs.md write-up for the full hand-derivation.
     */
    std::vector<std::vector<Complex>> rho_out_g_2 = {
        {Complex(0.0, 0.0), Complex(4.0, 0.0), Complex(7.0, 0.0)}};
    mixer.mix_in_reciprocal_space(rho_in_g, rho_out_g_2, 1);

    EXPECT_NEAR(rho_in_g[0][0].real(), 0.0, 1e-9);
    EXPECT_NEAR(rho_in_g[0][1].real(), -4.0, 1e-9);
    EXPECT_NEAR(rho_in_g[0][2].real(), -7.0, 1e-9);
    EXPECT_NEAR(rho_in_g[0][0].imag(), 0.0, 1e-9);
    EXPECT_NEAR(rho_in_g[0][1].imag(), 0.0, 1e-9);
    EXPECT_NEAR(rho_in_g[0][2].imag(), 0.0, 1e-9);
}

/**
 * ── Two-spin (magnetization channel) coverage ────────────────────────
 *
 * All prior tests in this file are single-spin, so the spin>=1 branch of
 * metric_scale_factor() (flat magnetization metric, no Coulomb 1/G^2 weight)
 * was previously untested. Verify convergence still holds once a real
 * magnetization channel with a nonzero metric weight is mixed alongside
 * the charge channel, through enough iterations to build up a full
 * (actual_history > 1) Gram matrix in the new precompute-and-dot-product path.
 */
TEST(BroydenMixer, TwoSpinChannelsConvergeWithMagnetizationMetric) {
    Real mixing_parameter = 0.4;
    int history_depth = 4;
    BroydenMixer mixer(mixing_parameter, history_depth);

    MixerEnvironment environment;
    environment.charge_metric_weights = {0.0, 1.0, 1.0, 1.0};
    environment.first_nonzero_g_index = 1;
    environment.is_gamma_only = false;
    environment.number_of_smooth_g_vectors = 0;
    environment.magnetization_metric_weight = 1.5;
    mixer.initialize(environment);

    std::vector<Complex> target_total = {
        Complex(0.0, 0.0), Complex(2.0, 0.0), Complex(1.0, 0.0), Complex(0.5, 0.0)};
    std::vector<Complex> target_magnetization = {
        Complex(0.3, 0.0), Complex(0.2, 0.0), Complex(0.1, 0.0), Complex(0.05, 0.0)};

    std::vector<std::vector<Complex>> rho_in_g = {
        {Complex(0.0, 0.0), Complex(0.5, 0.0), Complex(0.2, 0.0), Complex(0.1, 0.0)},
        {Complex(0.1, 0.0), Complex(0.05, 0.0), Complex(0.02, 0.0), Complex(0.01, 0.0)}};

    int number_of_iterations = 40;
    for (int iteration = 0; iteration < number_of_iterations; iteration++) {
        std::vector<std::vector<Complex>> rho_out_g = {target_total, target_magnetization};
        mixer.mix_in_reciprocal_space(rho_in_g, rho_out_g, 2);
    }

    for (int g_index = 1; g_index < 4; g_index++) {
        EXPECT_NEAR(rho_in_g[0][g_index].real(), target_total[g_index].real(), 0.01)
            << "charge channel G-vector index " << g_index << " did not converge";
    }
    for (int g_index = 0; g_index < 4; g_index++) {
        EXPECT_NEAR(rho_in_g[1][g_index].real(), target_magnetization[g_index].real(), 0.01)
            << "magnetization channel G-vector index " << g_index << " did not converge";
    }
}

// ── Auxiliary vector mixed with the density ────────────────────────

namespace {

/// One spin, four G-vectors, G = 0 excluded from the charge metric, no preconditioner.
MixerEnvironment four_vector_environment() {
    MixerEnvironment environment;
    environment.charge_metric_weights = {0.0, 1.0, 0.5, 2.0};
    environment.first_nonzero_g_index = 1;
    environment.is_gamma_only = false;
    environment.number_of_smooth_g_vectors = 0;
    return environment;
}

/**
 * A linear self-consistency map with a fixed point at `target`:
 * ρ_out(G) = target(G) + response(G) (ρ_in(G) − target(G)). The responses
 * differ in sign and size, so linear mixing alone converges slowly and the
 * Broyden history has something to learn.
 */
std::vector<std::vector<Complex>> linear_response(const std::vector<std::vector<Complex>>& rho_in) {
    const std::vector<Complex> target = {
        Complex(0.4, 0.0), Complex(2.0, -0.5), Complex(1.0, 0.25), Complex(0.5, 0.1)};
    const std::vector<Real> response = {0.0, 0.8, -0.5, 0.3};
    std::vector<std::vector<Complex>> rho_out = rho_in;
    for (size_t g_index = 0; g_index < target.size(); g_index++)
        rho_out[0][g_index] =
            target[g_index] + response[g_index] * (rho_in[0][g_index] - target[g_index]);
    return rho_out;
}

/**
 * A fixed linear image of the density's G ≠ 0 components. Mixed with the
 * same coefficients as the density, the image of the inputs must come out as
 * the image of the mixed density.
 */
std::vector<Real> image_of(const std::vector<std::vector<Complex>>& rho) {
    return {rho[0][1].real(),
            rho[0][2].imag(),
            2.0 * rho[0][1].real() - rho[0][3].real(),
            rho[0][3].imag() + 0.5 * rho[0][2].real()};
}

std::vector<std::vector<Complex>> initial_density() {
    return {{Complex(0.4, 0.0), Complex(0.5, 0.1), Complex(0.2, -0.3), Complex(0.1, 0.0)}};
}

} // namespace

/**
 * The density-only form and an empty auxiliary vector must be the same step,
 * to the bit: every run without one -- norm-conserving, ultrasoft -- goes
 * through the second form now.
 */
TEST(BroydenMixer, EmptyAuxiliaryVectorLeavesDensityMixingBitIdentical) {
    BroydenMixer density_only(0.4, 4);
    BroydenMixer with_empty_auxiliary(0.4, 4);
    density_only.initialize(four_vector_environment());
    with_empty_auxiliary.initialize(four_vector_environment());

    auto rho_density_only = initial_density();
    auto rho_with_empty = initial_density();
    for (int iteration = 0; iteration < 12; iteration++) {
        density_only.mix_in_reciprocal_space(
            rho_density_only, linear_response(rho_density_only), 1);
        AuxiliaryMixingVector empty;
        with_empty_auxiliary.mix_in_reciprocal_space(
            rho_with_empty, linear_response(rho_with_empty), 1, empty);
        EXPECT_TRUE(empty.output.empty());
        for (size_t g_index = 0; g_index < rho_density_only[0].size(); g_index++) {
            EXPECT_EQ(rho_with_empty[0][g_index].real(), rho_density_only[0][g_index].real());
            EXPECT_EQ(rho_with_empty[0][g_index].imag(), rho_density_only[0][g_index].imag());
        }
        EXPECT_EQ(with_empty_auxiliary.last_residual_norm(), density_only.last_residual_norm());
    }
}

TEST(BroydenMixer, FirstCallTakesTheLinearStepOnTheAuxiliaryVector) {
    Real mixing_parameter = 0.3;
    BroydenMixer mixer(mixing_parameter, 4);
    mixer.initialize(four_vector_environment());

    auto rho_in = initial_density();
    AuxiliaryMixingVector auxiliary;
    auxiliary.input = {1.0, -2.0, 0.5};
    auxiliary.output = {3.0, -1.0, 0.5};
    auxiliary.metric_weight = 2.0;
    Real density_norm_before = 0.0;
    {
        BroydenMixer density_only(mixing_parameter, 4);
        density_only.initialize(four_vector_environment());
        auto rho_copy = initial_density();
        density_only.mix_in_reciprocal_space(rho_copy, linear_response(rho_copy), 1);
        density_norm_before = density_only.last_residual_norm();
    }
    mixer.mix_in_reciprocal_space(rho_in, linear_response(rho_in), 1, auxiliary);

    EXPECT_NEAR(auxiliary.output[0], 1.0 + 0.3 * 2.0, 1e-14);
    EXPECT_NEAR(auxiliary.output[1], -2.0 + 0.3 * 1.0, 1e-14);
    EXPECT_NEAR(auxiliary.output[2], 0.5, 1e-14);
    // ‖output − input‖² = 4 + 1 + 0, weighted by 2, on top of the density's own norm.
    EXPECT_NEAR(mixer.last_residual_norm(), density_norm_before + 2.0 * 5.0, 1e-12);
}

/**
 * With no weight the auxiliary vector stays out of the norm, so the density
 * is mixed exactly as without it, and the vector is moved by the
 * coefficients the density chose: a linear image of the density comes out as
 * the image of the mixed density, iteration after iteration.
 */
TEST(BroydenMixer, UnweightedAuxiliaryVectorFollowsTheDensityCoefficients) {
    BroydenMixer density_only(0.4, 4);
    BroydenMixer joint(0.4, 4);
    density_only.initialize(four_vector_environment());
    joint.initialize(four_vector_environment());

    auto rho_density_only = initial_density();
    auto rho_joint = initial_density();
    for (int iteration = 0; iteration < 10; iteration++) {
        density_only.mix_in_reciprocal_space(
            rho_density_only, linear_response(rho_density_only), 1);

        auto rho_out = linear_response(rho_joint);
        AuxiliaryMixingVector auxiliary;
        auxiliary.input = image_of(rho_joint);
        auxiliary.output = image_of(rho_out);
        auxiliary.metric_weight = 0.0;
        joint.mix_in_reciprocal_space(rho_joint, rho_out, 1, auxiliary);

        for (size_t g_index = 0; g_index < rho_joint[0].size(); g_index++) {
            EXPECT_EQ(rho_joint[0][g_index].real(), rho_density_only[0][g_index].real());
            EXPECT_EQ(rho_joint[0][g_index].imag(), rho_density_only[0][g_index].imag());
        }
        auto expected = image_of(rho_joint);
        for (size_t index = 0; index < expected.size(); index++)
            EXPECT_NEAR(auxiliary.output[index], expected[index], 1e-12)
                << "iteration " << iteration << ", element " << index;
    }
}

/**
 * Weighted, the vector takes part in choosing the coefficients -- the density
 * no longer follows its density-only path -- and it is still moved by them:
 * the image property holds whatever the coefficients are.
 */
TEST(BroydenMixer, WeightedAuxiliaryVectorShapesTheCoefficientsItIsMovedBy) {
    BroydenMixer density_only(0.4, 4);
    BroydenMixer joint(0.4, 4);
    density_only.initialize(four_vector_environment());
    joint.initialize(four_vector_environment());

    auto rho_density_only = initial_density();
    auto rho_joint = initial_density();
    Real largest_departure = 0.0;
    for (int iteration = 0; iteration < 10; iteration++) {
        density_only.mix_in_reciprocal_space(
            rho_density_only, linear_response(rho_density_only), 1);

        auto rho_out = linear_response(rho_joint);
        AuxiliaryMixingVector auxiliary;
        auxiliary.input = image_of(rho_joint);
        auxiliary.output = image_of(rho_out);
        auxiliary.metric_weight = 3.0;
        joint.mix_in_reciprocal_space(rho_joint, rho_out, 1, auxiliary);

        for (size_t g_index = 0; g_index < rho_joint[0].size(); g_index++)
            largest_departure = std::max(
                largest_departure, std::abs(rho_joint[0][g_index] - rho_density_only[0][g_index]));
        auto expected = image_of(rho_joint);
        for (size_t index = 0; index < expected.size(); index++)
            EXPECT_NEAR(auxiliary.output[index], expected[index], 1e-12)
                << "iteration " << iteration << ", element " << index;
    }
    EXPECT_GT(largest_departure, 1e-8);
}

/**
 * The case the weight exists for: the density is already self-consistent and
 * the auxiliary vector carries a slow mode of its own, invisible to the
 * density's metric. Unweighted, the history holds nothing to extrapolate
 * from and the vector creeps along at the linear rate; weighted, the mixer
 * solves its loop like any other part of the state.
 */
TEST(BroydenMixer, WeightedAuxiliaryVectorLosesASlowModeTheDensityCannotSee) {
    const std::vector<Real> fixed_point = {1.0, -0.5};
    const std::vector<Real> response = {0.95, 0.8};
    auto run = [&](Real metric_weight) {
        BroydenMixer mixer(0.3, 6);
        mixer.initialize(four_vector_environment());
        std::vector<Real> occupations = {0.0, 0.0};
        auto rho = initial_density();
        auto rho_converged = linear_response(rho);
        for (int iteration = 0; iteration < 30; iteration++)
            mixer.mix_in_reciprocal_space(rho_converged, linear_response(rho_converged), 1);
        for (int iteration = 0; iteration < 12; iteration++) {
            auto rho_in = rho_converged;
            AuxiliaryMixingVector auxiliary;
            auxiliary.input = occupations;
            auxiliary.output.resize(occupations.size());
            for (size_t index = 0; index < occupations.size(); index++)
                auxiliary.output[index] =
                    fixed_point[index] +
                    response[index] * (occupations[index] - fixed_point[index]);
            auxiliary.metric_weight = metric_weight;
            mixer.mix_in_reciprocal_space(rho_in, rho_in, 1, auxiliary);
            occupations = auxiliary.output;
        }
        Real error = 0.0;
        for (size_t index = 0; index < occupations.size(); index++)
            error = std::max(error, std::abs(occupations[index] - fixed_point[index]));
        return error;
    };

    EXPECT_LT(run(1.0), 1e-8);
    EXPECT_GT(run(0.0), 0.1);
}

/**
 * Entries without the vector cannot be extrapolated together with entries
 * that have it: the first call that brings one is a first call, exactly as
 * on a fresh mixer.
 */
TEST(BroydenMixer, AuxiliaryVectorJoiningRestartsTheHistory) {
    BroydenMixer seasoned(0.4, 4);
    BroydenMixer fresh(0.4, 4);
    seasoned.initialize(four_vector_environment());
    fresh.initialize(four_vector_environment());

    auto rho = initial_density();
    for (int iteration = 0; iteration < 4; iteration++)
        seasoned.mix_in_reciprocal_space(rho, linear_response(rho), 1);

    auto rho_seasoned = rho;
    auto rho_fresh = rho;
    auto rho_out = linear_response(rho);
    AuxiliaryMixingVector auxiliary_seasoned{{0.5, 1.5}, {1.0, 1.0}, 1.0};
    AuxiliaryMixingVector auxiliary_fresh = auxiliary_seasoned;
    seasoned.mix_in_reciprocal_space(rho_seasoned, rho_out, 1, auxiliary_seasoned);
    fresh.mix_in_reciprocal_space(rho_fresh, rho_out, 1, auxiliary_fresh);

    for (size_t g_index = 0; g_index < rho_fresh[0].size(); g_index++)
        EXPECT_EQ(rho_seasoned[0][g_index], rho_fresh[0][g_index]);
    EXPECT_EQ(auxiliary_seasoned.output, auxiliary_fresh.output);
}

/// History scaled under one weight is in the wrong metric for another.
TEST(BroydenMixer, AuxiliaryWeightChangeRestartsTheHistory) {
    BroydenMixer seasoned(0.4, 4);
    BroydenMixer fresh(0.4, 4);
    seasoned.initialize(four_vector_environment());
    fresh.initialize(four_vector_environment());

    auto rho = initial_density();
    for (int iteration = 0; iteration < 4; iteration++) {
        auto rho_out = linear_response(rho);
        AuxiliaryMixingVector auxiliary{image_of(rho), image_of(rho_out), 1.0};
        seasoned.mix_in_reciprocal_space(rho, rho_out, 1, auxiliary);
    }

    auto rho_seasoned = rho;
    auto rho_fresh = rho;
    auto rho_out = linear_response(rho);
    AuxiliaryMixingVector auxiliary_seasoned{image_of(rho), image_of(rho_out), 2.0};
    AuxiliaryMixingVector auxiliary_fresh = auxiliary_seasoned;
    seasoned.mix_in_reciprocal_space(rho_seasoned, rho_out, 1, auxiliary_seasoned);
    fresh.mix_in_reciprocal_space(rho_fresh, rho_out, 1, auxiliary_fresh);

    for (size_t g_index = 0; g_index < rho_fresh[0].size(); g_index++)
        EXPECT_EQ(rho_seasoned[0][g_index], rho_fresh[0][g_index]);
    EXPECT_EQ(auxiliary_seasoned.output, auxiliary_fresh.output);
}

TEST(BroydenMixer, AuxiliaryVectorWithMismatchedSidesIsRefused) {
    BroydenMixer mixer(0.4, 4);
    mixer.initialize(four_vector_environment());
    auto rho = initial_density();
    AuxiliaryMixingVector auxiliary{{1.0, 2.0}, {1.0, 2.0, 3.0}, 1.0};
    EXPECT_THROW(mixer.mix_in_reciprocal_space(rho, linear_response(rho), 1, auxiliary),
                 std::invalid_argument);
}

/**
 * When ranks share a pool each holds part of the G-vectors, and every sum
 * over them is completed by a reduction. The auxiliary vector is held whole
 * on every rank, so its terms must join a sum after that reduction and not
 * before, or they would be counted once per rank.
 *
 * Stood in for here by a mixer whose metric weights are halved and whose
 * reduction doubles: its sums over G come out as the reference mixer's, and
 * anything else that went through the reduction would come out doubled. The
 * weighted auxiliary vector takes part in the coefficients, so a doubled
 * auxiliary term would move both the density and the vector.
 */
TEST(BroydenMixer, AuxiliaryTermsJoinTheSumsAfterTheReductionOverRanks) {
    BroydenMixer reference(0.4, 4);
    reference.initialize(four_vector_environment());

    BroydenMixer reduced(0.4, 4);
    MixerEnvironment halved_environment = four_vector_environment();
    for (Real& weight : halved_environment.charge_metric_weights)
        weight *= 0.5;
    int number_of_reductions = 0;
    halved_environment.reduce_reciprocal_space_sums = [&](std::vector<Real>& partial_sums) {
        number_of_reductions++;
        for (Real& partial_sum : partial_sums)
            partial_sum *= 2.0;
    };
    reduced.initialize(halved_environment);

    auto rho_reference = initial_density();
    auto rho_reduced = initial_density();
    for (int iteration = 0; iteration < 8; iteration++) {
        auto mix_one = [&](BroydenMixer& mixer, std::vector<std::vector<Complex>>& rho) {
            auto rho_out = linear_response(rho);
            AuxiliaryMixingVector auxiliary;
            auxiliary.input = image_of(rho);
            auxiliary.output = image_of(rho_out);
            auxiliary.metric_weight = 3.0;
            mixer.mix_in_reciprocal_space(rho, rho_out, 1, auxiliary);
            return auxiliary.output;
        };
        auto auxiliary_reference = mix_one(reference, rho_reference);
        auto auxiliary_reduced = mix_one(reduced, rho_reduced);

        EXPECT_NEAR(reduced.last_residual_norm(), reference.last_residual_norm(), 1e-13)
            << "iteration " << iteration;
        for (size_t g_index = 0; g_index < rho_reference[0].size(); g_index++)
            EXPECT_NEAR(std::abs(rho_reduced[0][g_index] - rho_reference[0][g_index]), 0.0, 1e-11)
                << "iteration " << iteration << ", G-vector " << g_index;
        for (size_t index = 0; index < auxiliary_reference.size(); index++)
            EXPECT_NEAR(auxiliary_reduced[index], auxiliary_reference[index], 1e-11)
                << "iteration " << iteration << ", element " << index;
    }
    EXPECT_GT(number_of_reductions, 0)
        << "the reduction was never asked for, so nothing was tested";
}

/**
 * On a dual grid the mixer extrapolates the smooth G-vectors only and leaves
 * the hard ones to the caller. PAW always runs that way, and its occupancies
 * must be moved by the coefficients the smooth part chose: the same
 * coefficients, and so the same mixed vector, as a mixer that was only ever
 * given the smooth G-vectors.
 */
TEST(BroydenMixer, AuxiliaryVectorFollowsTheSmoothGridCoefficientsOnADualGrid) {
    constexpr int number_of_smooth_g_vectors = 3;

    BroydenMixer dual_grid(0.4, 4);
    MixerEnvironment dual_grid_environment = four_vector_environment();
    dual_grid_environment.number_of_smooth_g_vectors = number_of_smooth_g_vectors;
    dual_grid.initialize(dual_grid_environment);

    BroydenMixer smooth_only(0.4, 4);
    MixerEnvironment smooth_only_environment = four_vector_environment();
    smooth_only_environment.charge_metric_weights.resize(number_of_smooth_g_vectors);
    smooth_only.initialize(smooth_only_environment);

    /// An image of the smooth components alone, so both mixers can form it.
    auto smooth_image_of = [](const std::vector<std::vector<Complex>>& rho) {
        return std::vector<Real>{
            rho[0][1].real(), rho[0][2].imag(), 2.0 * rho[0][1].real() - rho[0][2].real()};
    };

    auto rho_dual_grid = initial_density();
    auto rho_smooth_only = initial_density();
    rho_smooth_only[0].resize(number_of_smooth_g_vectors);
    for (int iteration = 0; iteration < 8; iteration++) {
        auto rho_out_dual_grid = linear_response(rho_dual_grid);
        AuxiliaryMixingVector auxiliary_dual_grid;
        auxiliary_dual_grid.input = smooth_image_of(rho_dual_grid);
        auxiliary_dual_grid.output = smooth_image_of(rho_out_dual_grid);
        auxiliary_dual_grid.metric_weight = 3.0;
        dual_grid.mix_in_reciprocal_space(rho_dual_grid, rho_out_dual_grid, 1, auxiliary_dual_grid);

        auto padded = rho_smooth_only;
        padded[0].push_back(Complex(0.0, 0.0));
        auto rho_out_smooth_only = linear_response(padded);
        rho_out_smooth_only[0].resize(number_of_smooth_g_vectors);
        AuxiliaryMixingVector auxiliary_smooth_only;
        auxiliary_smooth_only.input = smooth_image_of(rho_smooth_only);
        auxiliary_smooth_only.output = smooth_image_of(rho_out_smooth_only);
        auxiliary_smooth_only.metric_weight = 3.0;
        smooth_only.mix_in_reciprocal_space(
            rho_smooth_only, rho_out_smooth_only, 1, auxiliary_smooth_only);

        for (int g_index = 0; g_index < number_of_smooth_g_vectors; g_index++)
            EXPECT_NEAR(
                std::abs(rho_dual_grid[0][g_index] - rho_smooth_only[0][g_index]), 0.0, 1e-12)
                << "iteration " << iteration << ", G-vector " << g_index;
        for (size_t index = 0; index < auxiliary_dual_grid.output.size(); index++)
            EXPECT_NEAR(
                auxiliary_dual_grid.output[index], auxiliary_smooth_only.output[index], 1e-12)
                << "iteration " << iteration << ", element " << index;
        auto expected = smooth_image_of(rho_dual_grid);
        for (size_t index = 0; index < expected.size(); index++)
            EXPECT_NEAR(auxiliary_dual_grid.output[index], expected[index], 1e-12)
                << "iteration " << iteration << ", element " << index;
    }
}
