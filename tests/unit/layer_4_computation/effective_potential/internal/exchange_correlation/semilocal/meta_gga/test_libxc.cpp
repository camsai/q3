/**
 * Tests for LibXCMetaGGAExchangeCorrelationFunctional, the LibXC meta-GGAs that
 * read the kinetic energy density.
 *
 * The derivative tests hold ρ, ∇ρ and τ at a few independent points and compare
 * every derivative the functional pushes with a central difference of the energy
 * it returns, for r2SCAN, SCAN and TPSS, unpolarized and spin-polarized. The SCF
 * tests run r2SCAN and TPSS to self-consistency on two-atom silicon, on a mesh
 * and at a single Γ point, the run that needs the density symmetrization.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <xc_funcs.h>

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/factory.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/internal/grid.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/internal/vector_field.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/meta_gga/libxc.hpp"
#include "utils/converged_silicon.hpp"

using namespace q3;

namespace {

/// ρ, ∇ρ and τ per spin channel at independent points.
struct MetaGGAFields {
    std::vector<std::vector<Real>> density;
    std::vector<ExchangeCorrelationEvaluationVectorField> gradient;
    std::vector<std::vector<Real>> kinetic_energy_density;
};

/**
 * An evaluation that holds its fields in memory and sums every derivative pushed
 * to it, so a functional's pushes can be compared with differences of its energy.
 */
class InMemoryMetaGGAEvaluation : public ExchangeCorrelationEvaluation {
  public:
    explicit InMemoryMetaGGAEvaluation(MetaGGAFields fields)
        : fields_(std::move(fields)), grid_(one_cubic_bohr_per_point(fields_.density[0].size())) {
        const std::size_t points = fields_.density[0].size();
        const std::size_t channels = fields_.density.size();
        density_derivative.assign(channels, std::vector<Real>(points, 0.0));
        kinetic_energy_density_derivative.assign(channels, std::vector<Real>(points, 0.0));
        gradient_derivative.resize(channels);
        for (ExchangeCorrelationEvaluationVectorField& field : gradient_derivative) {
            field.x.assign(points, 0.0);
            field.y.assign(points, 0.0);
            field.z.assign(points, 0.0);
        }
    }

    [[nodiscard]] int number_of_spin_components() const override {
        return static_cast<int>(fields_.density.size());
    }
    [[nodiscard]] const std::vector<Real>& density(int spin_index) const override {
        return fields_.density[static_cast<std::size_t>(spin_index)];
    }
    [[nodiscard]] const ExchangeCorrelationEvaluationVectorField&
    density_gradient(int spin_index) override {
        return fields_.gradient[static_cast<std::size_t>(spin_index)];
    }
    [[nodiscard]] const std::vector<Real>& kinetic_energy_density(int spin_index) override {
        return fields_.kinetic_energy_density[static_cast<std::size_t>(spin_index)];
    }
    void add_kinetic_energy_density_derivative(int spin_index,
                                               const std::vector<Real>& derivative) override {
        add(kinetic_energy_density_derivative[static_cast<std::size_t>(spin_index)], derivative);
    }
    [[nodiscard]] const std::vector<Vector3D>& atomic_positions() const override {
        return atomic_positions_;
    }
    [[nodiscard]] const ExchangeCorrelationEvaluationGrid& whole_cell_grid() const override {
        return grid_;
    }
    [[nodiscard]] Real
    integrate_pointwise(const PointwiseExchangeCorrelation& /*kernel*/) override {
        throw std::logic_error("A meta-GGA is not integrated point by point");
    }
    void add_density_derivative(int spin_index, const std::vector<Real>& derivative) override {
        add(density_derivative[static_cast<std::size_t>(spin_index)], derivative);
    }
    void add_density_gradient_derivative(
        int spin_index, const ExchangeCorrelationEvaluationVectorField& derivative) override {
        ExchangeCorrelationEvaluationVectorField& total =
            gradient_derivative[static_cast<std::size_t>(spin_index)];
        add(total.x, derivative.x);
        add(total.y, derivative.y);
        add(total.z, derivative.z);
    }
    void add_position_derivative(const std::vector<Vector3D>& /*derivative*/) override {
        throw std::logic_error("A meta-GGA has no position derivative");
    }

    std::vector<std::vector<Real>> density_derivative;
    std::vector<ExchangeCorrelationEvaluationVectorField> gradient_derivative;
    std::vector<std::vector<Real>> kinetic_energy_density_derivative;

  private:
    /// A row of `points` cells of one bohr³, so the energy is the plain sum of the energy density.
    static ExchangeCorrelationEvaluationGrid one_cubic_bohr_per_point(std::size_t points) {
        return ExchangeCorrelationEvaluationGrid(
            {static_cast<int>(points), 1, 1},
            Matrix3x3({static_cast<Real>(points), 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}));
    }

    static void add(std::vector<Real>& total, const std::vector<Real>& addition) {
        ASSERT_EQ(total.size(), addition.size());
        for (std::size_t point = 0; point < total.size(); ++point) {
            total[point] += addition[point];
        }
    }

    MetaGGAFields fields_;
    ExchangeCorrelationEvaluationGrid grid_;
    std::vector<Vector3D> atomic_positions_;
};

/**
 * Six points per channel spanning the range a solid's valence density covers,
 * each τ above its von Weizsäcker bound |∇ρ|²/(8ρ) by a multiple of the uniform
 * gas value that keeps the iso-orbital indicator away from 1, where SCAN's
 * switching function is steepest. The second channel, when there is one, differs
 * from the first, so the cross terms of the gradient are exercised.
 */
MetaGGAFields sample_fields(int spin_components) {
    const std::vector<Real> densities{0.012, 0.035, 0.08, 0.15, 0.24, 0.41};
    const std::vector<Real> gradient_scales{0.004, 0.02, 0.05, 0.09, 0.07, 0.03};
    const std::vector<Real> uniform_gas_multiples{0.35, 0.6, 1.7, 2.6, 0.45, 3.4};
    const Real uniform_gas_prefactor = 0.3 * std::pow(3.0 * M_PI * M_PI, 2.0 / 3.0);
    MetaGGAFields fields;
    for (int spin = 0; spin < spin_components; ++spin) {
        const Real channel_scale = spin == 0 ? 1.0 : 0.63;
        std::vector<Real> density;
        ExchangeCorrelationEvaluationVectorField gradient;
        std::vector<Real> kinetic_energy_density;
        for (std::size_t point = 0; point < densities.size(); ++point) {
            const Real rho = channel_scale * densities[point] / spin_components;
            const Real scale = channel_scale * gradient_scales[point] / spin_components;
            const Real x = scale * (0.8 + 0.1 * static_cast<Real>(spin));
            const Real y = -scale * 0.45;
            const Real z = scale * (0.3 - 0.2 * static_cast<Real>(spin));
            /**
             * The uniform-gas value of the channel's τ: a channel of density ρ
             * holds a spin-polarized gas, (3/10)(6π²)^(2/3) ρ^(5/3); for one
             * unpolarized channel, (3/10)(3π²)^(2/3) ρ^(5/3).
             */
            const Real uniform_gas = uniform_gas_prefactor *
                                     std::pow(static_cast<Real>(spin_components), 2.0 / 3.0) *
                                     std::pow(rho, 5.0 / 3.0);
            const Real von_weizsaecker = (x * x + y * y + z * z) / (8.0 * rho);
            density.push_back(rho);
            gradient.x.push_back(x);
            gradient.y.push_back(y);
            gradient.z.push_back(z);
            kinetic_energy_density.push_back(von_weizsaecker +
                                             uniform_gas_multiples[point] * uniform_gas);
        }
        fields.density.push_back(density);
        fields.gradient.push_back(gradient);
        fields.kinetic_energy_density.push_back(kinetic_energy_density);
    }
    return fields;
}

Real energy_of(const XCFunctional& functional, const MetaGGAFields& fields) {
    InMemoryMetaGGAEvaluation evaluation(fields);
    return functional.evaluate(evaluation);
}

/**
 * Compare `pushed` at every point and channel with the central difference of the
 * energy when `field_of(fields, spin)[point]` is moved, by a step relative to the
 * value.
 */
void expect_matches_difference(
    const XCFunctional& functional,
    const MetaGGAFields& fields,
    const std::vector<std::vector<Real>>& pushed,
    const std::function<std::vector<Real>&(MetaGGAFields&, std::size_t)>& field_of,
    const std::string& field_name) {
    for (std::size_t spin = 0; spin < fields.density.size(); ++spin) {
        for (std::size_t point = 0; point < fields.density[spin].size(); ++point) {
            MetaGGAFields moved = fields;
            const Real value = field_of(moved, spin)[point];
            const Real step = 1e-5 * std::max(std::abs(value), 1e-3);
            field_of(moved, spin)[point] = value + step;
            const Real energy_up = energy_of(functional, moved);
            field_of(moved, spin)[point] = value - step;
            const Real energy_down = energy_of(functional, moved);
            const Real difference = (energy_up - energy_down) / (2.0 * step);
            const Real derivative = pushed[spin][point];
            EXPECT_NEAR(derivative, difference, 1e-7 + 2e-6 * std::abs(difference))
                << functional.name() << ": d/d" << field_name << " of channel " << spin
                << " at point " << point;
        }
    }
}

/// Every derivative `functional` pushes, checked against differences of its energy.
void expect_derivatives_match_differences(const XCFunctional& functional, int spin_components) {
    const MetaGGAFields fields = sample_fields(spin_components);
    InMemoryMetaGGAEvaluation evaluation(fields);
    (void)functional.evaluate(evaluation);

    expect_matches_difference(
        functional,
        fields,
        evaluation.density_derivative,
        [](MetaGGAFields& moved, std::size_t spin) -> std::vector<Real>& {
            return moved.density[spin];
        },
        "rho");
    expect_matches_difference(
        functional,
        fields,
        evaluation.kinetic_energy_density_derivative,
        [](MetaGGAFields& moved, std::size_t spin) -> std::vector<Real>& {
            return moved.kinetic_energy_density[spin];
        },
        "tau");

    std::vector<std::vector<Real>> pushed_x;
    std::vector<std::vector<Real>> pushed_y;
    std::vector<std::vector<Real>> pushed_z;
    for (const ExchangeCorrelationEvaluationVectorField& field : evaluation.gradient_derivative) {
        pushed_x.push_back(field.x);
        pushed_y.push_back(field.y);
        pushed_z.push_back(field.z);
    }
    expect_matches_difference(
        functional,
        fields,
        pushed_x,
        [](MetaGGAFields& moved, std::size_t spin) -> std::vector<Real>& {
            return moved.gradient[spin].x;
        },
        "(grad rho)_x");
    expect_matches_difference(
        functional,
        fields,
        pushed_y,
        [](MetaGGAFields& moved, std::size_t spin) -> std::vector<Real>& {
            return moved.gradient[spin].y;
        },
        "(grad rho)_y");
    expect_matches_difference(
        functional,
        fields,
        pushed_z,
        [](MetaGGAFields& moved, std::size_t spin) -> std::vector<Real>& {
            return moved.gradient[spin].z;
        },
        "(grad rho)_z");

    // The τ derivative is there and is not zero: these functionals read τ.
    for (const std::vector<Real>& channel : evaluation.kinetic_energy_density_derivative) {
        Real largest = 0.0;
        for (const Real value : channel) {
            largest = std::max(largest, std::abs(value));
        }
        EXPECT_GT(largest, 0.0) << functional.name();
    }
}

std::string refusal_of(const std::string& name) {
    try {
        (void)XCFunctionalFactory::create(name);
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    return {};
}

/// The fields in the layout PointwiseMetaGGAExchangeCorrelation::compute() reads.
struct PointArrays {
    std::vector<Real> density;
    std::vector<Real> gradient_products;
    std::vector<Real> kinetic_energy_density;
};

/// The index pairs (a, b), a ≤ b, of the gradient products, in the pointwise layout's order.
std::vector<std::pair<std::size_t, std::size_t>> gradient_pairs(std::size_t channels) {
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    for (std::size_t first = 0; first < channels; ++first)
        for (std::size_t second = first; second < channels; ++second)
            pairs.emplace_back(first, second);
    return pairs;
}

PointArrays point_arrays_of(const MetaGGAFields& fields) {
    const std::size_t channels = fields.density.size();
    const std::size_t points = fields.density[0].size();
    const std::vector<std::pair<std::size_t, std::size_t>> pairs = gradient_pairs(channels);
    PointArrays arrays;
    arrays.density.resize(points * channels);
    arrays.kinetic_energy_density.resize(points * channels);
    arrays.gradient_products.resize(points * pairs.size());
    for (std::size_t point = 0; point < points; ++point) {
        for (std::size_t spin = 0; spin < channels; ++spin) {
            arrays.density[point * channels + spin] = fields.density[spin][point];
            arrays.kinetic_energy_density[point * channels + spin] =
                fields.kinetic_energy_density[spin][point];
        }
        for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
            const ExchangeCorrelationEvaluationVectorField& first =
                fields.gradient[pairs[pair].first];
            const ExchangeCorrelationEvaluationVectorField& second =
                fields.gradient[pairs[pair].second];
            arrays.gradient_products[point * pairs.size() + pair] =
                first.x[point] * second.x[point] + first.y[point] * second.y[point] +
                first.z[point] * second.z[point];
        }
    }
    return arrays;
}

/// What compute() writes.
struct PointResults {
    std::vector<Real> energy_density;
    std::vector<Real> density_derivative;
    std::vector<Real> gradient_product_derivative;
    std::vector<Real> kinetic_energy_density_derivative;
};

PointResults computed(const PointwiseMetaGGAExchangeCorrelation& functional,
                      const PointArrays& arrays) {
    PointResults results;
    functional.compute(arrays.density,
                       arrays.gradient_products,
                       arrays.kinetic_energy_density,
                       results.energy_density,
                       results.density_derivative,
                       results.gradient_product_derivative,
                       results.kinetic_energy_density_derivative);
    return results;
}

} // namespace

/**
 * compute() is evaluate() on points of a consumer's own: the same energy, and
 * the same derivatives, the gradient ones in the form each takes (∂e/∂σ_ab
 * against ∂e/∂∇ρ_σ = Σ_pairs ∂e/∂σ_ab (δ_aσ ∇ρ_b + δ_bσ ∇ρ_a)). The energy
 * and the derivatives are checked apart, so a scale error that both shared
 * would show, which a derivative against its own energy cannot.
 */
TEST(LibXCMetaGGAExchangeCorrelationFunctional, ComputeIsEvaluateOnPointsOfItsOwnInBothSpinModes) {
    struct LibXCPair {
        int exchange;
        int correlation;
        const char* name;
    };
    for (const LibXCPair& ids : {LibXCPair{XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN, "r2scan"},
                                 LibXCPair{XC_MGGA_X_TPSS, XC_MGGA_C_TPSS, "tpss"}}) {
        for (int spin_components : {1, 2}) {
            const LibXCMetaGGAExchangeCorrelationFunctional functional(
                ids.exchange, ids.correlation, spin_components, ids.name);
            const MetaGGAFields fields = sample_fields(spin_components);
            InMemoryMetaGGAEvaluation evaluation(fields);
            const Real energy = functional.evaluate(evaluation);
            const PointResults results = computed(functional, point_arrays_of(fields));

            const std::size_t channels = static_cast<std::size_t>(spin_components);
            const std::size_t points = fields.density[0].size();
            const std::vector<std::pair<std::size_t, std::size_t>> pairs = gradient_pairs(channels);
            ASSERT_EQ(results.energy_density.size(), points);
            ASSERT_EQ(results.gradient_product_derivative.size(), points * pairs.size());
            // One cubic bohr per point in the evaluation: its energy is the sum of e.
            Real summed = 0.0;
            for (Real value : results.energy_density)
                summed += value;
            EXPECT_NEAR(summed, energy, 1e-13 * std::abs(energy)) << ids.name;
            for (std::size_t point = 0; point < points; ++point) {
                for (std::size_t spin = 0; spin < channels; ++spin) {
                    EXPECT_DOUBLE_EQ(results.density_derivative[point * channels + spin],
                                     evaluation.density_derivative[spin][point])
                        << ids.name << ", point " << point << ", channel " << spin;
                    EXPECT_DOUBLE_EQ(
                        results.kinetic_energy_density_derivative[point * channels + spin],
                        evaluation.kinetic_energy_density_derivative[spin][point])
                        << ids.name << ", point " << point << ", channel " << spin;
                }
                std::vector<Vector3D> expected(channels, Vector3D(0.0, 0.0, 0.0));
                for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
                    const Real weight =
                        results.gradient_product_derivative[point * pairs.size() + pair];
                    const std::size_t first = pairs[pair].first;
                    const std::size_t second = pairs[pair].second;
                    expected[first] += Vector3D(fields.gradient[second].x[point],
                                                fields.gradient[second].y[point],
                                                fields.gradient[second].z[point]) *
                                       weight;
                    expected[second] += Vector3D(fields.gradient[first].x[point],
                                                 fields.gradient[first].y[point],
                                                 fields.gradient[first].z[point]) *
                                        weight;
                }
                for (std::size_t spin = 0; spin < channels; ++spin) {
                    const ExchangeCorrelationEvaluationVectorField& pushed =
                        evaluation.gradient_derivative[spin];
                    EXPECT_NEAR(pushed.x[point], expected[spin][0], 1e-14) << ids.name;
                    EXPECT_NEAR(pushed.y[point], expected[spin][1], 1e-14) << ids.name;
                    EXPECT_NEAR(pushed.z[point], expected[spin][2], 1e-14) << ids.name;
                }
            }
        }
    }
}

TEST(LibXCMetaGGAExchangeCorrelationFunctional, ComputeRefusesPointArraysThatDoNotAgree) {
    const LibXCMetaGGAExchangeCorrelationFunctional functional(
        XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN, 2, "r2scan");
    PointArrays arrays = point_arrays_of(sample_fields(2));
    arrays.gradient_products.pop_back();
    EXPECT_THROW((void)computed(functional, arrays), std::invalid_argument);
    arrays = point_arrays_of(sample_fields(2));
    arrays.kinetic_energy_density.pop_back();
    arrays.kinetic_energy_density.pop_back();
    EXPECT_THROW((void)computed(functional, arrays), std::invalid_argument);
}

TEST(LibXCMetaGGAExchangeCorrelationFunctional, ComputeTakesANegativeDensityAsZero) {
    // As on the plane-wave grid, where a density near zero can dip below it.
    const LibXCMetaGGAExchangeCorrelationFunctional functional(
        XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN, 1, "r2scan");
    PointArrays negative = point_arrays_of(sample_fields(1));
    PointArrays zero = negative;
    negative.density[2] = -0.05;
    zero.density[2] = 0.0;
    const PointResults from_negative = computed(functional, negative);
    const PointResults from_zero = computed(functional, zero);
    EXPECT_EQ(from_negative.energy_density, from_zero.energy_density);
    EXPECT_EQ(from_negative.density_derivative, from_zero.density_derivative);
    EXPECT_EQ(from_negative.gradient_product_derivative, from_zero.gradient_product_derivative);
    EXPECT_EQ(from_negative.kinetic_energy_density_derivative,
              from_zero.kinetic_energy_density_derivative);
    // Below the density threshold the point adds nothing at all.
    EXPECT_EQ(from_negative.energy_density[2], 0.0);
    EXPECT_EQ(from_negative.density_derivative[2], 0.0);
    EXPECT_EQ(from_negative.kinetic_energy_density_derivative[2], 0.0);
    EXPECT_NE(from_negative.energy_density[1], 0.0);
}

TEST(LibXCMetaGGAExchangeCorrelationFunctional, DerivativesMatchTheEnergyUnpolarized) {
    for (const std::string name : {"r2scan", "scan", "tpss"}) {
        const std::unique_ptr<XCFunctional> functional = XCFunctionalFactory::create(name, 1);
        expect_derivatives_match_differences(*functional, 1);
    }
}

TEST(LibXCMetaGGAExchangeCorrelationFunctional, DerivativesMatchTheEnergySpinPolarized) {
    for (const std::string name : {"r2scan", "scan", "tpss"}) {
        const std::unique_ptr<XCFunctional> functional = XCFunctionalFactory::create(name, 2);
        expect_derivatives_match_differences(*functional, 2);
    }
}

/**
 * An unpolarized density and the same density split into two equal channels are
 * one physical state: the energy and each channel's derivatives must agree.
 */
TEST(LibXCMetaGGAExchangeCorrelationFunctional, EqualChannelsReproduceTheUnpolarizedResult) {
    const MetaGGAFields unpolarized = sample_fields(1);
    MetaGGAFields polarized;
    for (int spin = 0; spin < 2; ++spin) {
        std::vector<Real> density = unpolarized.density[0];
        ExchangeCorrelationEvaluationVectorField gradient = unpolarized.gradient[0];
        std::vector<Real> kinetic_energy_density = unpolarized.kinetic_energy_density[0];
        for (std::size_t point = 0; point < density.size(); ++point) {
            density[point] *= 0.5;
            gradient.x[point] *= 0.5;
            gradient.y[point] *= 0.5;
            gradient.z[point] *= 0.5;
            kinetic_energy_density[point] *= 0.5;
        }
        polarized.density.push_back(density);
        polarized.gradient.push_back(gradient);
        polarized.kinetic_energy_density.push_back(kinetic_energy_density);
    }
    for (const std::string name : {"r2scan", "scan", "tpss"}) {
        const std::unique_ptr<XCFunctional> functional_unpolarized =
            XCFunctionalFactory::create(name, 1);
        const std::unique_ptr<XCFunctional> functional_polarized =
            XCFunctionalFactory::create(name, 2);
        InMemoryMetaGGAEvaluation evaluation_unpolarized(unpolarized);
        InMemoryMetaGGAEvaluation evaluation_polarized(polarized);
        const Real energy_unpolarized = functional_unpolarized->evaluate(evaluation_unpolarized);
        const Real energy_polarized = functional_polarized->evaluate(evaluation_polarized);
        EXPECT_NEAR(energy_unpolarized, energy_polarized, 1e-12 * std::abs(energy_unpolarized))
            << name;
        for (int spin = 0; spin < 2; ++spin) {
            for (std::size_t point = 0; point < unpolarized.density[0].size(); ++point) {
                EXPECT_NEAR(evaluation_polarized.density_derivative[spin][point],
                            evaluation_unpolarized.density_derivative[0][point],
                            1e-10)
                    << name;
                EXPECT_NEAR(evaluation_polarized.kinetic_energy_density_derivative[spin][point],
                            evaluation_unpolarized.kinetic_energy_density_derivative[0][point],
                            1e-10)
                    << name;
                EXPECT_NEAR(evaluation_polarized.gradient_derivative[spin].x[point],
                            evaluation_unpolarized.gradient_derivative[0].x[point],
                            1e-10)
                    << name;
            }
        }
    }
}

TEST(LibXCMetaGGAExchangeCorrelationFunctional, NamesAreMatchedCaseInsensitively) {
    const MetaGGAFields fields = sample_fields(1);
    const Real energy = energy_of(*XCFunctionalFactory::create("r2scan"), fields);
    EXPECT_EQ(energy_of(*XCFunctionalFactory::create("R2SCAN"), fields), energy);
    EXPECT_EQ(energy_of(*XCFunctionalFactory::create("r2SCAN"), fields), energy);
    EXPECT_NE(energy_of(*XCFunctionalFactory::create("SCAN"), fields), energy);
    EXPECT_NE(energy_of(*XCFunctionalFactory::create("TPSS"), fields), energy);
}

/// The generic form reaches the same class when both halves are meta-GGAs.
TEST(LibXCMetaGGAExchangeCorrelationFunctional, LibXCPairOfMetaGGAsIsTheNamedFunctional) {
    const MetaGGAFields fields = sample_fields(1);
    const std::unique_ptr<XCFunctional> named = XCFunctionalFactory::create("r2scan");
    const std::unique_ptr<XCFunctional> by_libxc_names =
        XCFunctionalFactory::create("libxc:mgga_x_r2scan:mgga_c_r2scan");
    const std::unique_ptr<XCFunctional> by_libxc_ids = XCFunctionalFactory::create(
        "libxc:" + std::to_string(XC_MGGA_X_R2SCAN) + ":" + std::to_string(XC_MGGA_C_R2SCAN));
    EXPECT_TRUE(by_libxc_names->reads_kinetic_energy_density());
    EXPECT_EQ(by_libxc_names->name(), named->name());
    EXPECT_EQ(energy_of(*by_libxc_names, fields), energy_of(*named, fields));
    EXPECT_EQ(energy_of(*by_libxc_ids, fields), energy_of(*named, fields));
}

TEST(LibXCMetaGGAExchangeCorrelationFunctional, DeclaresWhatItCannotDo) {
    const std::unique_ptr<XCFunctional> functional = XCFunctionalFactory::create("tpss");
    EXPECT_TRUE(functional->reads_kinetic_energy_density());
    EXPECT_FALSE(functional->missing_force_term().has_value());
    const std::optional<std::string> missing_stress = functional->missing_stress_term();
    ASSERT_TRUE(missing_stress.has_value());
    EXPECT_NE(missing_stress->find("kinetic-energy-density"), std::string::npos);
    try {
        (void)functional->pointwise();
        FAIL() << "A meta-GGA offered a point-by-point form";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("kinetic energy density"), std::string::npos);
    }
}

TEST(LibXCMetaGGAExchangeCorrelationFunctional, RefusesWhatItCannotEvaluate) {
    // A meta-GGA exchange paired with a GGA correlation.
    const std::string mixed = refusal_of("libxc:mgga_x_tpss:gga_c_pbe");
    EXPECT_NE(mixed.find("correlation component"), std::string::npos) << mixed;
    EXPECT_NE(mixed.find("is not a meta-GGA"), std::string::npos) << mixed;

    // A hybrid meta-GGA, which needs exact exchange.
    const std::string hybrid = refusal_of("libxc:" + std::to_string(XC_HYB_MGGA_XC_TPSSH) + ":" +
                                          std::to_string(XC_MGGA_C_TPSS));
    EXPECT_NE(hybrid.find("exchange component"), std::string::npos) << hybrid;
    EXPECT_NE(hybrid.find("exact-exchange"), std::string::npos) << hybrid;

    // A functional of the density Laplacian.
    const std::string laplacian = refusal_of("libxc:" + std::to_string(XC_MGGA_X_BR89) + ":" +
                                             std::to_string(XC_MGGA_C_TPSS));
    EXPECT_NE(laplacian.find("Laplacian"), std::string::npos) << laplacian;
}

TEST(LibXCMetaGGAExchangeCorrelationFunctional, RefusesADensityOfTheOtherSpinMode) {
    const std::unique_ptr<XCFunctional> unpolarized = XCFunctionalFactory::create("r2scan", 1);
    InMemoryMetaGGAEvaluation polarized(sample_fields(2));
    EXPECT_THROW((void)unpolarized->evaluate(polarized), std::logic_error);
}

/**
 * r2SCAN and TPSS to self-consistency, with τ from the orbitals and its
 * derivative in the Hamiltonian: on a 2×2×2 mesh, and at a single Γ point, where
 * a first step from the estimated τ can leave a degenerate level partly filled and
 * only the density symmetrization brings the run back.
 */
TEST(LibXCMetaGGAExchangeCorrelationFunctional, ConvergesOnAMeshAndAtGamma) {
    for (const std::string name : {"r2scan", "tpss"}) {
        const q3::test_support::ConvergedSilicon on_a_mesh(2, name, 1e-8);
        EXPECT_TRUE(on_a_mesh.scf_iterator->is_converged()) << name;
        EXPECT_LT(on_a_mesh.scf_iterator->scf_history().size(), 30u) << name;
        RecordProperty(name + "_total_energy_rydberg",
                       std::to_string(on_a_mesh.scf_iterator->total_energy()));

        const q3::test_support::ConvergedSilicon at_gamma(1, name, 1e-8);
        EXPECT_TRUE(at_gamma.scf_iterator->is_converged()) << name;
        EXPECT_LT(at_gamma.scf_iterator->scf_history().size(), 30u) << name;
        RecordProperty(name + "_at_gamma_total_energy_rydberg",
                       std::to_string(at_gamma.scf_iterator->total_energy()));
    }
}
