#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <memory>
#include <stdexcept>
#include <vector>

#include "layer_0_core/types/constants.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/factory.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/kinetic_energy_density/detached.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/feature_builder/uniform_grid.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/neighbour_coupling_energy_model.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/slater_exchange_energy_model.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/summed.hpp"
#include "layer_4_computation/effective_potential/planewave/init.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/factory.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/silicon_density_grid.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_evaluation.hpp"
#include "layer_4_computation/iterator/kohn_sham/planewave/execution/serial.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/null.hpp"

using namespace q3;

namespace {

execution::PlanewaveSerialExecutionPolicy serial_policy;

/**
 * A functional that does by hand what integrate_pointwise() does for a GGA:
 * pull ρ and ∇ρ, evaluate the kernel, push ∂e/∂ρ and ∂e/∂(∇ρ). If the pull/push
 * half of ExchangeCorrelationEvaluation is sufficient for a gradient-dependent
 * functional, this agrees with the kernel handed over directly.
 */
class PulledGradientCorrectedFunctional : public XCFunctional {
  public:
    explicit PulledGradientCorrectedFunctional(const PointwiseExchangeCorrelation& kernel)
        : kernel_(kernel) {}

    [[nodiscard]] Real evaluate(ExchangeCorrelationEvaluation& evaluation) const override {
        const Real point_volume = evaluation.whole_cell_grid().point_volume();
        const std::size_t points = evaluation.density(0).size();
        std::vector<Real> energy_density;
        Real energy = 0.0;

        if (evaluation.number_of_spin_components() == 1) {
            const std::vector<Real>& density = evaluation.density(0);
            const ExchangeCorrelationEvaluationVectorField& gradient =
                evaluation.density_gradient(0);
            std::vector<Real> sigma(points);
            for (std::size_t point = 0; point < points; ++point) {
                sigma[point] = gradient.x[point] * gradient.x[point] +
                               gradient.y[point] * gradient.y[point] +
                               gradient.z[point] * gradient.z[point];
            }
            std::vector<Real> density_derivative;
            std::vector<Real> sigma_derivative;
            kernel_.compute_gradient_corrected(
                density, sigma, density_derivative, sigma_derivative, energy_density);
            ExchangeCorrelationEvaluationVectorField field{
                std::vector<Real>(points), std::vector<Real>(points), std::vector<Real>(points)};
            for (std::size_t point = 0; point < points; ++point) {
                energy += energy_density[point] * density[point];
                field.x[point] = 2.0 * sigma_derivative[point] * gradient.x[point];
                field.y[point] = 2.0 * sigma_derivative[point] * gradient.y[point];
                field.z[point] = 2.0 * sigma_derivative[point] * gradient.z[point];
            }
            evaluation.add_density_derivative(0, density_derivative);
            evaluation.add_density_gradient_derivative(0, field);
            return energy * point_volume;
        }

        const std::vector<Real>& up = evaluation.density(0);
        const std::vector<Real>& down = evaluation.density(1);
        const ExchangeCorrelationEvaluationVectorField* gradient[2] = {
            &evaluation.density_gradient(0), &evaluation.density_gradient(1)};
        std::vector<Real> sigma_up_up(points);
        std::vector<Real> sigma_up_down(points);
        std::vector<Real> sigma_down_down(points);
        for (std::size_t point = 0; point < points; ++point) {
            sigma_up_up[point] = dot(*gradient[0], *gradient[0], point);
            sigma_up_down[point] = dot(*gradient[0], *gradient[1], point);
            sigma_down_down[point] = dot(*gradient[1], *gradient[1], point);
        }
        std::vector<Real> derivative[2];
        std::vector<Real> same_spin_derivative[2];
        std::vector<Real> cross_derivative;
        kernel_.compute_gradient_corrected_spin(up,
                                                down,
                                                sigma_up_up,
                                                sigma_up_down,
                                                sigma_down_down,
                                                derivative[0],
                                                derivative[1],
                                                same_spin_derivative[0],
                                                cross_derivative,
                                                same_spin_derivative[1],
                                                energy_density);
        for (std::size_t point = 0; point < points; ++point) {
            energy += energy_density[point] * (up[point] + down[point]);
        }
        for (int spin = 0; spin < 2; ++spin) {
            const ExchangeCorrelationEvaluationVectorField& same = *gradient[spin];
            const ExchangeCorrelationEvaluationVectorField& other = *gradient[1 - spin];
            ExchangeCorrelationEvaluationVectorField field{
                std::vector<Real>(points), std::vector<Real>(points), std::vector<Real>(points)};
            for (std::size_t point = 0; point < points; ++point) {
                const Real twice_same = 2.0 * same_spin_derivative[spin][point];
                const Real cross = cross_derivative[point];
                field.x[point] = twice_same * same.x[point] + cross * other.x[point];
                field.y[point] = twice_same * same.y[point] + cross * other.y[point];
                field.z[point] = twice_same * same.z[point] + cross * other.z[point];
            }
            evaluation.add_density_derivative(spin, derivative[spin]);
            evaluation.add_density_gradient_derivative(spin, field);
        }
        return energy * point_volume;
    }

    [[nodiscard]] std::string name() const override {
        return "pulled-gradient-corrected";
    }

  private:
    static Real dot(const ExchangeCorrelationEvaluationVectorField& first,
                    const ExchangeCorrelationEvaluationVectorField& second,
                    std::size_t point) {
        return first.x[point] * second.x[point] + first.y[point] * second.y[point] +
               first.z[point] * second.z[point];
    }

    const PointwiseExchangeCorrelation& kernel_;
};

/**
 * A plane-wave basis for FCC silicon and smooth synthetic densities on its grid.
 * E = ∫ τ² d³r in Hartree: a functional of the kinetic energy density alone.
 */
class SquaredKineticEnergyDensityFunctional : public XCFunctional {
  public:
    [[nodiscard]] Real evaluate(ExchangeCorrelationEvaluation& evaluation) const override {
        const std::vector<Real>& kinetic_energy_density = evaluation.kinetic_energy_density(0);
        const Real point_volume = evaluation.whole_cell_grid().point_volume();
        Real energy = 0.0;
        std::vector<Real> derivative(kinetic_energy_density.size());
        for (std::size_t point = 0; point < derivative.size(); ++point) {
            energy += kinetic_energy_density[point] * kinetic_energy_density[point];
            // Rydberg per unit of τ: twice the Hartree derivative 2τ.
            derivative[point] = 4.0 * kinetic_energy_density[point];
        }
        evaluation.add_kinetic_energy_density_derivative(0, derivative);
        return 2.0 * energy * point_volume;
    }

    [[nodiscard]] std::string name() const override {
        return "squared-kinetic-energy-density";
    }
};

/**
 * The shared silicon cell on an 8/32 Ry basis, finer than the shared fixture's
 * default: the finite-difference checks below compare against derivatives taken
 * on this grid, with the densities built here.
 */
class PlanewaveExchangeCorrelationEvaluationTest : public ::testing::Test {
  protected:
    /**
     * Fill `number_of_spin_components` channels of a positive, low-frequency
     * density, distinct per channel, with a uniform core charge of
     * `core_per_channel` per channel added to the density exchange-correlation
     * sees but not to the valence one.
     */
    void build_density(int number_of_spin_components, Real core_per_channel = 0.0) {
        const FFTGrid& grid = basis_.fft_rho();
        const int dimension_1 = grid.grid_dimension_1();
        const int dimension_2 = grid.grid_dimension_2();
        const int dimension_3 = grid.grid_dimension_3();
        valence_density_.assign(number_of_spin_components, {});
        for (int spin = 0; spin < number_of_spin_components; ++spin) {
            std::vector<Real>& valence = valence_density_[spin];
            valence.resize(grid.total_grid_points());
            for (int index_1 = 0; index_1 < dimension_1; ++index_1) {
                for (int index_2 = 0; index_2 < dimension_2; ++index_2) {
                    for (int index_3 = 0; index_3 < dimension_3; ++index_3) {
                        const Real phase_1 = constants::two_pi * index_1 / dimension_1;
                        const Real phase_2 = constants::two_pi * index_2 / dimension_2;
                        const Real phase_3 = constants::two_pi * index_3 / dimension_3;
                        valence[(index_1 * dimension_2 + index_2) * dimension_3 + index_3] =
                            0.03 + 0.004 * spin + 0.010 * std::cos(phase_1) +
                            0.006 * std::sin(phase_2 + 0.3 * spin) +
                            0.004 * std::cos(phase_1 - phase_3);
                    }
                }
            }
        }
        core_charge_density_real_.clear();
        core_charge_density_g_.clear();
        if (core_per_channel > 0.0) {
            core_charge_density_real_.assign(static_cast<std::size_t>(grid.total_grid_points()),
                                             core_per_channel * number_of_spin_components);
            basis_.rho_r_to_g(core_charge_density_real_, core_charge_density_g_);
        }
    }

    /// The density exchange-correlation sees: the valence density plus the core charge, if any.
    std::unique_ptr<PlanewaveExchangeCorrelationDensity> exchange_correlation_density() const {
        return create_planewave_exchange_correlation_density(
            basis_,
            crystal_,
            valence_density_,
            static_cast<int>(valence_density_.size()),
            core_charge_density_g_,
            core_charge_density_real_);
    }

    /// Evaluate `functional` on the current density; returns {energy, potential energy}.
    std::pair<Real, Real> evaluate(const XCFunctional& functional,
                                   std::vector<std::vector<Real>>& potential_by_spin) {
        potential_by_spin.assign(
            valence_density_.size(),
            std::vector<Real>(static_cast<std::size_t>(basis_.fft_rho().local_grid_points()), 0.0));
        const std::unique_ptr<PlanewaveExchangeCorrelationDensity> density =
            exchange_correlation_density();
        PlanewaveExchangeCorrelationEvaluation evaluation(
            basis_, crystal_, *density, potential_by_spin, no_kinetic_energy_density_);
        const Real energy = functional.evaluate(evaluation);
        return {energy, evaluation.exchange_correlation_potential_energy()};
    }

    Real point_volume() const {
        return crystal_.cell_volume() / basis_.fft_rho().total_grid_points();
    }

    test_support::SiliconDensityGrid silicon_{1, 8.0, 32.0};
    Crystal& crystal_ = silicon_.crystal;
    PlanewaveBasis& basis_ = silicon_.basis;
    std::vector<std::vector<Real>> valence_density_;
    std::vector<Real> core_charge_density_real_;
    std::vector<Complex> core_charge_density_g_;
    NullPlanewaveKineticEnergyDensitySource no_kinetic_energy_density_;
};

} // namespace

/**
 * PBE handed over as a kernel, and PBE evaluated through pulled gradients and
 * pushed derivatives, are the same functional on the same grid: energy,
 * potential and ∫ V ρ agree to rounding, for both spin modes.
 */
TEST_F(PlanewaveExchangeCorrelationEvaluationTest, PullAndPushReproduceAGradientCorrection) {
    for (int number_of_spin_components : {1, 2}) {
        build_density(number_of_spin_components, 0.002);
        auto pbe = XCFunctionalFactory::create("PBE", number_of_spin_components);
        const PulledGradientCorrectedFunctional pulled(pbe->pointwise());

        std::vector<std::vector<Real>> direct_potential;
        std::vector<std::vector<Real>> pulled_potential;
        const auto direct = evaluate(*pbe, direct_potential);
        const auto by_hand = evaluate(pulled, pulled_potential);

        EXPECT_NEAR(by_hand.first, direct.first, 1e-12 * std::abs(direct.first));
        EXPECT_NEAR(by_hand.second, direct.second, 1e-12 * std::abs(direct.second));
        for (int spin = 0; spin < number_of_spin_components; ++spin) {
            for (std::size_t point = 0; point < direct_potential[spin].size(); ++point) {
                ASSERT_NEAR(pulled_potential[spin][point], direct_potential[spin][point], 1e-12)
                    << "spin " << spin << ", point " << point;
            }
        }
    }
}

/**
 * A whole-cell model added to a point-by-point functional: the potential is
 * the sum of the two, the model's part is exactly Slater exchange, and ∫ V ρ is
 * taken with the valence density although the model saw the core charge too.
 */
TEST_F(PlanewaveExchangeCorrelationEvaluationTest, SumsAWholeCellModelWithAPointwiseFunctional) {
    build_density(1, 0.002);
    auto perdew_zunger = XCFunctionalFactory::create("PZ", 1);
    std::vector<std::vector<Real>> base_potential;
    const auto base = evaluate(*perdew_zunger, base_potential);

    std::vector<std::unique_ptr<XCFunctional>> terms;
    terms.push_back(XCFunctionalFactory::create("PZ", 1));
    terms.push_back(std::make_unique<MachineLearnedExchangeCorrelationFunctional>(
        "slater",
        std::make_unique<UniformGridExchangeCorrelationFeatureBuilder>(),
        std::make_unique<SlaterExchangeEnergyModel>()));
    const SummedExchangeCorrelationFunctional summed(std::move(terms));
    std::vector<std::vector<Real>> summed_potential;
    const auto total = evaluate(summed, summed_potential);

    const Real prefactor = 2.0 * std::cbrt(3.0 / constants::pi);
    const std::unique_ptr<PlanewaveExchangeCorrelationDensity> seen =
        exchange_correlation_density();
    Real slater_energy = 0.0;
    Real slater_potential_energy = 0.0;
    for (std::size_t point = 0; point < summed_potential[0].size(); ++point) {
        const Real density = seen->density(0)[point];
        const Real slater_potential = -prefactor * std::cbrt(density);
        ASSERT_NEAR(summed_potential[0][point] - base_potential[0][point], slater_potential, 1e-13);
        slater_energy += 0.75 * slater_potential * density * point_volume();
        slater_potential_energy += slater_potential * valence_density_[0][point] * point_volume();
    }
    EXPECT_NEAR(total.first - base.first, slater_energy, 1e-11);
    EXPECT_NEAR(total.second - base.second, slater_potential_energy, 1e-11);
}

/**
 * Through the calculator the SCF uses: a functional coupling different grid
 * points yields an energy and a potential that are consistent, checked as the
 * change of E_xc under a small change of the density at single points.
 */
TEST_F(PlanewaveExchangeCorrelationEvaluationTest, CalculatorPotentialIsTheDerivativeOfItsEnergy) {
    build_density(1);
    const MachineLearnedExchangeCorrelationFunctional functional(
        "neighbour-coupling",
        std::make_unique<UniformGridExchangeCorrelationFeatureBuilder>(),
        std::make_unique<NeighbourCouplingEnergyModel>(0.4));
    const PlanewaveEffectivePotentialCalculator calculator(
        basis_, crystal_, functional, serial_policy);
    const std::vector<Complex> local_ionic_potential_g(
        static_cast<std::size_t>(basis_.number_of_g_vectors()), Complex(0.0, 0.0));

    std::vector<std::vector<Real>> potential;
    const auto reference = evaluate(functional, potential);
    const EffectivePotentialResult result = calculator.compute(
        valence_density_, 1, local_ionic_potential_g, no_kinetic_energy_density_);
    EXPECT_DOUBLE_EQ(result.exchange_correlation_energy, reference.first);
    EXPECT_DOUBLE_EQ(result.exchange_correlation_potential_energy, reference.second);

    const Real step = 1e-4;
    for (std::size_t point : {std::size_t{0}, std::size_t{7}, potential[0].size() / 2}) {
        auto raised = valence_density_;
        auto lowered = valence_density_;
        raised[0][point] += step;
        lowered[0][point] -= step;
        const Real difference =
            calculator.compute(raised, 1, local_ionic_potential_g, no_kinetic_energy_density_)
                .exchange_correlation_energy -
            calculator.compute(lowered, 1, local_ionic_potential_g, no_kinetic_energy_density_)
                .exchange_correlation_energy;
        EXPECT_NEAR(difference / (2.0 * step * point_volume()), potential[0][point], 1e-9)
            << "point " << point;
    }
}

/**
 * The grid a whole-cell functional is told about is the density FFT grid and
 * the cell in bohr, and the atoms are the crystal's, Cartesian, in bohr.
 */
TEST_F(PlanewaveExchangeCorrelationEvaluationTest, DescribesTheWholeCellGrid) {
    build_density(1);
    std::vector<std::vector<Real>> potential(
        1, std::vector<Real>(static_cast<std::size_t>(basis_.fft_rho().local_grid_points()), 0.0));
    const std::unique_ptr<PlanewaveExchangeCorrelationDensity> density =
        exchange_correlation_density();
    PlanewaveExchangeCorrelationEvaluation evaluation(
        basis_, crystal_, *density, potential, no_kinetic_energy_density_);
    const ExchangeCorrelationEvaluationGrid& grid = evaluation.whole_cell_grid();
    EXPECT_EQ(grid.dimensions()[0], basis_.fft_rho().grid_dimension_1());
    EXPECT_EQ(grid.dimensions()[1], basis_.fft_rho().grid_dimension_2());
    EXPECT_EQ(grid.dimensions()[2], basis_.fft_rho().grid_dimension_3());
    EXPECT_EQ(static_cast<int>(grid.number_of_points()), basis_.fft_rho().total_grid_points());
    EXPECT_DOUBLE_EQ(grid.cell_volume(), crystal_.cell_volume());
    // FCC with a lattice parameter of 10 bohr: a1 = (−5, 0, 5).
    EXPECT_NEAR(std::abs(grid.lattice_vectors().determinant()), crystal_.cell_volume(), 1e-9);
    EXPECT_NEAR(grid.lattice_vectors()[0].norm(), 10.0 / std::sqrt(2.0), 1e-12);

    // The second atom at (1/8, 1/8, 1/8) is (−5, 5, 5)/4 bohr away from the origin.
    const std::vector<Vector3D>& atoms = evaluation.atomic_positions();
    ASSERT_EQ(atoms.size(), 2u);
    EXPECT_NEAR(atoms[1].x, -1.25, 1e-12);
    EXPECT_NEAR(atoms[1].y, 1.25, 1e-12);
    EXPECT_NEAR(atoms[1].z, 1.25, 1e-12);
}

/// What the engine cannot supply, and what does not fit the grid, is refused with a reason.
TEST_F(PlanewaveExchangeCorrelationEvaluationTest, RefusesWhatItCannotSupply) {
    build_density(1);
    std::vector<std::vector<Real>> potential(
        1, std::vector<Real>(static_cast<std::size_t>(basis_.fft_rho().local_grid_points()), 0.0));
    const std::unique_ptr<PlanewaveExchangeCorrelationDensity> density =
        exchange_correlation_density();
    PlanewaveExchangeCorrelationEvaluation evaluation(
        basis_, crystal_, *density, potential, no_kinetic_energy_density_);
    EXPECT_THROW((void)evaluation.kinetic_energy_density(0), std::logic_error);
    EXPECT_THROW(evaluation.add_density_derivative(0, std::vector<Real>(3, 0.0)),
                 std::invalid_argument);
    EXPECT_THROW(evaluation.add_position_derivative(std::vector<Vector3D>(3)),
                 std::invalid_argument);
}

/**
 * ∂E/∂R pushed by a functional organised around atoms is summed over the
 * pushes, one entry per atom; a functional that pushes none leaves it absent.
 */
TEST_F(PlanewaveExchangeCorrelationEvaluationTest, AccumulatesThePositionDerivative) {
    build_density(1);
    std::vector<std::vector<Real>> potential(
        1, std::vector<Real>(static_cast<std::size_t>(basis_.fft_rho().local_grid_points()), 0.0));
    const std::unique_ptr<PlanewaveExchangeCorrelationDensity> density =
        exchange_correlation_density();
    PlanewaveExchangeCorrelationEvaluation evaluation(
        basis_, crystal_, *density, potential, no_kinetic_energy_density_);
    EXPECT_FALSE(evaluation.position_derivative().has_value());

    evaluation.add_position_derivative({Vector3D(0.1, 0.0, 0.0), Vector3D(0.0, -0.2, 0.0)});
    evaluation.add_position_derivative({Vector3D(0.3, 0.0, 0.0), Vector3D(0.0, 0.0, 0.5)});
    ASSERT_TRUE(evaluation.position_derivative().has_value());
    const std::vector<Vector3D>& derivative = *evaluation.position_derivative();
    EXPECT_DOUBLE_EQ(derivative[0].x, 0.4);
    EXPECT_DOUBLE_EQ(derivative[1].y, -0.2);
    EXPECT_DOUBLE_EQ(derivative[1].z, 0.5);
}

/**
 * With a core charge, τ as the functional reads it is the stored valence τ plus
 * the core's von Weizsäcker share, which depends on the valence density. The
 * potential has to carry that dependence: here it is the whole potential, since
 * the functional reads τ only and the stored τ does not move with the density.
 * Checked as the change of the energy under a small change of the valence
 * density at single points; without a core charge both are exactly zero.
 */
TEST_F(PlanewaveExchangeCorrelationEvaluationTest, CoreShareOfTauIsDifferentiatedIntoThePotential) {
    const SquaredKineticEnergyDensityFunctional functional;
    for (const Real core : {0.02, 0.0}) {
        build_density(1, core);
        const std::vector<Real> base_valence = valence_density_[0];
        std::vector<Real> stored(base_valence.size());
        for (std::size_t point = 0; point < stored.size(); ++point) {
            stored[point] = 0.05 + 0.5 * base_valence[point];
        }

        auto energy_and_potential = [&](const std::vector<Real>& valence,
                                        std::vector<std::vector<Real>>& potential) {
            valence_density_[0] = valence;
            potential.assign(1, std::vector<Real>(valence.size(), 0.0));
            DetachedExchangeCorrelationEvaluationKineticEnergyDensity kinetic({stored});
            const std::unique_ptr<PlanewaveExchangeCorrelationDensity> density =
                exchange_correlation_density();
            PlanewaveExchangeCorrelationEvaluation evaluation(
                basis_, crystal_, *density, potential, kinetic);
            return functional.evaluate(evaluation);
        };

        std::vector<std::vector<Real>> potential;
        std::vector<std::vector<Real>> scratch;
        (void)energy_and_potential(base_valence, potential);

        Real largest = 0.0;
        const Real step = 1e-5;
        for (std::size_t point : {std::size_t{0}, std::size_t{7}, base_valence.size() / 2}) {
            std::vector<Real> raised = base_valence;
            std::vector<Real> lowered = base_valence;
            raised[point] += step;
            lowered[point] -= step;
            const Real difference =
                energy_and_potential(raised, scratch) - energy_and_potential(lowered, scratch);
            EXPECT_NEAR(difference / (2.0 * step * point_volume()), potential[0][point], 1e-7)
                << "core " << core << ", point " << point;
            largest = std::max(largest, std::abs(potential[0][point]));
        }
        if (core > 0.0) {
            EXPECT_GT(largest, 1e-4);
        } else {
            EXPECT_LT(largest, 1e-12);
        }
    }
}
