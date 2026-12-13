/**
 * The pseudized core τ of the PAW atoms on the plane-wave density grid.
 *
 * The field is checked by what it must integrate to, its derivative with
 * respect to an atom's position by a finite difference of the integral it is
 * the derivative of, and its refusals by the datasets that trigger them. No
 * density, no functional and no SCF are involved there.
 *
 * What each kind of dataset answers when asked for its core's τ is checked
 * with the datasets, in the test_init.cpp beside each dataset class under
 * layer_3_representation/pseudopotential/; here, that the field is made of
 * those answers, and that it refuses a dataset that cannot give one.
 *
 * As the core τ of a core-corrected density, it gives each spin channel its
 * share of the field, pushes nothing into the potential through it (it does not
 * depend on the density) and pushes the force it implies as a position
 * derivative (it moves with the atoms).
 */

#include "layer_0_core/math/integration/simpson.hpp"
#include "layer_0_core/math/interpolation/uniform_q_grid.hpp"
#include "layer_0_core/types/constants.hpp"
#include "layer_0_core/types/init.hpp"
#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_3_representation/pseudopotential/paw/init.hpp"
#include "layer_3_representation/pseudopotential/set.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/internal/grid.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/recording_exchange_correlation_evaluation.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/core_corrected.hpp"
#include "layer_4_computation/effective_potential/planewave/internal/exchange_correlation_density/silicon_density_grid.hpp"
#include "layer_4_computation/iterator/kohn_sham/planewave/execution/serial.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/core/pseudized.hpp"
#include "utils/example_dataset.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace q3;

namespace {

/// Two-atom silicon with one dataset for both atoms, its density grid and the run's q grid.
struct SiliconCell {
    execution::PlanewaveSerialExecutionPolicy execution_policy;
    Crystal crystal;
    PlanewaveBasis basis;
    PseudopotentialSet set;
    UniformQGrid reciprocal_grid;

    explicit SiliconCell(std::unique_ptr<Pseudopotential> dataset,
                         std::array<Real, 3> second_atom = {0.125, 0.125, 0.125},
                         bool is_gamma_only = false) {
        std::vector<AtomSpecies> species = {AtomSpecies{"Si", 28.0855, 4.0, "Si.upf"}};
        std::vector<Atom> atoms = {Atom{0, {0.875, 0.875, 0.875}},
                                   Atom{0, {second_atom[0], second_atom[1], second_atom[2]}}};
        crystal = Crystal::from_input_data(2, 10.0, species, atoms);
        basis.generate(execution_policy, crystal, 10.0, 80.0, is_gamma_only);
        set.push_back(std::move(dataset));
        const std::vector<Real>& magnitudes = basis.g_vector_magnitudes();
        reciprocal_grid = UniformQGrid::from_maximum_q(
            *std::max_element(magnitudes.begin(), magnitudes.end()), 0.01);
    }

    [[nodiscard]] Real point_volume() const {
        return crystal.cell_volume() / static_cast<Real>(basis.fft_rho().total_grid_points());
    }
};

/// A smooth weight on the density grid that no symmetry of the cell leaves unchanged.
std::vector<Real> smooth_weight(const PlanewaveBasis& basis) {
    const FFTGrid& grid = basis.fft_rho();
    const int dimension_1 = grid.grid_dimension_1();
    const int dimension_2 = grid.grid_dimension_2();
    const int dimension_3 = grid.grid_dimension_3();
    std::vector<Real> weight(static_cast<std::size_t>(grid.total_grid_points()));
    for (int index_1 = 0; index_1 < dimension_1; ++index_1) {
        for (int index_2 = 0; index_2 < dimension_2; ++index_2) {
            for (int index_3 = 0; index_3 < dimension_3; ++index_3) {
                const Real phase_1 = constants::two_pi * index_1 / dimension_1;
                const Real phase_2 = constants::two_pi * index_2 / dimension_2;
                const Real phase_3 = constants::two_pi * index_3 / dimension_3;
                weight[(static_cast<std::size_t>(index_1) * dimension_2 + index_2) * dimension_3 +
                       index_3] = 0.3 + 0.1 * std::cos(phase_1 + 0.3) +
                                  0.05 * std::sin(phase_2 + 2.0 * phase_3) +
                                  0.02 * std::cos(2.0 * phase_1 - phase_3 + 1.1);
            }
        }
    }
    return weight;
}

/// ∫ w τ̃_c d³r for the cell's field.
Real weighted_integral(const SiliconCell& cell, const std::vector<Real>& weight) {
    const PseudizedPlanewaveCoreKineticEnergyDensity core(
        cell.basis, cell.crystal, cell.set, cell.reciprocal_grid);
    const std::vector<Real>& values = core.values();
    Real total = 0.0;
    for (std::size_t point = 0; point < values.size(); ++point)
        total += weight[point] * values[point];
    return total * cell.point_volume();
}

/// Records the position derivatives a density pushes, beside what the base records.
class PositionRecordingEvaluation : public RecordingExchangeCorrelationEvaluation {
  public:
    using RecordingExchangeCorrelationEvaluation::RecordingExchangeCorrelationEvaluation;

    /// Keep what was pushed, for the test to read.
    void add_position_derivative(const std::vector<Vector3D>& derivative) override {
        position_derivatives.push_back(derivative);
    }

    std::vector<std::vector<Vector3D>> position_derivatives;
};

/// Silicon's density grid with a core charge, its PAW dataset, and its atoms' pseudized core τ.
struct PawSilicon {
    test_support::SiliconDensityGrid silicon;
    PseudopotentialSet set;
    std::unique_ptr<PseudizedPlanewaveCoreKineticEnergyDensity> core;

    explicit PawSilicon(int number_of_spin_components) : silicon(number_of_spin_components) {
        set.push_back(test_support::load_example_dataset("paw/Si.upf"));
        const std::vector<Real>& magnitudes = silicon.basis.g_vector_magnitudes();
        core = std::make_unique<PseudizedPlanewaveCoreKineticEnergyDensity>(
            silicon.basis,
            silicon.crystal,
            set,
            UniformQGrid::from_maximum_q(*std::max_element(magnitudes.begin(), magnitudes.end()),
                                         0.01));
        silicon.add_uniform_core_charge(0.002);
    }

    /// The core-corrected density of `number_of_spin_components` channels, carrying this τ.
    [[nodiscard]] CoreCorrectedPlanewaveExchangeCorrelationDensity
    density(int number_of_spin_components) const {
        return {silicon.basis,
                silicon.crystal,
                silicon.valence_density,
                number_of_spin_components,
                silicon.core_charge_density_g,
                silicon.core_charge_density_real,
                *core};
    }

    [[nodiscard]] ExchangeCorrelationEvaluationGrid grid() const {
        const FFTGrid& fft = silicon.basis.fft_rho();
        return ExchangeCorrelationEvaluationGrid(
            {fft.grid_dimension_1(), fft.grid_dimension_2(), fft.grid_dimension_3()},
            silicon.crystal);
    }
};

} // namespace

TEST(PseudizedPlanewaveCoreKineticEnergyDensity, AddsEachChannelsShareOfTheField) {
    for (int number_of_spin_components : {1, 2}) {
        const PawSilicon paw(number_of_spin_components);
        CoreCorrectedPlanewaveExchangeCorrelationDensity density =
            paw.density(number_of_spin_components);
        const std::vector<Real>& core = paw.core->values();
        for (int spin = 0; spin < number_of_spin_components; ++spin) {
            std::vector<Real> kinetic_energy_density(core.size(), 0.25);
            density.add_kinetic_energy_density_share(spin, kinetic_energy_density);
            for (std::size_t point = 0; point < core.size(); ++point) {
                ASSERT_DOUBLE_EQ(kinetic_energy_density[point],
                                 0.25 + core[point] / number_of_spin_components)
                    << number_of_spin_components << " channel(s), point " << point;
            }
        }
    }
}

TEST(PseudizedPlanewaveCoreKineticEnergyDensity, DerivativeReachesTheForcesAndNotThePotential) {
    const PawSilicon paw(2);
    CoreCorrectedPlanewaveExchangeCorrelationDensity density = paw.density(2);

    // A weight that is not uniform, so that the position derivative is not zero.
    const std::vector<std::vector<Real>>& valence_density = paw.silicon.valence_density;
    std::vector<Real> derivative(valence_density[0].size());
    for (std::size_t point = 0; point < derivative.size(); ++point)
        derivative[point] = 0.1 + valence_density[0][point];

    PositionRecordingEvaluation evaluation(paw.grid(), valence_density);
    density.push_kinetic_energy_density_share_derivative(0, derivative, evaluation);

    EXPECT_EQ(evaluation.number_of_gradient_derivatives, 0);
    for (const std::vector<Real>& channel : evaluation.density_derivative_by_spin)
        for (Real value : channel)
            ASSERT_EQ(value, 0.0);

    // One channel's share of ∂/∂R ∫ (∂e/∂τ) τ̃_c: half of the field's own derivative.
    ASSERT_EQ(evaluation.position_derivatives.size(), 1U);
    const std::vector<Vector3D> whole = paw.core->position_derivative(derivative);
    ASSERT_EQ(evaluation.position_derivatives[0].size(), whole.size());
    Real largest = 0.0;
    for (std::size_t atom = 0; atom < whole.size(); ++atom) {
        for (int direction = 0; direction < 3; direction++) {
            EXPECT_DOUBLE_EQ(evaluation.position_derivatives[0][atom][direction],
                             0.5 * whole[atom][direction]);
            largest = std::max(largest, std::abs(whole[atom][direction]));
        }
    }
    EXPECT_GT(largest, 1e-6);
}

TEST(PseudizedPlanewaveCoreKineticEnergyDensity, IntegratesToTheAtomsPseudizedCoreKineticEnergy) {
    SiliconCell cell(test_support::load_example_dataset("paw/Si.upf"));
    const PseudizedPlanewaveCoreKineticEnergyDensity core(
        cell.basis, cell.crystal, cell.set, cell.reciprocal_grid);
    const std::vector<Real>& values = core.values();
    ASSERT_EQ(static_cast<int>(values.size()), cell.basis.fft_rho().total_grid_points());
    Real on_the_grid = 0.0;
    for (Real value : values)
        on_the_grid += value;
    on_the_grid *= cell.point_volume();

    // The radial integral 4π ∫ τ̃_c r² dr of one atom, from what the dataset brings.
    const Pseudopotential& dataset = cell.set[0];
    const std::vector<Real> radial = dataset.core_kinetic_energy_density_pseudized();
    ASSERT_EQ(static_cast<int>(radial.size()), dataset.mesh_size);
    std::vector<Real> integrand(static_cast<std::size_t>(dataset.mesh_size));
    for (int point = 0; point < dataset.mesh_size; point++)
        integrand[point] = constants::four_pi * dataset.radial_grid[point] *
                           dataset.radial_grid[point] * radial[point];
    const Real per_atom =
        simpson_rule(integrand, dataset.radial_grid_derivative, dataset.mesh_size);

    // The G = 0 coefficient is the radial integral itself, so the two agree to rounding.
    EXPECT_NEAR(on_the_grid, 2.0 * per_atom, 1e-10 * per_atom);
    EXPECT_GT(per_atom, 1.0);
}

TEST(PseudizedPlanewaveCoreKineticEnergyDensity, PositionDerivativeIsTheDerivativeOfTheIntegral) {
    const Real step = 1e-3; // of the second atom's first crystal coordinate
    SiliconCell cell(test_support::load_example_dataset("paw/Si.upf"), {0.14, 0.125, 0.125});
    SiliconCell forward(test_support::load_example_dataset("paw/Si.upf"),
                        {0.14 + step, 0.125, 0.125});
    SiliconCell backward(test_support::load_example_dataset("paw/Si.upf"),
                         {0.14 - step, 0.125, 0.125});
    const std::vector<Real> weight = smooth_weight(cell.basis);

    const Matrix3x3 lattice = cell.crystal.lattice_vectors_bohr();
    const Vector3D first_vector = lattice[0];
    const Real length = first_vector.norm();
    const Real finite_difference =
        (weighted_integral(forward, weight) - weighted_integral(backward, weight)) /
        (2.0 * step * length);

    const PseudizedPlanewaveCoreKineticEnergyDensity core(
        cell.basis, cell.crystal, cell.set, cell.reciprocal_grid);
    const std::vector<Vector3D> derivative = core.position_derivative(weight);
    ASSERT_EQ(derivative.size(), 2u);
    const Real along_the_step = derivative[1].dot(first_vector) / length;

    /**
     * The field is a finite Fourier sum, so the integral is smooth in the
     * position and the central difference is off by its own second-order
     * term only; the departure is recorded with the test's result.
     */
    std::ostringstream departure;
    departure << std::scientific
              << std::abs(along_the_step - finite_difference) / std::abs(finite_difference);
    RecordProperty("relative_departure_from_finite_difference", departure.str());
    EXPECT_GT(std::abs(along_the_step), 1e-4);
    EXPECT_NEAR(along_the_step, finite_difference, 1e-5 * std::abs(finite_difference));

    // The atom that did not move feels the weight too, and differently.
    EXPECT_GT(std::abs(derivative[0].dot(first_vector) / length - along_the_step), 1e-6);
}

TEST(PseudizedPlanewaveCoreKineticEnergyDensity, UniformWeightGivesNoDerivative) {
    // ∫ τ̃_c does not depend on where the atoms are.
    SiliconCell cell(test_support::load_example_dataset("paw/Si.upf"), {0.14, 0.125, 0.125});
    const PseudizedPlanewaveCoreKineticEnergyDensity core(
        cell.basis, cell.crystal, cell.set, cell.reciprocal_grid);
    const std::vector<Real> uniform(
        static_cast<std::size_t>(cell.basis.fft_rho().total_grid_points()), 0.7);
    for (const Vector3D& atom : core.position_derivative(uniform)) {
        for (int direction = 0; direction < 3; direction++)
            EXPECT_NEAR(atom[direction], 0.0, 1e-10);
    }
}

TEST(PseudizedPlanewaveCoreKineticEnergyDensity,
     DatasetThatCannotGiveItsCoreTauIsRefusedWhenBuilt) {
    // The run refuses such a dataset before it builds this; the field refuses it as well.
    auto dataset = test_support::load_example_dataset("paw/Si.upf");
    dynamic_cast<PawPseudopotential&>(*dataset).core_orbitals.clear();
    SiliconCell cell(std::move(dataset));
    try {
        const PseudizedPlanewaveCoreKineticEnergyDensity core(
            cell.basis, cell.crystal, cell.set, cell.reciprocal_grid);
        FAIL() << "a PAW dataset with a core and no core orbitals gave a core τ";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("the core orbitals it tabulates (0 of them: {})"),
                  std::string::npos)
            << error.what();
    }
}

TEST(PseudizedPlanewaveCoreKineticEnergyDensity,
     GammaOnlyBasisGivesTheFullSpheresFieldAndDerivative) {
    /**
     * A Γ-only basis keeps half the density G-vectors and completes the other
     * half by symmetry: in the field's transform, and in the derivative's sum,
     * which counts each kept G-vector twice. Both have to come out as the
     * full sphere's, on the same grid.
     */
    SiliconCell full(test_support::load_example_dataset("paw/Si.upf"), {0.14, 0.125, 0.125});
    SiliconCell half(test_support::load_example_dataset("paw/Si.upf"),
                     {0.14, 0.125, 0.125},
                     /*is_gamma_only=*/true);
    ASSERT_TRUE(half.basis.is_gamma_only());
    ASSERT_EQ(half.basis.fft_rho().total_grid_points(), full.basis.fft_rho().total_grid_points());
    ASSERT_LT(half.basis.g_vector_magnitudes().size(), full.basis.g_vector_magnitudes().size());
    const PseudizedPlanewaveCoreKineticEnergyDensity on_full_sphere(
        full.basis, full.crystal, full.set, full.reciprocal_grid);
    const PseudizedPlanewaveCoreKineticEnergyDensity on_half_sphere(
        half.basis, half.crystal, half.set, half.reciprocal_grid);

    const std::vector<Real>& full_values = on_full_sphere.values();
    const std::vector<Real>& half_values = on_half_sphere.values();
    ASSERT_EQ(half_values.size(), full_values.size());
    const Real largest_value = *std::max_element(full_values.begin(), full_values.end());
    for (std::size_t point = 0; point < full_values.size(); ++point)
        ASSERT_NEAR(half_values[point], full_values[point], 1e-12 * largest_value)
            << "point " << point;

    const std::vector<Real> weight = smooth_weight(full.basis);
    const std::vector<Vector3D> full_derivative = on_full_sphere.position_derivative(weight);
    const std::vector<Vector3D> half_derivative = on_half_sphere.position_derivative(weight);
    ASSERT_EQ(half_derivative.size(), full_derivative.size());
    Real largest_derivative = 0.0;
    for (const Vector3D& atom : full_derivative)
        for (int direction = 0; direction < 3; direction++)
            largest_derivative = std::max(largest_derivative, std::abs(atom[direction]));
    EXPECT_GT(largest_derivative, 1e-4);
    for (std::size_t atom = 0; atom < full_derivative.size(); ++atom)
        for (int direction = 0; direction < 3; direction++)
            EXPECT_NEAR(half_derivative[atom][direction],
                        full_derivative[atom][direction],
                        1e-12 * largest_derivative)
                << "atom " << atom << ", direction " << direction;
}

TEST(PseudizedPlanewaveCoreKineticEnergyDensity, DatasetWithoutCoreChargeBringsNothing) {
    // No core charge, so no τ to go with one: the field is zero and moves with no atom.
    SiliconCell cell(test_support::load_example_dataset("nc/Si.pz-vbc.UPF"), {0.14, 0.125, 0.125});
    ASSERT_FALSE(cell.set[0].has_nonlinear_core_correction);
    const PseudizedPlanewaveCoreKineticEnergyDensity core(
        cell.basis, cell.crystal, cell.set, cell.reciprocal_grid);
    const std::vector<Real>& values = core.values();
    ASSERT_EQ(static_cast<int>(values.size()), cell.basis.fft_rho().total_grid_points());
    for (Real value : values)
        EXPECT_EQ(value, 0.0);
    for (const Vector3D& atom : core.position_derivative(smooth_weight(cell.basis))) {
        for (int direction = 0; direction < 3; direction++)
            EXPECT_EQ(atom[direction], 0.0);
    }
}

TEST(PseudizedPlanewaveCoreKineticEnergyDensity, CoreChargeOfADatasetThatIsNotPawBringsNothing) {
    // Its dataset has no τ for it, and refuses a run that would need one before the run asks here.
    SiliconCell cell(test_support::load_example_dataset("nc/Si.upf"));
    ASSERT_TRUE(cell.set[0].has_nonlinear_core_correction);
    ASSERT_TRUE(cell.set[0].kinetic_energy_density_refusal().has_value());
    const PseudizedPlanewaveCoreKineticEnergyDensity core(
        cell.basis, cell.crystal, cell.set, cell.reciprocal_grid);
    for (Real value : core.values())
        EXPECT_EQ(value, 0.0);
}
