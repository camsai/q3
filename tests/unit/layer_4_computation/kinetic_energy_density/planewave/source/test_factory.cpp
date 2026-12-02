#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_3_representation/basis/planewave/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/factory.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/checkpoint.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/factory.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/null.hpp"
#include "layer_4_computation/kinetic_energy_density/planewave/source/refusing.hpp"
#include "recording_planewave_diagonalizer.hpp"

using namespace q3;

namespace {

/// A functional that reads τ, as far as the factory is concerned; it is never evaluated.
class ReadsKineticEnergyDensity : public XCFunctional {
  public:
    Real evaluate(ExchangeCorrelationEvaluation& /*evaluation*/) const override {
        throw std::logic_error("not evaluated in these tests");
    }
    [[nodiscard]] std::string name() const override {
        return "reads-tau";
    }
    [[nodiscard]] bool reads_kinetic_energy_density() const override {
        return true;
    }
};

/// Stands for the source a run offers a functional that reads τ.
std::unique_ptr<PlanewaveKineticEnergyDensitySource> offered_source() {
    return std::make_unique<RefusingPlanewaveKineticEnergyDensitySource>("offered");
}

/// A cell and a basis the checkpoint's fields can refer to; neither is read by these tests.
struct UnusedGeometry {
    Crystal crystal_structure;
    PlanewaveBasis basis;
};

} // namespace

TEST(PlanewaveKineticEnergyDensitySourceFactory, AFunctionalOfTheDensityGetsTheNullSource) {
    const auto source = create_planewave_kinetic_energy_density_source(
        *XCFunctionalFactory::create("pbe", 1), offered_source());
    EXPECT_NE(dynamic_cast<NullPlanewaveKineticEnergyDensitySource*>(source.get()), nullptr);
}

TEST(PlanewaveKineticEnergyDensitySourceFactory, AFunctionalOfTauGetsTheOfferedSource) {
    std::unique_ptr<PlanewaveKineticEnergyDensitySource> offered = offered_source();
    const PlanewaveKineticEnergyDensitySource* offered_address = offered.get();
    const auto source = create_planewave_kinetic_energy_density_source(ReadsKineticEnergyDensity(),
                                                                       std::move(offered));
    EXPECT_EQ(source.get(), offered_address);
}

/// A checkpoint that carries v_τ gives the checkpoint's fields, handed to every solve.
TEST(PlanewaveKineticEnergyDensitySourceFactory, ACheckpointWithAPotentialGivesItsFields) {
    UnusedGeometry geometry;
    const auto source = create_checkpoint_planewave_kinetic_energy_density_source(
        {{1.0, 2.0}}, {{0.25, 0.5}}, {{-1.0, -1.0}}, geometry.crystal_structure, geometry.basis);
    ASSERT_NE(dynamic_cast<CheckpointPlanewaveKineticEnergyDensitySource*>(source.get()), nullptr);
    RecordingPlanewaveDiagonalizer solver;
    source->hand_kinetic_potential_to(solver, 0);
    EXPECT_EQ(solver.kinetic_potentials, (std::vector<std::vector<Real>>{{0.25, 0.5}}));
}

/**
 * A checkpoint without v_τ gives a source that refuses a functional of τ at its
 * first use, saying why, and costs a functional of the density nothing: the
 * factory drops it for the null source.
 */
TEST(PlanewaveKineticEnergyDensitySourceFactory,
     ACheckpointWithoutAPotentialRefusesOnlyAFunctionalOfTau) {
    UnusedGeometry geometry;
    auto for_a_reader = create_planewave_kinetic_energy_density_source(
        ReadsKineticEnergyDensity(),
        create_checkpoint_planewave_kinetic_energy_density_source(
            {}, {}, {{-1.0, -1.0}}, geometry.crystal_structure, geometry.basis));
    RecordingPlanewaveDiagonalizer solver;
    try {
        for_a_reader->hand_kinetic_potential_to(solver, 0);
        FAIL() << "a functional of tau without a saved v_tau must be refused";
    } catch (const std::runtime_error& refusal) {
        EXPECT_NE(std::string(refusal.what()).find("version 4"), std::string::npos);
    }

    const auto for_the_density = create_planewave_kinetic_energy_density_source(
        *XCFunctionalFactory::create("pbe", 1),
        create_checkpoint_planewave_kinetic_energy_density_source(
            {}, {}, {{-1.0, -1.0}}, geometry.crystal_structure, geometry.basis));
    for_the_density->hand_kinetic_potential_to(solver, 0);
    EXPECT_TRUE(solver.kinetic_potentials.empty());
}

/**
 * A checkpoint that carries v_τ was written by a functional that reads τ, and
 * its bands came from a Hamiltonian with the −½∇·(v_τ∇ψ) term. A functional of
 * the density would solve without that term, in the same V_eff: it is refused,
 * by name, when the run chooses its source, before any solve.
 */
TEST(PlanewaveKineticEnergyDensitySourceFactory,
     ACheckpointWithAPotentialRefusesAFunctionalOfTheDensity) {
    UnusedGeometry geometry;
    const auto functional_of_the_density = XCFunctionalFactory::create("pbe", 1);
    try {
        create_planewave_kinetic_energy_density_source(
            *functional_of_the_density,
            create_checkpoint_planewave_kinetic_energy_density_source({{1.0, 2.0}},
                                                                      {{0.25, 0.5}},
                                                                      {{-1.0, -1.0}},
                                                                      geometry.crystal_structure,
                                                                      geometry.basis));
        FAIL() << "a saved v_tau must not be dropped for a functional that does not read tau";
    } catch (const std::runtime_error& refusal) {
        const std::string message = refusal.what();
        EXPECT_NE(message.find(functional_of_the_density->name()), std::string::npos) << message;
        EXPECT_NE(message.find("self_consistent_field"), std::string::npos) << message;
    }
}

/**
 * The saved τ and v_τ were written from the grid V_eff was: a checkpoint whose
 * v_τ has another number of grid points or of spin channels than its V_eff, or
 * whose τ does not match its v_τ, is malformed, and is refused when the source
 * is built rather than read out of bounds by a solve.
 */
TEST(PlanewaveKineticEnergyDensitySourceFactory, ACheckpointWithFieldsOfAnotherShapeIsRefused) {
    UnusedGeometry geometry;
    const std::vector<std::vector<Real>> effective_potential = {{-1.0, -1.0, -1.0}};
    // v_τ shorter than V_eff.
    EXPECT_THROW(
        create_checkpoint_planewave_kinetic_energy_density_source({{1.0, 2.0}},
                                                                  {{0.25, 0.5}},
                                                                  effective_potential,
                                                                  geometry.crystal_structure,
                                                                  geometry.basis),
        std::runtime_error);
    // v_τ of two spin channels, V_eff of one.
    EXPECT_THROW(create_checkpoint_planewave_kinetic_energy_density_source(
                     {{1.0, 2.0, 3.0}, {1.0, 2.0, 3.0}},
                     {{0.25, 0.5, 0.75}, {0.25, 0.5, 0.75}},
                     effective_potential,
                     geometry.crystal_structure,
                     geometry.basis),
                 std::runtime_error);
    // τ shorter than a v_τ that fits V_eff.
    EXPECT_THROW(
        create_checkpoint_planewave_kinetic_energy_density_source({{1.0, 2.0}},
                                                                  {{0.25, 0.5, 0.75}},
                                                                  effective_potential,
                                                                  geometry.crystal_structure,
                                                                  geometry.basis),
        std::invalid_argument);
    EXPECT_NO_THROW(
        create_checkpoint_planewave_kinetic_energy_density_source({{1.0, 2.0, 3.0}},
                                                                  {{0.25, 0.5, 0.75}},
                                                                  effective_potential,
                                                                  geometry.crystal_structure,
                                                                  geometry.basis));
}
