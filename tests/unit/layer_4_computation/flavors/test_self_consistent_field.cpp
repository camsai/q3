#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/summed.hpp"
#include "layer_4_computation/flavors/self_consistent_field.hpp"

using namespace q3;

/**
 * ── What an SCF reports ──────────────────────────────────────────────
 *
 * Dispersion energy, the per-atom force breakdown, the scalar pressure, both
 * magnetizations, DFT+U Tr[n] and the trajectory were printed by the run and
 * nowhere else, so anything that wanted them had to regular-expression them
 * back out of stdout. SelfConsistentFieldFlavor lists them now, through the
 * helpers below, which the bindings' SCFSolver shares; these tests pin the
 * shapes that schemas/q3/results.json describes, and the omit-rather-than-zero
 * rule that lets a reader tell "not applicable" from "came out at zero".
 */

namespace {

const nlohmann::json* find_property(const nlohmann::json& serialized, const std::string& name) {
    for (const auto& property : serialized["properties"]["records"]) {
        if (property["name"] == name) {
            return &property;
        }
    }
    return nullptr;
}

/// One SCF iteration as the iterator's history records it.
struct Iteration {
    Real total_energy_in_ry;
    Real density_residual;
};

/// A Hubbard manifold, as far as the occupation report reads one.
struct Manifold {
    int atom_index;
};

nlohmann::json serialized(const generated::Results& results) {
    return nlohmann::json::parse(results_json_string(results));
}

} // namespace

TEST(SelfConsistentFieldRecords, TheTrajectoryIsAnEsseConvergenceRecordWithItsResiduals) {
    generated::Results results = new_results("self_consistent_field");
    SelfConsistentFieldFlavor::record_convergence(
        results, std::vector<Iteration>{{-15.0, 1.0e-2}, {-15.7, 1.0e-5}, {-15.8, 1.0e-9}});

    const nlohmann::json parsed = serialized(results);

    const nlohmann::json* convergence = find_property(parsed, "convergence_electronic");
    ASSERT_NE(convergence, nullptr);
    EXPECT_EQ((*convergence)["units"], "Ry");
    ASSERT_EQ((*convergence)["data"].size(), 1u);
    EXPECT_DOUBLE_EQ((*convergence)["data"][0][2], -15.8);
    ASSERT_EQ(parsed["runtime_log"]["density_residuals"].size(), 3u);
    EXPECT_DOUBLE_EQ(parsed["runtime_log"]["density_residuals"][2], 1.0e-9);
}

TEST(SelfConsistentFieldRecords, NoConvergenceRecordWithoutATrajectory) {
    generated::Results results = new_results("self_consistent_field");
    SelfConsistentFieldFlavor::record_convergence(results, std::vector<Iteration>{});

    const nlohmann::json parsed = serialized(results);

    EXPECT_EQ(find_property(parsed, "convergence_electronic"), nullptr);
    EXPECT_FALSE(parsed["runtime_log"].contains("density_residuals"));
}

TEST(SelfConsistentFieldRecords, BothMomentsAreListedWhenSpinPolarized) {
    generated::Results results = new_results("self_consistent_field");
    SelfConsistentFieldFlavor::record_magnetization(results, Magnetization{0.0, 2.6});

    const nlohmann::json parsed = serialized(results);

    const nlohmann::json* total = find_property(parsed, "magnetization_total");
    const nlohmann::json* absolute = find_property(parsed, "magnetization_absolute");
    ASSERT_NE(total, nullptr);
    ASSERT_NE(absolute, nullptr);
    EXPECT_DOUBLE_EQ((*total)["value"], 0.0);
    EXPECT_DOUBLE_EQ((*absolute)["value"], 2.6);
    EXPECT_EQ((*total)["units"], "uB");
}

TEST(SelfConsistentFieldRecords, MomentsAreOmittedRatherThanEmittedAsZero) {
    /**
     * A zero total is what a converged antiferromagnet reports, so emitting
     * zeros for a spin-unpolarized run would make the two indistinguishable.
     */
    generated::Results results = new_results("self_consistent_field");
    SelfConsistentFieldFlavor::record_magnetization(results, std::nullopt);

    const nlohmann::json parsed = serialized(results);

    EXPECT_EQ(find_property(parsed, "magnetization_total"), nullptr);
    EXPECT_EQ(find_property(parsed, "magnetization_absolute"), nullptr);
}

TEST(SelfConsistentFieldRecords, TheOccupationTraceIsListedPerManifold) {
    generated::Results results = new_results("self_consistent_field");
    SelfConsistentFieldFlavor::record_hubbard_occupations(
        results, {{4.8, 4.03}}, std::vector<Manifold>{{0}});

    const nlohmann::json parsed = serialized(results);

    const nlohmann::json& occupations = parsed["properties"]["hubbard_occupations"];
    ASSERT_EQ(occupations.size(), 1u);
    EXPECT_EQ(occupations[0]["atom_index"], 0);
    EXPECT_DOUBLE_EQ(occupations[0]["occupation_trace"][0], 4.8);
    EXPECT_DOUBLE_EQ(occupations[0]["occupation_trace"][1], 4.03);
}

TEST(SelfConsistentFieldRecords, NoOccupationsWithoutHubbardManifolds) {
    generated::Results results = new_results("self_consistent_field");
    SelfConsistentFieldFlavor::record_hubbard_occupations(results, {}, std::vector<Manifold>{});

    EXPECT_FALSE(serialized(results)["properties"].contains("hubbard_occupations"));
}

TEST(SelfConsistentFieldRecords, ForcesAreListedWithTheirPerAtomBreakdown) {
    generated::Results results = new_results("self_consistent_field");
    AtomicForcesContributions contributions;
    contributions.ewald = {{0.3, 0.0, 0.0}, {-0.3, 0.0, 0.0}};
    contributions.nonlocal = {{0.2, 0.0, 0.0}, {-0.2, 0.0, 0.0}};
    SelfConsistentFieldFlavor::record_forces(
        results, {{0.5, 0.0, 0.0}, {-0.5, 0.0, 0.0}}, contributions);

    const nlohmann::json parsed = serialized(results);

    const nlohmann::json* forces = find_property(parsed, "atomic_forces");
    ASSERT_NE(forces, nullptr);
    EXPECT_DOUBLE_EQ((*forces)["values"][1]["value"][0], -0.5);
    const nlohmann::json expected_ewald = {
        {"name", "atomic_forces"},
        {"units", "Ry/a.u."},
        {"values",
         {{{"id", 1}, {"value", {0.3, 0.0, 0.0}}}, {{"id", 2}, {"value", {-0.3, 0.0, 0.0}}}}},
    };
    EXPECT_EQ(parsed["properties"]["force_contributions"]["ewald"], expected_ewald);
    EXPECT_EQ(parsed["properties"]["force_contributions"]["nonlocal"]["values"][0]["value"][0],
              0.2);
}

TEST(SelfConsistentFieldRecords, ComputedStressIsListedWithItsPressureAndBreakdown) {
    generated::Results results = new_results("self_consistent_field");
    StressTensorTotal total;
    StressTensorContributions contributions;
    for (int axis = 0; axis < 3; axis++) {
        total.values[axis][axis] = -5.0;
        contributions.kinetic[axis][axis] = -5.0;
    }
    total.pressure = -5.0;
    SelfConsistentFieldFlavor::record_stress(results, total, contributions);

    const nlohmann::json parsed = serialized(results);

    const nlohmann::json* stress = find_property(parsed, "stress_tensor");
    ASSERT_NE(stress, nullptr);
    EXPECT_EQ((*stress)["units"], "kbar");
    EXPECT_DOUBLE_EQ((*stress)["value"][2][2], -5.0);
    const nlohmann::json* pressure = find_property(parsed, "pressure");
    ASSERT_NE(pressure, nullptr);
    EXPECT_DOUBLE_EQ((*pressure)["value"], -5.0);
    EXPECT_EQ((*pressure)["units"], "kbar");
    EXPECT_DOUBLE_EQ(parsed["properties"]["stress_contributions"]["kinetic"]["value"][1][1], -5.0);
    EXPECT_TRUE(parsed["properties"]["stress_contributions"].contains("local_pseudopotential"));
}

TEST(SelfConsistentFieldRecords, EveryReasonTheStressIsIncompleteIsKept) {
    generated::Results results = new_results("self_consistent_field");
    SelfConsistentFieldFlavor::record_incomplete_stress(results, "no DFT+U stress term");
    SelfConsistentFieldFlavor::record_incomplete_stress(results, "distributed band group");

    const nlohmann::json parsed = serialized(results);

    EXPECT_EQ(parsed["runtime_log"]["incomplete"]["stress"],
              "no DFT+U stress term; distributed band group");
    EXPECT_FALSE(parsed["runtime_log"]["incomplete"].contains("forces"));
}

namespace {

/**
 * A functional whose energy depends on where the atoms are, as one organised
 * around them does, and which says whether its forces leave a term out.
 */
class PositionDependentFunctional : public XCFunctional {
  public:
    explicit PositionDependentFunctional(std::optional<std::string> missing_force_term,
                                         std::optional<std::string> missing_stress_term = {})
        : missing_force_term_(std::move(missing_force_term))
        , missing_stress_term_(std::move(missing_stress_term)) {}

    [[nodiscard]] Real evaluate(ExchangeCorrelationEvaluation& /*evaluation*/) const override {
        return 0.0;
    }

    [[nodiscard]] std::optional<std::string> missing_force_term() const override {
        return missing_force_term_;
    }

    [[nodiscard]] std::optional<std::string> missing_stress_term() const override {
        return missing_stress_term_;
    }

    [[nodiscard]] std::string name() const override {
        return "position-dependent";
    }

  private:
    std::optional<std::string> missing_force_term_;
    std::optional<std::string> missing_stress_term_;
};

/// Forces of two atoms with an exchange-correlation term of their own, or without one.
AtomicForcesContributions two_atom_contributions(bool with_exchange_correlation) {
    AtomicForcesContributions contributions;
    contributions.ewald = {{0.3, 0.0, 0.0}, {-0.3, 0.0, 0.0}};
    if (with_exchange_correlation) {
        contributions.exchange_correlation =
            std::vector<Vector3D>{{0.0, 0.04, 0.0}, {0.0, -0.04, 0.0}};
    }
    return contributions;
}

} // namespace

/**
 * A functional organised around atoms adds its −∂E/∂R as the
 * `exchange_correlation` force contribution. Any other run's breakdown has no
 * such key, so its results are what they were before the term existed.
 */
TEST(SelfConsistentFieldRecords, TheExchangeCorrelationForceIsListedOnlyWhenThereIsOne) {
    generated::Results with_term = new_results("self_consistent_field");
    SelfConsistentFieldFlavor::record_forces(
        with_term, {{0.3, 0.04, 0.0}, {-0.3, -0.04, 0.0}}, two_atom_contributions(true));
    const nlohmann::json parsed = serialized(with_term);
    ASSERT_TRUE(parsed["properties"]["force_contributions"].contains("exchange_correlation"));
    const nlohmann::json& term =
        parsed["properties"]["force_contributions"]["exchange_correlation"];
    EXPECT_EQ(term["units"], "Ry/a.u.");
    EXPECT_DOUBLE_EQ(term["values"][1]["value"][1], -0.04);

    generated::Results without_term = new_results("self_consistent_field");
    SelfConsistentFieldFlavor::record_forces(
        without_term, {{0.3, 0.0, 0.0}, {-0.3, 0.0, 0.0}}, two_atom_contributions(false));
    EXPECT_FALSE(serialized(without_term)["properties"]["force_contributions"].contains(
        "exchange_correlation"));
}

/**
 * Forces from a functional that says it leaves a term out are recorded as
 * incomplete, with its reason, which is what stops the relaxation workflows;
 * a functional whose forces are complete leaves no runtime_log.incomplete at
 * all. A sum of functionals gives every term's reason.
 */
TEST(SelfConsistentFieldRecords, AFunctionalThatLeavesAForceTermOutMarksTheForcesIncomplete) {
    generated::Results incomplete = new_results("self_consistent_field");
    SelfConsistentFieldFlavor::record_forces(
        incomplete, {{0.3, 0.04, 0.0}, {-0.3, -0.04, 0.0}}, two_atom_contributions(true));
    SelfConsistentFieldFlavor::record_missing_force_term(
        incomplete, PositionDependentFunctional("the block cutoff is not differentiated"));
    const nlohmann::json parsed = serialized(incomplete);
    EXPECT_EQ(parsed["runtime_log"]["incomplete"]["forces"],
              "the block cutoff is not differentiated");
    EXPECT_FALSE(parsed["runtime_log"]["incomplete"].contains("stress"));
    EXPECT_TRUE(parsed["properties"]["force_contributions"].contains("exchange_correlation"));

    generated::Results complete = new_results("self_consistent_field");
    SelfConsistentFieldFlavor::record_forces(
        complete, {{0.3, 0.04, 0.0}, {-0.3, -0.04, 0.0}}, two_atom_contributions(true));
    SelfConsistentFieldFlavor::record_missing_force_term(complete,
                                                         PositionDependentFunctional(std::nullopt));
    EXPECT_FALSE(serialized(complete)["runtime_log"].contains("incomplete"));

    std::vector<std::unique_ptr<XCFunctional>> terms;
    terms.push_back(std::make_unique<PositionDependentFunctional>("first term"));
    terms.push_back(std::make_unique<PositionDependentFunctional>(std::nullopt));
    terms.push_back(std::make_unique<PositionDependentFunctional>("third term"));
    generated::Results summed = new_results("self_consistent_field");
    SelfConsistentFieldFlavor::record_missing_force_term(
        summed, SummedExchangeCorrelationFunctional(std::move(terms)));
    EXPECT_EQ(serialized(summed)["runtime_log"]["incomplete"]["forces"], "first term; third term");
}

/**
 * A functional without a strain derivative supplies no stress, and the results
 * say why; one with it supplies the stress and leaves runtime_log.incomplete out.
 */
TEST(SelfConsistentFieldRecords, AFunctionalWithoutAStrainDerivativeSuppliesNoStress) {
    generated::Results without_strain_derivative = new_results("self_consistent_field");
    EXPECT_TRUE(SelfConsistentFieldFlavor::record_missing_stress_term(
        without_strain_derivative,
        PositionDependentFunctional(std::nullopt, "no strain derivative of the features")));
    const nlohmann::json parsed = serialized(without_strain_derivative);
    EXPECT_EQ(parsed["runtime_log"]["incomplete"]["stress"],
              "no strain derivative of the features");
    EXPECT_FALSE(parsed["runtime_log"]["incomplete"].contains("forces"));

    generated::Results with_strain_derivative = new_results("self_consistent_field");
    EXPECT_FALSE(SelfConsistentFieldFlavor::record_missing_stress_term(
        with_strain_derivative, PositionDependentFunctional(std::nullopt)));
    EXPECT_FALSE(serialized(with_strain_derivative)["runtime_log"].contains("incomplete"));
}
