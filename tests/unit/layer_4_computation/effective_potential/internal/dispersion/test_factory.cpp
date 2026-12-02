#include <gtest/gtest.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "layer_1_structure/crystal/crystal.hpp"
#include "layer_4_computation/effective_potential/internal/dispersion/factory.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/factory.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"

using namespace q3;

namespace {

Crystal make_silicon_fcc() {
    Crystal crystal_structure;
    crystal_structure.set_from_lattice_type(2, 10.263048); // FCC silicon, same as test_d3bj.cpp
    AtomSpecies silicon{"Si", 28.08, 4.0, "Si.pz-vbc.UPF"};
    crystal_structure.add_species(silicon);
    crystal_structure.add_atom({0, {0.0, 0.0, 0.0}});
    crystal_structure.add_atom({0, {0.25, 0.25, 0.25}});
    crystal_structure.compute_derived_quantities();
    return crystal_structure;
}

/// A functional meant to be used with `parameter_set`, if any; it is never evaluated.
class NamesDispersionParameterSet : public XCFunctional {
  public:
    explicit NamesDispersionParameterSet(std::optional<std::string> parameter_set)
        : parameter_set_(std::move(parameter_set)) {}

    Real evaluate(ExchangeCorrelationEvaluation& /*evaluation*/) const override {
        throw std::logic_error("not evaluated in these tests");
    }
    [[nodiscard]] std::optional<std::string> dispersion_parameter_set() const override {
        return parameter_set_;
    }
    [[nodiscard]] std::string name() const override {
        return "names-a-parameter-set";
    }

  private:
    std::optional<std::string> parameter_set_;
};

/// A functional meant to be used with PBE's parameters, the set `d3bj` holds.
const NamesDispersionParameterSet pbe_parameters("pbe");

} // namespace

// ── Scheme resolution ───────────────────────────────────────────────

TEST(DispersionCalculatorFactory, NoneResolvesToNullCalculator) {
    Crystal crystal_structure = make_silicon_fcc();
    auto calculator = create_dispersion_calculator("none", pbe_parameters, crystal_structure);
    EXPECT_EQ(calculator->name(), "none");
}

TEST(DispersionCalculatorFactory, EmptyStringResolvesToNullCalculator) {
    Crystal crystal_structure = make_silicon_fcc();
    auto calculator = create_dispersion_calculator("", pbe_parameters, crystal_structure);
    EXPECT_EQ(calculator->name(), "none");
}

TEST(DispersionCalculatorFactory, D3bjResolvesToD3bjCalculator) {
    Crystal crystal_structure = make_silicon_fcc();
    auto calculator = create_dispersion_calculator("d3bj", pbe_parameters, crystal_structure);
    EXPECT_EQ(calculator->name(), "d3bj");
    /**
     * Same physical value the direct-construction tests in test_d3bj.cpp pin
     * against QE -- here only asserting the factory wired up the real scheme,
     * not the Null object (which would return exactly zero).
     */
    EXPECT_LT(calculator->compute_energy(), 0.0);
}

TEST(DispersionCalculatorFactory, UnknownSchemeThrows) {
    /**
     * An unrecognized scheme must fail loudly, not silently run without the
     * correction the user asked for (the pre-factory behavior).
     */
    Crystal crystal_structure = make_silicon_fcc();
    EXPECT_THROW(create_dispersion_calculator("d3", pbe_parameters, crystal_structure),
                 std::runtime_error);
    EXPECT_THROW(create_dispersion_calculator("ts", pbe_parameters, crystal_structure),
                 std::runtime_error);
}

/**
 * ── Null object contract ────────────────────────────────────────────
 *
 * The orchestrators (forces/stress assembly, SCF energy hookup) call the
 * dispersion interface unconditionally, so the "none" scheme must contribute
 * exact zeros of the right shape.
 */

TEST(NullDispersionCalculator, EnergyIsExactlyZero) {
    Crystal crystal_structure = make_silicon_fcc();
    auto calculator = create_dispersion_calculator("none", pbe_parameters, crystal_structure);
    EXPECT_EQ(calculator->compute_energy(), 0.0);
}

TEST(NullDispersionCalculator, GradientsAreZeroWithOneForcePerAtom) {
    Crystal crystal_structure = make_silicon_fcc();
    auto calculator = create_dispersion_calculator("none", pbe_parameters, crystal_structure);
    DispersionGradients gradients = calculator->compute_gradients();

    ASSERT_EQ(gradients.forces.size(),
              static_cast<std::size_t>(crystal_structure.number_of_atoms()));
    for (const auto& force : gradients.forces) {
        EXPECT_EQ(force.x, 0.0);
        EXPECT_EQ(force.y, 0.0);
        EXPECT_EQ(force.z, 0.0);
    }
    for (int direction_a = 0; direction_a < 3; direction_a++) {
        for (int direction_b = 0; direction_b < 3; direction_b++) {
            EXPECT_EQ(gradients.stress[direction_a][direction_b], 0.0);
        }
    }
}

// ── The parameter set belongs to the functional ─────────────────────

/**
 * `d3bj` holds PBE's damping parameters and no others: it is given to a
 * functional meant to be used with that set, and refused to a functional that
 * names another set or none, by the functional's name and the set it wants,
 * rather than run with PBE's parameters.
 */
TEST(DispersionCalculatorFactory, D3bjIsRefusedToAFunctionalOfAnotherParameterSet) {
    Crystal crystal_structure = make_silicon_fcc();
    EXPECT_EQ(create_dispersion_calculator("d3bj", pbe_parameters, crystal_structure)->name(),
              "d3bj");

    try {
        (void)create_dispersion_calculator(
            "d3bj", NamesDispersionParameterSet("b3lyp5"), crystal_structure);
        FAIL() << "another functional's parameters must not be replaced by PBE's";
    } catch (const std::runtime_error& refusal) {
        const std::string message = refusal.what();
        EXPECT_NE(message.find("'names-a-parameter-set'"), std::string::npos) << message;
        EXPECT_NE(message.find("'b3lyp5'"), std::string::npos) << message;
        EXPECT_NE(message.find("'none'"), std::string::npos) << message;
    }

    try {
        (void)create_dispersion_calculator(
            "d3bj", NamesDispersionParameterSet(std::nullopt), crystal_structure);
        FAIL() << "a functional that names no set must not be given PBE's";
    } catch (const std::runtime_error& refusal) {
        const std::string message = refusal.what();
        EXPECT_NE(message.find("'names-a-parameter-set'"), std::string::npos) << message;
        EXPECT_NE(message.find("names no dispersion parameter set"), std::string::npos) << message;
    }
}

/// "none" needs no parameters: every functional gets the Null calculator.
TEST(DispersionCalculatorFactory, NoneIsAcceptedWithEveryFunctional) {
    Crystal crystal_structure = make_silicon_fcc();
    for (const std::optional<std::string>& parameter_set : {std::optional<std::string>("pbe"),
                                                            std::optional<std::string>("b3lyp5"),
                                                            std::optional<std::string>()}) {
        const NamesDispersionParameterSet functional(parameter_set);
        EXPECT_EQ(create_dispersion_calculator("none", functional, crystal_structure)->name(),
                  "none");
        EXPECT_EQ(create_dispersion_calculator("", functional, crystal_structure)->name(), "none");
    }
}

/**
 * The functionals a run can ask for: PBE under each of its names is meant to
 * be used with the "pbe" set and gets `d3bj`; another LibXC pair names no set
 * and is refused it.
 */
TEST(DispersionCalculatorFactory, OnlyPbeAmongTheLibxcFunctionalsGetsD3bj) {
    Crystal crystal_structure = make_silicon_fcc();
    for (const std::string name : {"pbe", "PBE", "libxc:101:130", "XC-000I-000I-101L-130L"}) {
        const auto functional = XCFunctionalFactory::create(name, 1);
        EXPECT_EQ(functional->dispersion_parameter_set(), std::optional<std::string>("pbe"))
            << name;
        EXPECT_NO_THROW((void)create_dispersion_calculator("d3bj", *functional, crystal_structure))
            << name;
    }
    for (const std::string name : {"pbesol", "revpbe", "blyp", "pz"}) {
        const auto functional = XCFunctionalFactory::create(name, 1);
        EXPECT_FALSE(functional->dispersion_parameter_set().has_value()) << name;
        EXPECT_THROW((void)create_dispersion_calculator("d3bj", *functional, crystal_structure),
                     std::runtime_error)
            << name;
        EXPECT_NO_THROW((void)create_dispersion_calculator("none", *functional, crystal_structure))
            << name;
    }
}
