#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <string>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/factory.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/feature_builder/uniform_grid.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/neighbour_coupling_energy_model.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/registry.hpp"

using namespace q3;

namespace {

/// The request the registered builder was last called with.
ExchangeCorrelationFunctionalRequest last_request;

/**
 * Register the test functional once per process: the registry is process-wide
 * and refuses a name it already has, so a repeated test run must not add twice.
 */
void register_test_functional() {
    if (exchange_correlation_functional_registry().find("registry_test_functional") != nullptr) {
        return;
    }
    exchange_correlation_functional_registry().add(
        std::make_unique<RegisteredExchangeCorrelationFunctional>(
            std::vector<std::string>{"registry_test_functional", "registry_test_alias"},
            [](const ExchangeCorrelationFunctionalRequest& request) {
                last_request = request;
                return std::make_unique<MachineLearnedExchangeCorrelationFunctional>(
                    "registry-test",
                    std::make_unique<UniformGridExchangeCorrelationFeatureBuilder>(),
                    std::make_unique<NeighbourCouplingEnergyModel>(1.0));
            }));
}

} // namespace

/**
 * `model.functional` reaches a registered functional by the part before the
 * first ':', in any case, and the entry receives the rest exactly as written.
 */
TEST(ExchangeCorrelationFunctionalRegistry, FactoryBuildsARegisteredFunctionalByName) {
    register_test_functional();

    auto functional = XCFunctionalFactory::create("Registry_Test_Functional:Model-1.1:Fast", 2);
    EXPECT_EQ(functional->name(), "registry-test");
    EXPECT_EQ(last_request.arguments, "Model-1.1:Fast");
    EXPECT_EQ(last_request.number_of_spin_components, 2);

    auto by_alias = XCFunctionalFactory::create("registry_test_alias");
    EXPECT_EQ(by_alias->name(), "registry-test");
    EXPECT_EQ(last_request.arguments, "");
    EXPECT_EQ(last_request.number_of_spin_components, 1);
}

/**
 * A name registered in mixed case is stored in lower case, which is how the
 * factory looks it up, so it is found rather than silently never matched.
 */
TEST(ExchangeCorrelationFunctionalRegistry, StoresRegisteredNamesInLowerCase) {
    const RegisteredExchangeCorrelationFunctional entry(
        {"Mixed_Case_Functional", "ALIAS"}, [](const ExchangeCorrelationFunctionalRequest&) {
            return std::make_unique<MachineLearnedExchangeCorrelationFunctional>(
                "mixed-case",
                std::make_unique<UniformGridExchangeCorrelationFeatureBuilder>(),
                std::make_unique<NeighbourCouplingEnergyModel>(1.0));
        });
    EXPECT_EQ(entry.names(), (std::vector<std::string>{"mixed_case_functional", "alias"}));
    EXPECT_EQ(entry.create(ExchangeCorrelationFunctionalRequest{})->name(), "mixed-case");
}

/// A name no entry answers to is still LibXC's to resolve, or to refuse.
TEST(ExchangeCorrelationFunctionalRegistry, UnregisteredNamesFallThroughToLibXC) {
    register_test_functional();

    EXPECT_TRUE(XCFunctionalFactory::create("PBE")->pointwise().requires_density_gradient());
    EXPECT_TRUE(XCFunctionalFactory::create("libxc:gga_x_rpbe:gga_c_pbe")
                    ->pointwise()
                    .requires_density_gradient());
    EXPECT_THROW(XCFunctionalFactory::create("registry_test_functional_typo"), std::runtime_error);
}

/**
 * A functional without a point-by-point form says so by name, which is the
 * message a PAW run with it stops on.
 */
TEST(ExchangeCorrelationFunctionalRegistry, WholeCellFunctionalRefusesThePointwiseForm) {
    register_test_functional();
    auto functional = XCFunctionalFactory::create("registry_test_functional");
    try {
        (void)functional->pointwise();
        FAIL() << "pointwise() should have refused";
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("registry-test"), std::string::npos) << message;
        EXPECT_NE(message.find("point-by-point"), std::string::npos) << message;
    }
}
