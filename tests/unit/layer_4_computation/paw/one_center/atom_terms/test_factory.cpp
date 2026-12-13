/**
 * create_one_center_atom_terms(): the functional hands over the pointwise
 * form it has, and that picks how the one-center terms evaluate it.
 */

#include "layer_0_core/types/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/internal/evaluation/init.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/libxc.hpp"
#include "layer_4_computation/effective_potential/internal/exchange_correlation/semilocal/meta_gga/libxc.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/factory.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/init.hpp"
#include "layer_4_computation/paw/one_center/convention/init.hpp"
#include "layer_4_computation/paw/one_center/species_context.hpp"
#include <gtest/gtest.h>
#include <xc.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace q3;
using namespace q3::paw_one_center;

namespace {

/// A functional that couples distant points: it has no pointwise form.
class WholeCellFunctional : public XCFunctional {
  public:
    /// Nothing to evaluate: only its lack of a pointwise form is tested.
    [[nodiscard]] Real evaluate(ExchangeCorrelationEvaluation& /*evaluation*/) const override {
        return 0.0;
    }

    /// The name a refusal quotes.
    [[nodiscard]] std::string name() const override {
        return "whole-cell-test-functional";
    }
};

} // namespace

TEST(OneCenterAtomTermsFactoryTest, FunctionalOfTheDensityGetsThePointwiseVariant) {
    XC_LibXC pbe(XC_GGA_X_PBE, XC_GGA_C_PBE);
    std::unique_ptr<OneCenterAtomTerms> atom_terms = create_one_center_atom_terms(pbe);
    ASSERT_NE(atom_terms, nullptr);
    /**
     * The pointwise variant has a convention rebuild its reference state with the functional
     * itself.
     */
    const SpeciesOneCenterContext context;
    ReferenceStateInputs inputs;
    atom_terms->describe_reference_state(context, inputs);
    EXPECT_EQ(inputs.functional, &pbe.pointwise());
    EXPECT_EQ(inputs.harmonic_gradients, &context.harmonic_gradients);
}

TEST(OneCenterAtomTermsFactoryTest, FunctionalOfTheKineticEnergyDensityGetsTheMetaGGAVariant) {
    LibXCMetaGGAExchangeCorrelationFunctional r2scan(
        XC_MGGA_X_R2SCAN, XC_MGGA_C_R2SCAN, 1, "r2scan");
    std::unique_ptr<OneCenterAtomTerms> atom_terms = create_one_center_atom_terms(r2scan);
    ASSERT_NE(atom_terms, nullptr);
    // The meta-GGA variant has no reference state to offer: its functional refuses, saying why.
    const SpeciesOneCenterContext context;
    ReferenceStateInputs inputs;
    atom_terms->describe_reference_state(context, inputs);
    ASSERT_NE(inputs.functional, nullptr);
    std::vector<Real> density{0.1};
    std::vector<Real> potential;
    std::vector<Real> energy_density;
    try {
        inputs.functional->compute(density, potential, energy_density);
        FAIL() << "the meta-GGA variant's reference functional evaluated";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("reads the kinetic energy density"),
                  std::string::npos)
            << error.what();
    }
}

TEST(OneCenterAtomTermsFactoryTest, FunctionalWithoutAPointwiseFormIsRefusedByName) {
    WholeCellFunctional functional;
    try {
        (void)create_one_center_atom_terms(functional);
        FAIL() << "a functional with no pointwise form was accepted";
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("whole-cell-test-functional"), std::string::npos) << message;
        EXPECT_NE(message.find("PAW one-center terms"), std::string::npos) << message;
    }
}
