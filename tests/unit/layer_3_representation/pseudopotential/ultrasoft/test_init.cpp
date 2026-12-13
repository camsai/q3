/**
 * What an ultrasoft dataset answers a functional that reads the kinetic energy
 * density τ: it cannot give the augmentation part, and says so in its own
 * words, which are the words the run is refused with.
 */

#include "layer_0_core/types/init.hpp"
#include "layer_3_representation/pseudopotential/init.hpp"
#include "layer_3_representation/pseudopotential/ultrasoft/init.hpp"
#include "utils/example_dataset.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace q3;

TEST(UltrasoftPseudopotentialKineticEnergyDensityTest, IsRefusedWithWhatItCannotGive) {
    // With and without a core charge: the augmentation part is what it lacks either way.
    for (const std::string path : {"us/Si_PBE_USPP.UPF", "us/cu_pbe_v1.2.uspp.F.UPF"}) {
        const auto dataset = test_support::load_example_dataset(path);
        ASSERT_NE(dynamic_cast<const UltrasoftPseudopotential*>(dataset.get()), nullptr) << path;
        const std::optional<std::string> refusal = dataset->kinetic_energy_density_refusal();
        ASSERT_TRUE(refusal.has_value()) << path;
        EXPECT_NE(refusal->find("The dataset for " + dataset->element + " is ultrasoft"),
                  std::string::npos)
            << *refusal;
        EXPECT_NE(refusal->find("partial waves"), std::string::npos) << *refusal;
        EXPECT_NE(refusal->find("PAW or norm-conserving"), std::string::npos) << *refusal;
    }
}

TEST(UltrasoftPseudopotentialKineticEnergyDensityTest, BringsNoCoreTau) {
    // Its core charge, where it has one, comes with no τ; the run is refused before it would ask.
    const auto dataset = test_support::load_example_dataset("us/cu_pbe_v1.2.uspp.F.UPF");
    ASSERT_TRUE(dataset->has_nonlinear_core_correction);
    const std::vector<Real> pseudized = dataset->core_kinetic_energy_density_pseudized();
    ASSERT_EQ(static_cast<int>(pseudized.size()), dataset->mesh_size);
    EXPECT_TRUE(
        std::all_of(pseudized.begin(), pseudized.end(), [](Real value) { return value == 0.0; }));
}
