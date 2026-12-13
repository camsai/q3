/**
 * What a PAW dataset answers a functional that reads the kinetic energy
 * density τ: it can give the augmentation part, from its partial waves, and
 * its core's τ, from its core orbitals, unless those cannot be built; then it
 * is refused with the reason the construction of the core's τ gives.
 */

#include "layer_0_core/types/init.hpp"
#include "layer_3_representation/pseudopotential/paw/init.hpp"
#include "layer_3_representation/pseudopotential/paw/internal/core_kinetic_energy_density.hpp"
#include "utils/paw_dataset.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace q3;
using test_support::load_paw_dataset;

TEST(PawPseudopotentialKineticEnergyDensityTest, GivesItsPartAndBringsItsPseudizedCoreTau) {
    for (const std::string element : {"C", "Si", "Cu"}) {
        const auto dataset = load_paw_dataset(element);
        EXPECT_FALSE(dataset->kinetic_energy_density_refusal().has_value()) << element;

        // Asked as any dataset is, it answers with the pseudized half of its own core's τ.
        const std::vector<Real> pseudized = dataset->core_kinetic_energy_density_pseudized();
        const PawCoreKineticEnergyDensity core = dataset->core_kinetic_energy_density();
        ASSERT_EQ(static_cast<int>(pseudized.size()), dataset->mesh_size) << element;
        ASSERT_EQ(pseudized.size(), core.pseudized().size()) << element;
        for (std::size_t point = 0; point < pseudized.size(); point++)
            EXPECT_EQ(pseudized[point], core.pseudized()[point]) << element << " point " << point;
        EXPECT_GT(*std::max_element(pseudized.begin(), pseudized.end()), 0.0) << element;
    }
}

TEST(PawPseudopotentialKineticEnergyDensityTest,
     WithoutCoreOrbitalsItIsRefusedInTheConstructionsWords) {
    // Usable as it is by a functional that does not read τ: only the asking refuses.
    const auto dataset = load_paw_dataset("Si");
    dataset->core_orbitals.clear();
    const std::optional<std::string> refusal = dataset->kinetic_energy_density_refusal();
    ASSERT_TRUE(refusal.has_value());
    EXPECT_NE(refusal->find("The PAW dataset for Si"), std::string::npos) << *refusal;
    EXPECT_NE(refusal->find("the core orbitals it tabulates (0 of them: {})"), std::string::npos)
        << *refusal;
    try {
        (void)dataset->core_kinetic_energy_density_pseudized();
        FAIL() << "a PAW dataset with a core and no core orbitals gave a core τ";
    } catch (const std::runtime_error& error) {
        EXPECT_EQ(std::string(error.what()), *refusal);
    }
}
