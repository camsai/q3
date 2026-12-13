/**
 * What a norm-conserving dataset answers a functional that reads the kinetic
 * energy density τ.
 *
 * Two questions are put to every dataset, whatever its kind: why it cannot
 * give its part of τ to a run that takes every part beyond the orbitals' from
 * the datasets, and what τ goes with its core charge on the plane-wave grid.
 * The consumers (the SCF iterators, the core τ on the grid) act on the answers
 * and never ask what kind of dataset they hold, so the answers are what there
 * is to check, one kind at a time: the norm-conserving answers here, the
 * ultrasoft and PAW ones beside their own classes.
 */

#include "layer_0_core/types/init.hpp"
#include "layer_3_representation/pseudopotential/init.hpp"
#include "utils/example_dataset.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using namespace q3;

TEST(PseudopotentialKineticEnergyDensityTest, NormConservingDatasetWithoutCoreChargeGivesItsPart) {
    // Its part of τ is its orbitals'.
    const auto dataset = test_support::load_example_dataset("nc/Si.pz-vbc.UPF");
    ASSERT_FALSE(dataset->has_nonlinear_core_correction);
    EXPECT_FALSE(dataset->kinetic_energy_density_refusal().has_value());
}

TEST(PseudopotentialKineticEnergyDensityTest, CoreChargeWithNoTauOfItsOwnIsRefused) {
    /**
     * A run of norm-conserving datasets never asks; one that takes each core's τ from its dataset
     * does.
     */
    const auto dataset = test_support::load_example_dataset("nc/Si.upf");
    ASSERT_TRUE(dataset->has_nonlinear_core_correction);
    const std::optional<std::string> refusal = dataset->kinetic_energy_density_refusal();
    ASSERT_TRUE(refusal.has_value());
    EXPECT_NE(refusal->find("The dataset for " + dataset->element), std::string::npos) << *refusal;
    EXPECT_NE(refusal->find("core charge"), std::string::npos) << *refusal;
    EXPECT_NE(refusal->find("norm-conserving ones throughout"), std::string::npos) << *refusal;
}

TEST(PseudopotentialKineticEnergyDensityTest, NormConservingDatasetBringsNoCoreTau) {
    // With or without a core charge: one that would need a τ is refused before it is asked.
    for (const std::string path : {"nc/Si.pz-vbc.UPF", "nc/Si.upf"}) {
        const auto dataset = test_support::load_example_dataset(path);
        const std::vector<Real> pseudized = dataset->core_kinetic_energy_density_pseudized();
        ASSERT_EQ(static_cast<int>(pseudized.size()), dataset->mesh_size) << path;
        EXPECT_TRUE(std::all_of(pseudized.begin(), pseudized.end(), [](Real value) {
            return value == 0.0;
        })) << path;
    }
}

TEST(PseudopotentialRadialMeshTest, TablesAreCutOrZeroPaddedToTheMesh) {
    Pseudopotential dataset;
    dataset.mesh_size = 4;
    // Shorter than the mesh, as a file gives a table that stops at a cutoff radius.
    EXPECT_EQ(dataset.on_radial_mesh({1.0, 2.0}), (std::vector<Real>{1.0, 2.0, 0.0, 0.0}));
    // Longer than the mesh.
    EXPECT_EQ(dataset.on_radial_mesh({1.0, 2.0, 3.0, 4.0, 5.0}),
              (std::vector<Real>{1.0, 2.0, 3.0, 4.0}));
    EXPECT_EQ(dataset.on_radial_mesh({}), std::vector<Real>(4, 0.0));
}
