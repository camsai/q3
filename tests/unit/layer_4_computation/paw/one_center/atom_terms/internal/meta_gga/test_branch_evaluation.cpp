/**
 * What a branch comes to: zeros of the right shape to project onto, the
 * Hartree potential added to each spin channel's own, and one spin channel
 * handed over with the energies counted once.
 */

#include <gtest/gtest.h>

#include <vector>

#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/branch_evaluation.hpp"
#include "layer_4_computation/paw/one_center/atom_terms/internal/meta_gga/lm_channels.hpp"
#include "layer_4_computation/paw/one_center/energy.hpp"

using namespace q3;
using namespace q3::paw_one_center;

TEST(MetaGGAOneCenterBranchEvaluation, StartsAsZerosForEverySpinAndLmChannel) {
    const MetaGGAOneCenterBranchEvaluation branch(2, 4, 3);
    const LmChannels zeros(4, std::vector<Real>(3, 0.0));
    for (const auto* potentials : {&branch.exchange_correlation_potential_lm,
                                   &branch.gradient_radial_weight_lm,
                                   &branch.gradient_angular_weight_lm,
                                   &branch.kinetic_energy_density_potential_lm}) {
        ASSERT_EQ(potentials->size(), 2u);
        EXPECT_EQ((*potentials)[0], zeros);
        EXPECT_EQ((*potentials)[1], zeros);
    }
    EXPECT_TRUE(branch.potential_lm.empty());
    EXPECT_DOUBLE_EQ(branch.hartree_energy, 0.0);
    EXPECT_DOUBLE_EQ(branch.exchange_correlation_energy, 0.0);
}

TEST(MetaGGAOneCenterBranchEvaluation, AddsTheHartreePotentialToEachSpinChannelsOwn) {
    MetaGGAOneCenterBranchEvaluation branch(2, 1, 2);
    branch.exchange_correlation_potential_lm[0][0] = {1.0, 2.0};
    branch.exchange_correlation_potential_lm[1][0] = {-1.0, 0.5};
    branch.add_hartree_potential({{10.0, 20.0}}, 2);

    ASSERT_EQ(branch.potential_lm.size(), 2u);
    EXPECT_EQ(branch.potential_lm[0][0], (std::vector<Real>{11.0, 22.0}));
    EXPECT_EQ(branch.potential_lm[1][0], (std::vector<Real>{9.0, 20.5}));
    // Asked again it replaces, and does not add a third channel.
    branch.add_hartree_potential({{0.0, 0.0}}, 2);
    ASSERT_EQ(branch.potential_lm.size(), 2u);
    EXPECT_EQ(branch.potential_lm[0][0], (std::vector<Real>{1.0, 2.0}));
}

TEST(MetaGGAOneCenterBranchEvaluation, HandsOverTheEnergiesOnTheFirstSpinChannelOnly) {
    MetaGGAOneCenterBranchEvaluation branch(2, 1, 2);
    branch.hartree_energy = 3.0;
    branch.exchange_correlation_energy = -1.5;
    branch.gradient_radial_weight_lm[1][0] = {0.25, 0.5};
    branch.gradient_angular_weight_lm[1][0] = {4.0, 8.0};
    branch.add_hartree_potential({{1.0, 1.0}}, 2);

    OneCenterBranch first;
    OneCenterBranch second;
    branch.fill(first, 0);
    branch.fill(second, 1);
    EXPECT_DOUBLE_EQ(first.hartree_energy, 3.0);
    EXPECT_DOUBLE_EQ(first.xc_energy, -1.5);
    // A sum over the channels counts each energy once.
    EXPECT_DOUBLE_EQ(second.hartree_energy, 0.0);
    EXPECT_DOUBLE_EQ(second.xc_energy, 0.0);
    EXPECT_EQ(second.potential_lm, branch.potential_lm[1]);
    EXPECT_EQ(second.gradient_radial_weight_lm[0], (std::vector<Real>{0.25, 0.5}));
    EXPECT_EQ(second.gradient_angular_weight_lm[0], (std::vector<Real>{4.0, 8.0}));
}
