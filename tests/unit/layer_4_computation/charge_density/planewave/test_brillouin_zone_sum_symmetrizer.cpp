#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <vector>

#include "layer_4_computation/charge_density/planewave/brillouin_zone_sum_symmetrizer.hpp"
#include "layer_4_computation/charge_density/planewave/init.hpp"
#include "layer_4_computation/iterator/kohn_sham/planewave/execution/serial.hpp"
#include "utils/converged_silicon.hpp"

using namespace q3;
using test_support::ConvergedSilicon;

namespace {

/// One process standing for two pools that hold equal shares: the sum over pools doubles a field.
class TwoEqualPoolsExecutionPolicy : public execution::PlanewaveSerialExecutionPolicy {
  public:
    void reduce_charge_density(std::vector<std::vector<Real>>& charge_density) const override {
        ++number_of_reductions;
        for (std::vector<Real>& channel : charge_density) {
            for (Real& value : channel) {
                value *= 2.0;
            }
        }
    }

    mutable int number_of_reductions = 0;
};

} // namespace

/**
 * A field is completed as the density is: summed over the pools, then
 * averaged over the space group -- the same two steps, in that order, as
 * reducing and symmetrizing it by hand.
 */
TEST(PlanewaveBrillouinZoneSumSymmetrizer, SumsOverThePoolsThenAveragesOverTheGroup) {
    const ConvergedSilicon silicon(2);
    const PlanewaveBasis& basis = silicon.planewave().planewave_basis();
    PlanewaveChargeDensitySymmetrizer symmetrizer;
    symmetrizer.build_shells(silicon.crystal_structure, basis);
    ASSERT_TRUE(symmetrizer.is_initialized());
    const TwoEqualPoolsExecutionPolicy pools;
    const PlanewaveBrillouinZoneSumSymmetrizer sum_symmetrizer(pools, symmetrizer, basis, 1);

    std::vector<std::vector<Real>> field{silicon.scf_iterator->charge_density_real()};
    for (std::size_t point = 0; point < field[0].size(); ++point) {
        field[0][point] *= 1.0 + 0.1 * std::cos(0.3 * static_cast<Real>(point));
    }
    std::vector<std::vector<Real>> by_hand = field;
    for (Real& value : by_hand[0]) {
        value *= 2.0;
    }
    symmetrizer.symmetrize(basis, by_hand, 1);

    sum_symmetrizer.sum_over_pools_and_symmetrize(field);
    EXPECT_EQ(pools.number_of_reductions, 1);
    EXPECT_EQ(field, by_hand);
}
