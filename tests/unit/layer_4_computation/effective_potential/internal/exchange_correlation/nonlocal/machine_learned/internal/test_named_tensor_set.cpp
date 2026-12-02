#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "layer_4_computation/effective_potential/internal/exchange_correlation/nonlocal/machine_learned/internal/named_tensor_set.hpp"

using namespace q3;

/// Shape and name mistakes in a tensor set are errors at the point they are made.
TEST(NamedTensorSet, RefusesDuplicateNamesAndMisshapenTensors) {
    NamedTensorSet tensors;
    tensors.add({"density", {1, 2}, {1.0, 2.0}});
    EXPECT_THROW(tensors.add({"density", {1}, {3.0}}), std::invalid_argument);
    EXPECT_THROW(tensors.add({"gradient", {2, 2}, {1.0, 2.0, 3.0}}), std::invalid_argument);
    EXPECT_THROW((void)tensors.at("gradient"), std::out_of_range);

    tensors.scale(2.0);
    EXPECT_EQ(tensors.at("density").values, (std::vector<double>{2.0, 4.0}));
}
