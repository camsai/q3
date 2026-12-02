#include <gtest/gtest.h>

#include <optional>
#include <string>

#include "utils/join_strings.hpp"

using namespace q3;

/**
 * Strings are kept in order, separated by "; " unless told otherwise, and an absent one adds
 * nothing.
 */
TEST(JoinStrings, KeepsEveryStringInOrder) {
    EXPECT_EQ(join_strings(std::nullopt, std::nullopt), std::nullopt);
    EXPECT_EQ(join_strings(std::nullopt, std::string("first")), "first");
    EXPECT_EQ(join_strings(std::string("first"), std::nullopt), "first");
    EXPECT_EQ(join_strings(std::string("first"), std::string("second")), "first; second");
    EXPECT_EQ(join_strings(join_strings(std::string("first"), std::string("second")),
                           std::string("third")),
              "first; second; third");
    EXPECT_EQ(join_strings(std::string("first"), std::string("second"), ", "), "first, second");
}
