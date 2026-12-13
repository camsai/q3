/**
 * The UPF text helpers that match a name exactly, and the conversions that
 * name the tag, the attribute and the file when a value is missing or wrong.
 */

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "io/pseudopotential/upf_reader/utilities.hpp"

using namespace q3;
using namespace q3::upf_utilities;

namespace {

/// The message of the error `call` throws; fails the test when it throws none.
template <typename Call> std::string malformed_message_of(const Call& call) {
    try {
        call();
    } catch (const std::runtime_error& error) {
        return error.what();
    }
    ADD_FAILURE() << "nothing was refused";
    return "";
}

} // namespace

TEST(UPFUtilitiesExactAttribute, IsNotFoundInsideALongerName) {
    // "l" ends "label" and "n" ends "column": the case the helper was written for.
    const std::string tag = R"(<PP_GIPAW_CORE_ORBITAL.2 label="2S" column="7" n="2" l="1")";
    EXPECT_EQ(xml_attribute_named_exactly(tag, "l"), "1");
    EXPECT_EQ(xml_attribute_named_exactly(tag, "n"), "2");
    EXPECT_EQ(xml_attribute_named_exactly(tag, "label"), "2S");
}

TEST(UPFUtilitiesExactAttribute, TakesEitherQuoteAndBlanksAroundTheEqualsSign) {
    EXPECT_EQ(xml_attribute_named_exactly("<PP_X l = '3'", "l"), "3");
    EXPECT_EQ(xml_attribute_named_exactly("<PP_X\n  l\t=\t\"0\"", "l"), "0");
}

TEST(UPFUtilitiesExactAttribute, IsEmptyWhenTheTagHasNone) {
    EXPECT_EQ(xml_attribute_named_exactly(R"(<PP_X label="l")", "l"), "");
    EXPECT_EQ(xml_attribute_named_exactly("<PP_X l", "l"), "");
    EXPECT_EQ(xml_attribute_named_exactly(R"(<PP_X l="1)", "l"), "");
}

TEST(UPFUtilitiesOpeningTag, IsNotFoundInsideALongerTagName) {
    // "PP_X.1" is also how "PP_X.10" begins.
    const std::string text = "<PP_X.10 a='b'>ten</PP_X.10><PP_X.1>one</PP_X.1>";
    EXPECT_EQ(find_opening_tag(text, "PP_X.1", 0, std::string::npos), text.find("<PP_X.1>"));
    EXPECT_EQ(find_opening_tag(text, "PP_X.10", 0, std::string::npos), 0u);
}

TEST(UPFUtilitiesOpeningTag, EndsAtABlankAClosingBracketOrASelfClosingSlash) {
    EXPECT_EQ(find_opening_tag("<PP_X>", "PP_X", 0, std::string::npos), 0u);
    EXPECT_EQ(find_opening_tag("<PP_X a='1'>", "PP_X", 0, std::string::npos), 0u);
    EXPECT_EQ(find_opening_tag("<PP_X/>", "PP_X", 0, std::string::npos), 0u);
    EXPECT_EQ(find_opening_tag("<PP_X\n>", "PP_X", 0, std::string::npos), 0u);
}

TEST(UPFUtilitiesOpeningTag, IsSearchedFromTheStartGivenAndOnlyBeforeTheBound) {
    const std::string text = "<PP_X>first</PP_X><PP_X>second</PP_X>";
    const std::size_t second = text.rfind("<PP_X>");
    EXPECT_EQ(find_opening_tag(text, "PP_X", 1, std::string::npos), second);
    EXPECT_EQ(find_opening_tag(text, "PP_X", 1, second), std::string::npos);
    EXPECT_EQ(find_opening_tag(text, "PP_Y", 0, std::string::npos), std::string::npos);
    // A name the text ends on has no character after it to end the tag.
    EXPECT_EQ(find_opening_tag("<PP_X", "PP_X", 0, std::string::npos), std::string::npos);
}

TEST(UPFUtilitiesRequiredValue, ReadsAnIntegerAndARealNumber) {
    EXPECT_EQ(required_integer_value("12", "PP_X", "n", "file.upf"), 12);
    EXPECT_EQ(required_integer_value("-3", "PP_X", "n", "file.upf"), -3);
    EXPECT_DOUBLE_EQ(required_real_value("1.5e-2", "PP_X", "radius", "file.upf"), 0.015);
}

TEST(UPFUtilitiesRequiredValue, NamesTheTagTheAttributeAndTheFileWhenTheValueIsMissing) {
    const std::string message =
        malformed_message_of([] { (void)required_integer_value("", "PP_X", "n", "file.upf"); });
    EXPECT_NE(message.find("file.upf"), std::string::npos) << message;
    EXPECT_NE(message.find("PP_X"), std::string::npos) << message;
    EXPECT_NE(message.find("'n'"), std::string::npos) << message;
    EXPECT_NE(message.find("is missing"), std::string::npos) << message;
}

TEST(UPFUtilitiesRequiredValue, RefusesAValueThatIsNotANumberOrHasTrailingCharacters) {
    // std::stoi("20x0") returns 20: a mesh size silently cut short.
    for (const std::string value : {"two", "20x0", "1.5"}) {
        const std::string message = malformed_message_of(
            [&value] { (void)required_integer_value(value, "PP_X", "n", "file.upf"); });
        EXPECT_NE(message.find(value), std::string::npos) << message;
        EXPECT_NE(message.find("an integer"), std::string::npos) << message;
    }
    for (const std::string value : {"wide", "1.5bohr"}) {
        const std::string message = malformed_message_of(
            [&value] { (void)required_real_value(value, "PP_X", "radius", "file.upf"); });
        EXPECT_NE(message.find(value), std::string::npos) << message;
        EXPECT_NE(message.find("a number"), std::string::npos) << message;
    }
}

TEST(UPFUtilitiesRequiredValue, HeaderAttributesAreReportedAsThoseOfTheHeader) {
    const std::string message = malformed_message_of(
        [] { (void)required_integer_attribute("<PP_HEADER", "mesh_size", "file.upf"); });
    EXPECT_NE(message.find("PP_HEADER"), std::string::npos) << message;
    EXPECT_NE(message.find("'mesh_size'"), std::string::npos) << message;
    EXPECT_EQ(required_integer_attribute(R"(<PP_HEADER mesh_size="1141")", "mesh_size", "f"), 1141);
    EXPECT_DOUBLE_EQ(required_real_attribute(R"(<PP_HEADER z_valence="4.0")", "z_valence", "f"),
                     4.0);
}
