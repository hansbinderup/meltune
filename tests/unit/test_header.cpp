/* the source file with the tuned values */

#include "helpers.h"

#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <fstream>
#include <sstream>

namespace {

meltune::Result resultFor(const meltune::Layout& layout, std::vector<double> params)
{
    REQUIRE(params.size() == 2 * layout.parameters());
    meltune::Result result {};
    result.params = std::move(params);
    result.epoch = 42;
    result.K = 3.0;
    result.trainLoss = 0.0725;
    result.validationLoss = 0.0726;
    return result;
}

meltune::Layout smallLayout()
{
    meltune::Layout layout;
    layout.tables = { { "material", 2, 0 }, { "bonus", 3, 2 } };
    layout.current.assign(10, 0.0);
    return layout;
}

}

TEST_CASE("templates expand placeholders and escaped braces", "[header]")
{
    const meltune::Placeholders values { { "name", "psqt" }, { "mg", "-3" } };
    CHECK(meltune::expandTemplate("{name} = {{ {mg} }}", values) == "psqt = { -3 }");
    CHECK(meltune::expandTemplate("no placeholders", values) == "no placeholders");
    CHECK(meltune::expandTemplate("", values).empty());
    CHECK_THROWS(meltune::expandTemplate("{unknown}", values));
    CHECK_THROWS(meltune::expandTemplate("{name", values));
    CHECK_THROWS(meltune::expandTemplate("name}", values));
}

TEST_CASE("the default format writes one rounded line per table", "[header]")
{
    const auto layout = smallLayout();
    /* mg: 100.4 -0.4 1.5 -2.5 7 | eg: 200.6 0.2 -1.5 3 -7.49 */
    const auto result = resultFor(layout, { 100.4, -0.4, 1.5, -2.5, 7, 200.6, 0.2, -1.5, 3, -7.49 });

    meltune::HeaderFormat format;
    format.prologue = "// epoch {epoch}, K {k}\nconstexpr Terms s_terms = {{\n";
    format.epilogue = "}};\n";

    CHECK(meltune::formatHeader(format, layout, result) ==
          "// epoch 42, K 3.0000\n"
          "constexpr Terms s_terms = {\n"
          "    .material = { TermScore(100, 201), TermScore(0, 0), },\n"
          "    .bonus = { TermScore(2, -2), TermScore(-3, 3), TermScore(7, -7), },\n"
          "};\n");
}

TEST_CASE("formats can wrap lines, name entries and keep decimals", "[header]")
{
    const auto layout = smallLayout();
    const auto result = resultFor(layout, { 1, 2, 3, 4, 5, 0.25, -0.125, 0, 0, 1 });

    meltune::HeaderFormat format;
    format.tableBegin = "{name}[{size}]:";
    format.entry = " {index}={mg}/{eg}";
    format.tableEnd = "\n";
    format.entriesPerLine = 2;
    format.lineBreak = "\n  ";
    format.decimals = 2;

    CHECK(meltune::formatHeader(format, layout, result) ==
          "material[2]: 0=1.00/0.25 1=2.00/-0.13\n"
          "bonus[3]: 0=3.00/0.00 1=4.00/0.00\n"
          "   2=5.00/1.00\n");
}

TEST_CASE("headers are written whole", "[header][file]")
{
    const auto layout = smallLayout();
    const auto result = resultFor(layout, std::vector<double>(10, 1.0));
    test::TempFile file("tuned.h");

    meltune::HeaderFormat format { .prologue = "// {positions} positions, lr {lr}\n" };
    meltune::writeHeader(file.path(), format, layout, result, { .learningRate = 0.5, .positions = 1234 });

    std::ifstream in(file.path());
    std::stringstream text;
    text << in.rdbuf();
    CHECK(text.str().starts_with("// 1234 positions, lr 0.5\n    .material = { TermScore(1, 1), TermScore(1, 1), },\n"));
    CHECK_FALSE(std::filesystem::exists(file.path() + ".tmp"));

    /* a broken template leaves the previous file untouched */
    format.prologue = "{oops}";
    CHECK_THROWS(meltune::writeHeader(file.path(), format, layout, result));
    CHECK(std::filesystem::file_size(file.path()) == text.str().size());
}
