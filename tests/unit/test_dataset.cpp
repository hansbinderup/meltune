/* data sets: transforms, complexity, the .mlt file format, shuffling and splitting */

#include "helpers.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <tuple>

using Catch::Approx;

namespace {

void writeBytes(const std::string& path, const std::vector<uint8_t>& bytes)
{
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

std::vector<uint8_t> readBytes(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    return { std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>() };
}

template<typename T>
void put(std::vector<uint8_t>& bytes, T value)
{
    uint8_t raw[sizeof(T)];
    std::memcpy(raw, &value, sizeof(T));
    bytes.insert(bytes.end(), raw, raw + sizeof(T));
}

void requireSamePositions(const meltune::Dataset& a, const meltune::Dataset& b)
{
    REQUIRE(a.size() == b.size());
    REQUIRE(a.coefficients.size() == b.coefficients.size());
    REQUIRE(a.instances.size() == b.instances.size());
    REQUIRE(a.groupCoefficients.size() == b.groupCoefficients.size());
    REQUIRE(a.complexityCoefficients.size() == b.complexityCoefficients.size());

    for (size_t i = 0; i < a.size(); i++) {
        REQUIRE(a.result[i] == b.result[i]);
        REQUIRE(a.mgFactor[i] == b.mgFactor[i]);
        REQUIRE(a.egFactor[i] == b.egFactor[i]);
        REQUIRE(a.offset[i] == b.offset[i]);
        REQUIRE(a.staticEval[i] == b.staticEval[i]);
        REQUIRE((a.score[i] == b.score[i] || (std::isnan(a.score[i]) && std::isnan(b.score[i]))));
        REQUIRE(a.begin[i + 1] == b.begin[i + 1]);
    }
    for (size_t i = 0; i < a.coefficients.size(); i++) {
        REQUIRE(a.coefficients[i].index == b.coefficients[i].index);
        REQUIRE(a.coefficients[i].weight == b.coefficients[i].weight);
    }
}

}

TEST_CASE("transforms clamp and scale their input", "[dataset][transform]")
{
    const meltune::Transform square { .scale = -1.0, .power = 2, .divisor = 720.0, .low = 0.0, .high = 4000.0 };
    CHECK(square(120.0) == Approx(-120.0 * 120.0 / 720.0));
    CHECK(square(-50.0) == 0.0);
    CHECK(square(5000.0) == Approx(-4000.0 * 4000.0 / 720.0));

    const meltune::Transform linear { .scale = 2.0, .power = 1, .divisor = 4.0 };
    CHECK(linear(-10.0) == Approx(-5.0));
    CHECK(linear(10.0) == Approx(5.0));

    CHECK(square.derivative(120.0) == Approx(-2.0 * 120.0 / 720.0));
    CHECK(square.derivative(-1.0) == 0.0);
    CHECK(square.derivative(4500.0) == 0.0);
    CHECK(linear.derivative(3.0) == Approx(0.5));
}

TEST_CASE("complexity adjusts a score without flipping its sign", "[dataset][complexity]")
{
    meltune::ComplexityPhase off;
    CHECK(off(100.0, -50.0) == 100.0);
    CHECK(off.derivatives(100.0, -50.0) == std::pair { 1.0, 0.0 });

    meltune::ComplexityPhase eg { .enabled = true };
    CHECK(eg(100.0, -30.0) == Approx(70.0));
    CHECK(eg(-100.0, -30.0) == Approx(-70.0));
    CHECK(eg(100.0, 40.0) == Approx(140.0));
    CHECK(eg(-100.0, 40.0) == Approx(-140.0));
    CHECK(eg(100.0, -300.0) == Approx(0.0)); /* at most brought to 0 */
    CHECK(eg(-100.0, -300.0) == Approx(0.0));
    CHECK(eg(0.0, 50.0) == 0.0); /* no sign, no adjustment */

    CHECK(eg.derivatives(100.0, -30.0) == std::pair { 1.0, 1.0 });
    CHECK(eg.derivatives(-100.0, -30.0) == std::pair { 1.0, -1.0 });
    CHECK(eg.derivatives(100.0, -300.0) == std::pair { 0.0, 0.0 }); /* clamped */
    CHECK(eg.derivatives(0.0, 0.0) == std::pair { 1.0, 0.0 }); /* a tune that starts from 0 can still move */

    meltune::ComplexityPhase shrinkOnly { .enabled = true, .high = 0.0 }; /* stockfish 11 style mg */
    CHECK(shrinkOnly(100.0, 50.0) == Approx(100.0));
    CHECK(shrinkOnly(100.0, -50.0) == Approx(50.0));
    CHECK(shrinkOnly.derivatives(100.0, 50.0) == std::pair { 1.0, 0.0 });
}

TEST_CASE("positions are stored as sparse coefficients", "[dataset]")
{
    constexpr auto infos = MELTUNE_TERM_INFOS(TEST_LINEAR_TERMS);
    meltune::Dataset data(meltune::Layout::fromInfos(infos));

    test::LinearTrace trace {};
    trace.material[1] = 2;
    trace.bonus[7] = -1;
    data.add({ .result = 1.0f, .mgFactor = 1.0f, .egFactor = 0.0f, .staticEval = 0.0f }, meltune::flatTrace(trace));
    data.add({ .result = 0.5f, .mgFactor = 0.5f, .egFactor = 0.5f, .staticEval = 0.0f }, meltune::flatTrace(test::LinearTrace {}));

    REQUIRE(data.size() == 2);
    const auto first = data.coefficientsOf(0);
    REQUIRE(first.size() == 2);
    CHECK(first[0].index == 1);
    CHECK(first[0].weight == 2);
    CHECK(first[1].index == 11);
    CHECK(first[1].weight == -1);
    CHECK(data.coefficientsOf(1).empty());
    CHECK_FALSE(data.hasScores());
    CHECK_FALSE(data.hasGroups());
    CHECK_FALSE(data.hasComplexity());
}

TEST_CASE("traces that don't match the layout are refused", "[dataset]")
{
    auto [data, hidden] = test::groupDataset(1);
    const std::vector<int16_t> wrongSize(3, 1);
    const std::vector<int16_t> rightSize(data.parameters(), 0);

    CHECK_THROWS(data.add({}, wrongSize));
    CHECK_THROWS(data.add({}, rightSize, {}, wrongSize));

    const std::array<meltune::GroupTrace, 1> unknownGroup { meltune::GroupTrace { 5, 1, rightSize } };
    CHECK_THROWS(data.add({}, rightSize, unknownGroup));
    const std::array<meltune::GroupTrace, 1> shortGroup { meltune::GroupTrace { 0, 1, wrongSize } };
    CHECK_THROWS(data.add({}, rightSize, shortGroup));

    test::TempFile file("writer-refuses.mlt");
    meltune::TraceWriter writer(file.path(), data.layout);
    CHECK_THROWS(writer.add({}, wrongSize));
    CHECK_THROWS(writer.add({}, rightSize, unknownGroup));
}

TEST_CASE("data sets survive a save and load", "[dataset][file]")
{
    test::TempFile file("roundtrip.mlt");

    SECTION("linear terms, with and without scores")
    {
        for (const bool scores : { false, true }) {
            auto [data, hidden] = test::linearDataset(2000, 3, scores);
            data.save(file.path());
            const auto loaded = meltune::Dataset::load(file.path());

            requireSamePositions(data, loaded);
            CHECK(loaded.hasScores() == scores);
            CHECK(loaded.layout.current == hidden);
            REQUIRE(loaded.layout.tables.size() == 2);
            CHECK(loaded.layout.tables[1].name == "bonus");
            CHECK(loaded.layout.tables[1].offset == 4);
        }
    }

    SECTION("groups")
    {
        auto [data, hidden] = test::groupDataset(500);
        data.save(file.path());
        const auto loaded = meltune::Dataset::load(file.path());

        requireSamePositions(data, loaded);
        REQUIRE(loaded.layout.groups.size() == 1);
        const auto& group = loaded.layout.groups[0];
        CHECK(group.name == "king safety");
        CHECK(group.mg.power == 2);
        CHECK(group.mg.high == 4000.0);
        CHECK(std::isinf(group.eg.high));
        for (size_t i = 0; i < data.instances.size(); i++) {
            CHECK(loaded.instances[i].group == data.instances[i].group);
            CHECK(loaded.instances[i].sign == data.instances[i].sign);
            CHECK(loaded.instances[i].end - loaded.instances[i].begin == data.instances[i].end - data.instances[i].begin);
        }
    }

    SECTION("complexity")
    {
        auto [data, hidden] = test::complexityDataset(500);
        data.layout.complexity.mg = { .enabled = true, .high = 0.0 };
        data.save(file.path());
        const auto loaded = meltune::Dataset::load(file.path());

        requireSamePositions(data, loaded);
        CHECK(loaded.layout.complexity.eg.enabled);
        CHECK(std::isinf(loaded.layout.complexity.eg.high));
        CHECK(loaded.layout.complexity.mg.enabled);
        CHECK(loaded.layout.complexity.mg.high == 0.0);
        for (size_t i = 0; i < data.size(); i++) {
            REQUIRE(loaded.complexityOf(i).size() == data.complexityOf(i).size());
        }
    }
}

TEST_CASE("the trace writer streams the same file as Dataset::save", "[dataset][file]")
{
    auto [data, hidden] = test::groupDataset(300);
    test::TempFile saved("saved.mlt");
    test::TempFile streamed("streamed.mlt");
    data.save(saved.path());

    {
        meltune::TraceWriter writer(streamed.path(), data.layout);
        for (size_t i = 0; i < data.size(); i++) {
            /* back to dense traces, as an engine would give them */
            std::vector<int16_t> linear(data.parameters(), 0);
            for (const auto& c : data.coefficientsOf(i)) {
                linear[c.index] = c.weight;
            }
            std::vector<std::vector<int16_t>> dense;
            for (const auto& instance : data.instancesOf(i)) {
                auto& d = dense.emplace_back(data.parameters(), 0);
                for (const auto& c : data.coefficientsOf(instance)) {
                    d[c.index] = c.weight;
                }
            }
            std::vector<meltune::GroupTrace> groups;
            size_t k = 0;
            for (const auto& instance : data.instancesOf(i)) {
                groups.push_back({ instance.group, instance.sign, dense[k++] });
            }
            writer.add(data.info(i), linear, groups);
        }
        CHECK(writer.count() == data.size());
    }

    CHECK(readBytes(saved.path()) == readBytes(streamed.path()));
}

TEST_CASE("version 1 files still load", "[dataset][file]")
{
    std::vector<uint8_t> bytes { 'M', 'E', 'L', 'T', 'U', 'N', 'E', '1' };
    put<uint32_t>(bytes, 1);
    put<uint16_t>(bytes, 3);
    bytes.insert(bytes.end(), { 'm', 'a', 't' });
    put<uint32_t>(bytes, 2);
    for (const double v : { 100.0, 300.0, 120.0, 280.0 }) {
        put<double>(bytes, v);
    }
    /* one position: 1 x mat[0], -1 x mat[1] */
    for (const float v : { 1.0f, std::numeric_limits<float>::quiet_NaN(), 0.25f, 0.75f, 0.0f, 5.0f }) {
        put<float>(bytes, v);
    }
    put<uint16_t>(bytes, 2);
    put<uint16_t>(bytes, 0);
    put<int16_t>(bytes, 1);
    put<uint16_t>(bytes, 1);
    put<int16_t>(bytes, -1);

    test::TempFile file("v1.mlt");
    writeBytes(file.path(), bytes);
    const auto data = meltune::Dataset::load(file.path());

    REQUIRE(data.size() == 1);
    CHECK(data.parameters() == 2);
    CHECK(data.layout.current == std::vector<double> { 100.0, 300.0, 120.0, 280.0 });
    CHECK(data.layout.groups.empty());
    CHECK_FALSE(data.hasComplexity());
    CHECK(data.coefficientsOf(0).size() == 2);
    CHECK(data.egFactor[0] == 0.75f);
    CHECK(meltune::evaluate(data, 0, data.layout.current) == Approx(0.25 * (100 - 300) + 0.75 * (120 - 280)));
}

TEST_CASE("broken files are refused with an error", "[dataset][file]")
{
    auto [data, hidden] = test::groupDataset(50);
    test::TempFile file("broken.mlt");
    data.save(file.path());
    const auto good = readBytes(file.path());

    SECTION("missing file")
    {
        CHECK_THROWS(meltune::Dataset::load(file.path() + ".missing"));
    }

    SECTION("wrong magic")
    {
        auto bytes = good;
        bytes[0] = 'X';
        writeBytes(file.path(), bytes);
        CHECK_THROWS(meltune::Dataset::load(file.path()));
    }

    SECTION("empty file")
    {
        writeBytes(file.path(), {});
        CHECK_THROWS(meltune::Dataset::load(file.path()));
    }

    SECTION("truncated anywhere")
    {
        for (const size_t cut : { size_t { 10 }, size_t { 40 }, good.size() / 2, good.size() - 1 }) {
            writeBytes(file.path(), { good.begin(), good.begin() + static_cast<std::ptrdiff_t>(cut) });
            CHECK_THROWS(meltune::Dataset::load(file.path()));
        }
    }

    SECTION("parameter index outside the layout")
    {
        /* the last position's complexity block is empty (u16 0): make it one coefficient with index 999 */
        auto bytes = good;
        bytes.resize(bytes.size() - 2);
        put<uint16_t>(bytes, 1);
        put<uint16_t>(bytes, 999);
        put<int16_t>(bytes, 1);
        writeBytes(file.path(), bytes);
        CHECK_THROWS(meltune::Dataset::load(file.path()));
    }
}

TEST_CASE("loading can be limited to the first positions", "[dataset][file]")
{
    auto [data, hidden] = test::linearDataset(1000);
    test::TempFile file("limit.mlt");
    data.save(file.path());

    const auto loaded = meltune::Dataset::load(file.path(), 123);
    REQUIRE(loaded.size() == 123);
    CHECK(loaded.result[122] == data.result[122]);
}

TEST_CASE("shuffling keeps every position and is reproducible", "[dataset]")
{
    auto [original, hidden] = test::groupDataset(2000);

    /* a fingerprint per position that doesn't depend on the order */
    const auto fingerprints = [](const meltune::Dataset& d) {
        std::multiset<std::tuple<float, float, float, size_t, size_t>> out;
        for (size_t i = 0; i < d.size(); i++) {
            out.insert({ d.staticEval[i], d.mgFactor[i], d.result[i], d.coefficientsOf(i).size(), d.instancesOf(i).size() });
        }
        return out;
    };

    auto a = original;
    auto b = original;
    auto c = original;
    a.shuffle(1);
    b.shuffle(1);
    c.shuffle(2);

    CHECK(fingerprints(a) == fingerprints(original));
    requireSamePositions(a, b);
    CHECK(a.staticEval != c.staticEval);
    CHECK(a.staticEval != original.staticEval);

    /* the evaluation of every position is unchanged by the move */
    double sumOriginal = 0.0, sumShuffled = 0.0;
    for (size_t i = 0; i < original.size(); i++) {
        sumOriginal += meltune::evaluate(original, i, hidden);
        sumShuffled += meltune::evaluate(a, i, hidden);
    }
    CHECK(sumShuffled == Approx(sumOriginal));
}

TEST_CASE("splitting off moves the tail into a new data set", "[dataset]")
{
    auto [data, hidden] = test::complexityDataset(1000);
    const auto copy = data;
    auto tail = data.splitOff(800);

    REQUIRE(data.size() == 800);
    REQUIRE(tail.size() == 200);
    for (size_t i = 0; i < 800; i++) {
        REQUIRE(meltune::evaluate(data, i, hidden) == meltune::evaluate(copy, i, hidden));
    }
    for (size_t i = 0; i < 200; i++) {
        REQUIRE(meltune::evaluate(tail, i, hidden) == meltune::evaluate(copy, 800 + i, hidden));
    }
    CHECK(tail.layout.complexity.eg.enabled);
}
