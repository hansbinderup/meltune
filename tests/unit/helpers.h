#pragma once

/* shared helpers for the meltune unit tests: synthetic data sets with known ("hidden") values */

#include "meltune/meltune.h"

#include <array>
#include <cmath>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

#define TEST_LINEAR_TERMS(X) \
    X(material, 4)           \
    X(bonus, 8)

#define TEST_SAFETY_TERMS(X) \
    X(material, 4)           \
    X(danger, 6)

#define TEST_COMPLEXITY_TERMS(X) \
    X(material, 4)               \
    X(complexityPawns, 1)        \
    X(complexityFlanks, 1)       \
    X(complexityOffset, 1)

namespace test {

MELTUNE_DECLARE_TRACE(LinearTrace, TEST_LINEAR_TERMS)
MELTUNE_DECLARE_TRACE(SafetyTrace, TEST_SAFETY_TERMS)
MELTUNE_DECLARE_TRACE(ComplexityTrace, TEST_COMPLEXITY_TERMS)

struct Synthetic {
    meltune::Dataset data;
    std::vector<double> hidden; /* the values the results were generated with */
};

/* a file in the temp directory that is removed when it goes out of scope */
class TempFile {
public:
    explicit TempFile(const std::string& name)
        : m_path((std::filesystem::temp_directory_path() / ("meltune-test-" + std::to_string(::getpid()) + "-" + name)).string())
    {
    }
    ~TempFile()
    {
        std::error_code ec;
        std::filesystem::remove(m_path, ec);
    }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;

    const std::string& path() const
    {
        return m_path;
    }

private:
    std::string m_path;
};

/* results drawn from sigmoid(E) with K = 1 */
inline float drawResult(std::mt19937_64& rng, double E)
{
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    return unit(rng) < meltune::sigmoid(1.0, E) ? 1.0f : 0.0f;
}

/* E = phase * sum(w * mg) + (1 - phase) * sum(w * eg), 12 parameters */
inline Synthetic linearDataset(size_t positions, uint64_t seed = 42, bool withScores = false)
{
    constexpr auto infos = MELTUNE_TERM_INFOS(TEST_LINEAR_TERMS);
    auto layout = meltune::Layout::fromInfos(infos);
    const size_t P = layout.parameters();

    std::mt19937_64 rng { seed };
    std::uniform_real_distribution<double> value(-150.0, 150.0);
    std::vector<double> hidden(2 * P);
    for (auto& v : hidden) {
        v = value(rng);
    }
    layout.current = hidden;

    meltune::Dataset data(layout);
    std::uniform_int_distribution<int> count(-2, 2);
    std::uniform_real_distribution<double> unit(0.0, 1.0);

    for (size_t n = 0; n < positions; n++) {
        LinearTrace trace {};
        for (auto& t : trace.material) {
            t = static_cast<int16_t>(count(rng));
        }
        for (auto& t : trace.bonus) {
            t = static_cast<int16_t>(count(rng) * (unit(rng) < 0.3));
        }

        const auto flat = meltune::flatTrace(trace);
        const double phase = unit(rng);
        double mg = 0.0, eg = 0.0;
        for (size_t i = 0; i < P; i++) {
            mg += flat[i] * hidden[i];
            eg += flat[i] * hidden[P + i];
        }

        const double E = phase * mg + (1.0 - phase) * eg;
        meltune::PositionInfo info { .result = drawResult(rng, E),
            .mgFactor = static_cast<float>(phase),
            .egFactor = static_cast<float>(1.0 - phase),
            .staticEval = static_cast<float>(E) };
        if (withScores) {
            info.score = static_cast<float>(E);
        }
        data.add(info, flat);
    }

    return { std::move(data), hidden };
}

inline const meltune::Group& safetyGroup()
{
    static const meltune::Group group { .name = "king safety",
        .mg = { .scale = -1.0, .power = 2, .divisor = 720.0, .low = 0.0, .high = 4000.0 },
        .eg = { .scale = -1.0, .power = 1, .divisor = 4.0, .low = 0.0 } };
    return group;
}

/* material is linear, danger goes through a king safety group once per king (sign +1 / -1) */
inline Synthetic groupDataset(size_t positions, uint64_t seed = 7)
{
    constexpr auto infos = MELTUNE_TERM_INFOS(TEST_SAFETY_TERMS);
    auto layout = meltune::Layout::fromInfos(infos);
    const size_t P = layout.parameters();
    const uint16_t safety = layout.addGroup(safetyGroup());

    std::mt19937_64 rng { seed };
    std::uniform_real_distribution<double> material(-150.0, 150.0);
    std::uniform_real_distribution<double> danger(20.0, 90.0);
    std::vector<double> hidden(2 * P);
    for (size_t i = 0; i < 4; i++) {
        hidden[i] = material(rng);
        hidden[P + i] = material(rng);
    }
    for (size_t i = 4; i < P; i++) {
        hidden[i] = danger(rng);
        hidden[P + i] = danger(rng);
    }
    layout.current = hidden;

    meltune::Dataset data(layout);
    std::uniform_int_distribution<int> count(-2, 2);
    std::uniform_int_distribution<int> attackers(0, 3);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    const auto& group = layout.groups[safety];

    for (size_t n = 0; n < positions; n++) {
        SafetyTrace linear {};
        for (auto& t : linear.material) {
            t = static_cast<int16_t>(count(rng));
        }

        std::array<SafetyTrace, 2> kings {};
        for (auto& king : kings) {
            for (auto& t : king.danger) {
                t = static_cast<int16_t>(attackers(rng) * (unit(rng) < 0.5));
            }
        }

        const auto flat = meltune::flatTrace(linear);
        const std::array<std::span<const int16_t>, 2> kingFlat { meltune::flatTrace(kings[0]), meltune::flatTrace(kings[1]) };
        const std::array<int8_t, 2> signs { 1, -1 };

        const double phase = unit(rng);
        double mg = 0.0, eg = 0.0;
        for (size_t i = 0; i < P; i++) {
            mg += flat[i] * hidden[i];
            eg += flat[i] * hidden[P + i];
        }
        for (size_t k = 0; k < 2; k++) {
            double xmg = 0.0, xeg = 0.0;
            for (size_t i = 0; i < P; i++) {
                xmg += kingFlat[k][i] * hidden[i];
                xeg += kingFlat[k][i] * hidden[P + i];
            }
            mg += signs[k] * group.mg(xmg);
            eg += signs[k] * group.eg(xeg);
        }

        const double E = phase * mg + (1.0 - phase) * eg;
        const std::array<meltune::GroupTrace, 2> groups { meltune::GroupTrace { safety, signs[0], kingFlat[0] },
            meltune::GroupTrace { safety, signs[1], kingFlat[1] } };
        data.add({ .result = drawResult(rng, E),
                     .mgFactor = static_cast<float>(phase),
                     .egFactor = static_cast<float>(1.0 - phase),
                     .staticEval = static_cast<float>(E) },
            flat, groups);
    }

    return { std::move(data), hidden };
}

/* material is linear, eg += sign(eg) * max(c, -|eg|) with c from the complexity terms (eg values only) */
inline Synthetic complexityDataset(size_t positions, uint64_t seed = 11)
{
    constexpr auto infos = MELTUNE_TERM_INFOS(TEST_COMPLEXITY_TERMS);
    auto layout = meltune::Layout::fromInfos(infos);
    const size_t P = layout.parameters();
    layout.complexity.eg.enabled = true;

    std::mt19937_64 rng { seed };
    std::uniform_real_distribution<double> material(-150.0, 150.0);
    std::vector<double> hidden(2 * P, 0.0);
    for (size_t i = 0; i < 4; i++) {
        hidden[i] = material(rng);
        hidden[P + i] = material(rng);
    }
    hidden[P + 4] = 9.0;
    hidden[P + 5] = 45.0;
    hidden[P + 6] = -120.0;
    layout.current = hidden;

    meltune::Dataset data(layout);
    std::uniform_int_distribution<int> count(-2, 2);
    std::uniform_int_distribution<int> pawns(0, 16);
    std::uniform_real_distribution<double> unit(0.0, 1.0);

    for (size_t n = 0; n < positions; n++) {
        ComplexityTrace linear {};
        for (auto& t : linear.material) {
            t = static_cast<int16_t>(count(rng) * (unit(rng) < 0.5));
        }

        ComplexityTrace complexity {};
        complexity.complexityPawns[0] = static_cast<int16_t>(pawns(rng));
        complexity.complexityFlanks[0] = unit(rng) < 0.5;
        complexity.complexityOffset[0] = 1;

        const auto flat = meltune::flatTrace(linear);
        const auto complexityFlat = meltune::flatTrace(complexity);

        const double phase = unit(rng);
        double mg = 0.0, eg = 0.0, c = 0.0;
        for (size_t i = 0; i < P; i++) {
            mg += flat[i] * hidden[i];
            eg += flat[i] * hidden[P + i];
            c += complexityFlat[i] * hidden[P + i];
        }
        eg = layout.complexity.eg(eg, c);

        const double E = phase * mg + (1.0 - phase) * eg;
        data.add({ .result = drawResult(rng, E),
                     .mgFactor = static_cast<float>(phase),
                     .egFactor = static_cast<float>(1.0 - phase),
                     .staticEval = static_cast<float>(E) },
            flat, {}, complexityFlat);
    }

    return { std::move(data), hidden };
}

/* settings that converge quickly on the synthetic data (K = 1, cross entropy) */
inline meltune::Config fastConfig(size_t epochs = 20)
{
    meltune::Config config;
    config.epochs = epochs;
    config.batchSize = 4096;
    config.K = 1.0;
    config.loss = meltune::Loss::Bce;
    config.optimizer.biasCorrection = true;
    config.schedule = { .type = meltune::ScheduleType::Cosine, .learningRate = 2.0 };
    config.checkpointInterval = 0;
    return config;
}

inline double maxError(const meltune::Parameters& a, const std::vector<double>& b)
{
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        worst = std::max(worst, std::abs(a[i] - b[i]));
    }
    return worst;
}

/* numerical derivative of the evaluation of position i */
inline meltune::Parameters numericDerivative(const meltune::Dataset& data, size_t i, const meltune::Parameters& params, double h = 1e-4)
{
    meltune::Parameters out(params.size());
    for (size_t j = 0; j < params.size(); j++) {
        auto plus = params;
        auto minus = params;
        plus[j] += h;
        minus[j] -= h;
        out[j] = (meltune::evaluate(data, i, plus) - meltune::evaluate(data, i, minus)) / (2.0 * h);
    }
    return out;
}

inline meltune::Parameters analyticDerivative(const meltune::Dataset& data, size_t i, const meltune::Parameters& params)
{
    const size_t P = data.parameters();
    meltune::Parameters out(2 * P, 0.0);
    meltune::forEachDerivative(data, i, params, [&](uint16_t index, double dmg, double deg) {
        out[index] += dmg;
        out[P + index] += deg;
    });
    return out;
}

}
