/* meltune self test: tunes a synthetic linear evaluation and checks that the hidden values are recovered */

#include "meltune/meltune.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>

#define SELFTEST_TERMS(X) \
    X(material, 4)        \
    X(bonus, 8)

MELTUNE_DECLARE_TRACE(SelftestTrace, SELFTEST_TERMS)

/* king safety style test: material is linear, the danger terms go through a non linear group */
#define SAFETY_TERMS(X) \
    X(material, 4)      \
    X(danger, 6)

MELTUNE_DECLARE_TRACE(SafetyTrace, SAFETY_TERMS)

/* complexity test: material is linear, the complexity terms adjust the eg score (Ethereal style) */
#define COMPLEXITY_TERMS(X) \
    X(material, 4)          \
    X(complexityPawns, 1)   \
    X(complexityFlanks, 1)  \
    X(complexityOffset, 1)

MELTUNE_DECLARE_TRACE(ComplexityTrace, COMPLEXITY_TERMS)

namespace {

int failures = 0;

void check(bool condition, const char* what)
{
    std::printf("%s %s\n", condition ? "[ok]  " : "[FAIL]", what);
    failures += !condition;
}

/*
 * per king: danger = sum(count * value), eval -= sign * (danger^2 / 720) in mg and danger / 4 in eg
 * (the shape of Meltdown's king safety, with a steeper eg so that the eg values are well determined). the tuner starts the danger values 40% off and must find them.
 */
void groupTest()
{
    constexpr auto infos = MELTUNE_TERM_INFOS(SAFETY_TERMS);
    auto layout = meltune::Layout::fromInfos(infos);
    const size_t P = layout.parameters();

    const uint16_t safety = layout.addGroup({ .name = "king safety",
        .mg = { .scale = -1.0, .power = 2, .divisor = 720.0, .low = 0.0, .high = 4000.0 },
        .eg = { .scale = -1.0, .power = 1, .divisor = 4.0, .low = 0.0 } });

    std::vector<double> hidden(2 * P);
    std::mt19937_64 rng { 7 };
    std::uniform_real_distribution<double> material(-150.0, 150.0);
    std::uniform_real_distribution<double> danger(20.0, 90.0);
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

    for (int n = 0; n < 200000; n++) {
        SafetyTrace linear {};
        for (auto& t : linear.material) {
            t = static_cast<int16_t>(count(rng));
        }

        /* the danger terms are only traced per king, not linearly */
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
        const float result = unit(rng) < meltune::sigmoid(1.0, E) ? 1.0f : 0.0f;
        const std::array<meltune::GroupTrace, 2> groups { meltune::GroupTrace { safety, signs[0], kingFlat[0] },
            meltune::GroupTrace { safety, signs[1], kingFlat[1] } };
        data.add({ .result = result, .mgFactor = static_cast<float>(phase), .egFactor = static_cast<float>(1.0 - phase), .staticEval = static_cast<float>(E) },
            flat, groups);
    }

    const auto path = (std::filesystem::temp_directory_path() / "meltune-selftest-groups.mlt").string();
    data.save(path);
    auto loaded = meltune::Dataset::load(path);
    std::filesystem::remove(path);
    check(loaded.size() == data.size() && loaded.instances.size() == data.instances.size()
            && loaded.groupCoefficients.size() == data.groupCoefficients.size(),
        "group file round trip");
    check(loaded.layout.groups.size() == 1 && loaded.layout.groups[0].name == "king safety"
            && loaded.layout.groups[0].mg.power == 2 && loaded.layout.groups[0].mg.high == 4000.0,
        "group file round trip keeps the transforms");

    const auto traceCheck = meltune::checkTraces(loaded);
    check(traceCheck.maxDeviation < 0.01, "group evaluation reproduces the static evaluation");

    /* numerical gradient check of the derivatives */
    {
        const auto& params = loaded.layout.current;
        bool ok = true;
        for (size_t i = 0; i < 50; i++) {
            meltune::Parameters analytic(2 * P, 0.0);
            meltune::forEachDerivative(loaded, i, params, [&](uint16_t index, double dmg, double deg) {
                analytic[index] += dmg;
                analytic[P + index] += deg;
            });
            for (size_t j = 0; j < 2 * P; j++) {
                auto plus = params;
                auto minus = params;
                plus[j] += 1e-3;
                minus[j] -= 1e-3;
                const double numeric = (meltune::evaluate(loaded, i, plus) - meltune::evaluate(loaded, i, minus)) / 2e-3;
                ok &= std::abs(numeric - analytic[j]) < 1e-3 * std::max(1.0, std::abs(numeric));
            }
        }
        check(ok, "group derivatives match numerical derivatives");
    }

    /* start the danger values 40% too low */
    for (size_t i = 4; i < P; i++) {
        loaded.layout.current[i] *= 0.6;
        loaded.layout.current[P + i] *= 0.6;
    }

    meltune::Config config;
    config.epochs = 30;
    config.batchSize = 4096;
    config.K = 1.0;
    config.loss = meltune::Loss::Bce;
    config.optimizer.biasCorrection = true;
    config.schedule = { .type = meltune::ScheduleType::Cosine, .learningRate = 2.0 };
    config.checkpointInterval = 0;

    meltune::Observer silent;
    meltune::Tuner tuner(loaded, config);
    const auto result = tuner.run(silent);

    double maxError = 0.0;
    size_t withinErrorBars = 0;
    for (size_t i = 0; i < 2 * P; i++) {
        const double error = std::abs(result.params[i] - hidden[i]);
        maxError = std::max(maxError, error);
        withinErrorBars += error < 4.0 * result.statistics.standardError[i];
    }
    std::printf("       groups: max error %.2f, %zu/%zu within 4 se, val loss %.6f\n", maxError, withinErrorBars, 2 * P, result.validationLoss);
    for (size_t i = 4; i < P; i++) {
        std::printf("       %-10s mg %7.2f (hidden %7.2f, se %5.2f)  eg %7.2f (hidden %7.2f, se %5.2f)\n", layout.parameterName(i).c_str(),
            result.params[i], hidden[i], result.statistics.standardError[i], result.params[P + i], hidden[P + i], result.statistics.standardError[P + i]);
    }
    /* with binary results the eg inputs are only known to a few se - so check that the optimizer reaches
     * the optimum (a loss at least as low as with the hidden values) and that the errors fit the se */
    const auto targets = meltune::computeTargets(loaded, 1.0, 1.0);
    const double tunedLoss = meltune::averageLoss(loaded, targets, result.params, 1.0, meltune::Loss::Bce);
    const double hiddenLoss = meltune::averageLoss(loaded, targets, hidden, 1.0, meltune::Loss::Bce);
    std::printf("       loss: tuned %.6f, hidden values %.6f\n", tunedLoss, hiddenLoss);
    check(tunedLoss <= hiddenLoss + 1e-5, "tuning reaches the optimum of the group model");
    check(withinErrorBars >= 2 * P - 2, "standard errors of group inputs are realistic");
}

/*
 * eg += sign(eg) * max(c, -|eg|) with c = pawns * a + flanks * b + offset (eg values only, like Meltdown)
 * the complexity terms start from 0 and must be found, including positions where c clamps the eg to 0
 */
void complexityTest()
{
    constexpr auto infos = MELTUNE_TERM_INFOS(COMPLEXITY_TERMS);
    auto layout = meltune::Layout::fromInfos(infos);
    const size_t P = layout.parameters();
    layout.complexity.eg.enabled = true;

    std::vector<double> hidden(2 * P, 0.0);
    std::mt19937_64 rng { 11 };
    std::uniform_real_distribution<double> material(-150.0, 150.0);
    for (size_t i = 0; i < 4; i++) {
        hidden[i] = material(rng);
        hidden[P + i] = material(rng);
    }
    hidden[P + 4] = 9.0; /* per pawn */
    hidden[P + 5] = 45.0; /* pawns on both flanks */
    hidden[P + 6] = -120.0; /* offset */
    layout.current = hidden;

    meltune::Dataset data(layout);
    std::uniform_int_distribution<int> count(-2, 2);
    std::uniform_int_distribution<int> pawns(0, 16);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    size_t clamped = 0;

    for (int n = 0; n < 200000; n++) {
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
        clamped += c <= -std::abs(eg);
        eg = layout.complexity.eg(eg, c);

        const double E = phase * mg + (1.0 - phase) * eg;
        const float result = unit(rng) < meltune::sigmoid(1.0, E) ? 1.0f : 0.0f;
        data.add({ .result = result, .mgFactor = static_cast<float>(phase), .egFactor = static_cast<float>(1.0 - phase), .staticEval = static_cast<float>(E) },
            flat, {}, complexityFlat);
    }
    std::printf("       complexity clamps the eg score to 0 in %.1f%% of the positions\n", 100.0 * clamped / data.size());

    const auto path = (std::filesystem::temp_directory_path() / "meltune-selftest-complexity.mlt").string();
    data.save(path);
    auto loaded = meltune::Dataset::load(path);
    std::filesystem::remove(path);
    check(loaded.size() == data.size() && loaded.complexityCoefficients.size() == data.complexityCoefficients.size()
            && loaded.layout.complexity.eg.enabled && !loaded.layout.complexity.mg.enabled,
        "complexity file round trip");

    const auto traceCheck = meltune::checkTraces(loaded);
    check(traceCheck.maxDeviation < 0.01, "complexity evaluation reproduces the static evaluation");

    {
        const auto& params = loaded.layout.current;
        bool ok = true;
        for (size_t i = 0; i < 200; i++) {
            meltune::Parameters analytic(2 * P, 0.0);
            meltune::forEachDerivative(loaded, i, params, [&](uint16_t index, double dmg, double deg) {
                analytic[index] += dmg;
                analytic[P + index] += deg;
            });
            for (size_t j = 0; j < 2 * P; j++) {
                auto plus = params;
                auto minus = params;
                plus[j] += 1e-4;
                minus[j] -= 1e-4;
                const double numeric = (meltune::evaluate(loaded, i, plus) - meltune::evaluate(loaded, i, minus)) / 2e-4;
                ok &= std::abs(numeric - analytic[j]) < 1e-3 * std::max(1.0, std::abs(numeric));
            }
        }
        check(ok, "complexity derivatives match numerical derivatives");
    }

    meltune::Config config;
    config.epochs = 30;
    config.batchSize = 4096;
    config.K = 1.0;
    config.loss = meltune::Loss::Bce;
    config.optimizer.biasCorrection = true;
    config.schedule = { .type = meltune::ScheduleType::Cosine, .learningRate = 2.0 };
    config.checkpointInterval = 0;

    meltune::Observer silent;
    meltune::Tuner tuner(loaded, config);
    const auto result = tuner.run(silent);

    const auto targets = meltune::computeTargets(loaded, 1.0, 1.0);
    const double tunedLoss = meltune::averageLoss(loaded, targets, result.params, 1.0, meltune::Loss::Bce);
    const double hiddenLoss = meltune::averageLoss(loaded, targets, hidden, 1.0, meltune::Loss::Bce);
    size_t withinErrorBars = 0;
    for (size_t i = P + 4; i < 2 * P; i++) {
        const double error = std::abs(result.params[i] - hidden[i]);
        withinErrorBars += std::isfinite(result.statistics.standardError[i]) && error < 4.0 * result.statistics.standardError[i];
        std::printf("       %-18s eg %8.2f (hidden %8.2f, se %5.2f)\n", layout.parameterName(i - P).c_str(), result.params[i], hidden[i],
            result.statistics.standardError[i]);
    }
    std::printf("       loss: tuned %.6f, hidden values %.6f\n", tunedLoss, hiddenLoss);
    check(tunedLoss <= hiddenLoss + 1e-5, "tuning reaches the optimum of the complexity model");
    check(withinErrorBars == 3, "tuning recovers the hidden complexity terms");
}

}

int main()
{
    constexpr auto infos = MELTUNE_TERM_INFOS(SELFTEST_TERMS);
    auto layout = meltune::Layout::fromInfos(infos);
    const size_t P = layout.parameters();
    check(P == 12, "layout has 12 parameters");
    check(layout.parameterName(5) == "bonus[1]", "parameter names");

    /* hidden "engine" values */
    std::vector<double> hidden(2 * P);
    std::mt19937_64 rng { 42 };
    std::uniform_real_distribution<double> value(-150.0, 150.0);
    for (auto& v : hidden) {
        v = value(rng);
    }
    layout.current = hidden;

    meltune::Dataset data(layout);
    std::uniform_int_distribution<int> count(-2, 2);
    std::uniform_real_distribution<double> unit(0.0, 1.0);

    for (int n = 0; n < 200000; n++) {
        SelftestTrace trace {};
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
        const float result = unit(rng) < meltune::sigmoid(1.0, E) ? 1.0f : 0.0f;
        data.add({ .result = result, .mgFactor = static_cast<float>(phase), .egFactor = static_cast<float>(1.0 - phase), .staticEval = static_cast<float>(E) }, flat);
    }

    /* file round trip */
    const auto path = (std::filesystem::temp_directory_path() / "meltune-selftest.mlt").string();
    data.save(path);
    auto loaded = meltune::Dataset::load(path);
    std::filesystem::remove(path);
    check(loaded.size() == data.size() && loaded.coefficients.size() == data.coefficients.size(), "file round trip");
    check(loaded.layout.tables[1].name == "bonus" && loaded.layout.current == hidden, "file round trip keeps the layout");

    const auto traceCheck = meltune::checkTraces(loaded);
    check(traceCheck.maxDeviation < 0.01, "linear evaluation reproduces the static evaluation");

    const double K = meltune::fitK(loaded, meltune::Loss::Bce);
    std::printf("       fitted K: %.3f\n", K);
    check(std::abs(K - 1.0) < 0.1, "K fit finds the K the data was generated with");

    struct Variant {
        const char* name;
        meltune::OptimizerType type;
        bool biasCorrection;
    };

    for (const auto& variant : { Variant { "adam", meltune::OptimizerType::Adam, false },
             Variant { "adam (bias corrected)", meltune::OptimizerType::Adam, true },
             Variant { "nadam (bias corrected)", meltune::OptimizerType::NAdam, true } }) {
        meltune::Config config;
        config.epochs = 20;
        config.batchSize = 4096;
        config.K = 1.0;
        config.loss = meltune::Loss::Bce;
        config.optimizer.type = variant.type;
        config.optimizer.biasCorrection = variant.biasCorrection;
        config.schedule = { .type = meltune::ScheduleType::Cosine, .learningRate = 2.0 };
        config.checkpointInterval = 0;

        meltune::Observer silent;
        meltune::Tuner tuner(loaded, config);
        const auto result = tuner.run(silent);

        double maxError = 0.0;
        size_t withinErrorBars = 0;
        for (size_t i = 0; i < 2 * P; i++) {
            const double error = std::abs(result.params[i] - hidden[i]);
            maxError = std::max(maxError, error);
            withinErrorBars += error < 3.0 * result.statistics.standardError[i];
        }

        std::printf("       %s: max error %.2f, %zu/%zu within 3 se, val loss %.6f\n",
            variant.name, maxError, withinErrorBars, 2 * P, result.validationLoss);
        check(maxError < 15.0, "tuning recovers the hidden values");
        check(withinErrorBars >= 2 * P - 2, "standard errors are realistic");
    }

    /* auto stop: decides the number of epochs itself and still recovers the values */
    {
        meltune::Config config;
        config.autoStop.enabled = true;
        config.batchSize = 4096;
        config.K = 1.0;
        config.loss = meltune::Loss::Bce;
        config.optimizer.biasCorrection = true;
        config.schedule.learningRate = 2.0;
        config.checkpointInterval = 0;

        meltune::Observer silent;
        meltune::Tuner tuner(loaded, config);
        const auto result = tuner.run(silent);

        double maxError = 0.0;
        for (size_t i = 0; i < 2 * P; i++) {
            maxError = std::max(maxError, std::abs(result.params[i] - hidden[i]));
        }
        std::printf("       auto stop: best epoch %zu, max error %.2f, val loss %.6f\n", result.epoch, maxError, result.validationLoss);
        check(result.epoch < config.autoStop.maxEpochs, "auto stop stops by itself");
        check(maxError < 15.0, "auto stop recovers the hidden values");
    }

    groupTest();
    complexityTest();

    return failures == 0 ? 0 : 1;
}
