#pragma once

/*
 * meltune - writing the results
 *
 *   writeJson:   all tables with tuned values, standard errors, coverage and the engine's current values
 *   writeReport: a human readable per table summary - which tables moved, which are poorly constrained
 *   writeDatasetInfo: a summary of a data set - results, coverage, trace check and fitted K
 *
 * engines write their source file (eg. a C++ header) with meltune/header.h
 */

#include "meltune/tuner.h"

#include <cmath>
#include <cstdio>
#include <format>
#include <string>

namespace meltune {

inline void writeJson(const std::string& path, const Layout& layout, const Result& result)
{
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) {
        return;
    }

    const size_t P = layout.parameters();
    const auto& se = result.statistics.standardError;
    const auto& coverage = result.statistics.coverage;

    const auto list = [&](auto&& value, const Table& t) {
        std::string out = "[";
        for (uint32_t i = 0; i < t.size; i++) {
            out += (i ? ", " : "") + value(t.offset + i);
        }
        return out + "]";
    };

    std::fprintf(f, "{\n  \"epoch\": %zu,\n  \"K\": %.6f,\n  \"train_loss\": %.10f,\n  \"validation_loss\": %.10f,\n  \"validation_loss_rounded\": %.10f,\n  \"validation_mse\": %.10f,\n  \"tables\": {\n",
        result.epoch, result.K, result.trainLoss, result.validationLoss, result.roundedValidationLoss, result.validationMse);

    for (size_t t = 0; t < layout.tables.size(); t++) {
        const auto& table = layout.tables[t];
        const auto value = [&](size_t offset) { return [&, offset](size_t i) { return std::format("{:.0f}", result.params[offset + i]); }; };
        const auto error = [&](size_t offset) { return [&, offset](size_t i) { return se.empty() ? std::string("null") : std::format("{:.2f}", std::min(se[offset + i], 1e9)); }; };
        const auto current = [&](size_t offset) { return [&, offset](size_t i) { return std::format("{:.0f}", layout.current[offset + i]); }; };

        std::fprintf(f, "    \"%s\": {\n", table.name.c_str());
        std::fprintf(f, "      \"mg\": %s,\n", list(value(0), table).c_str());
        std::fprintf(f, "      \"eg\": %s,\n", list(value(P), table).c_str());
        std::fprintf(f, "      \"mg_se\": %s,\n", list(error(0), table).c_str());
        std::fprintf(f, "      \"eg_se\": %s,\n", list(error(P), table).c_str());
        std::fprintf(f, "      \"coverage\": %s,\n", list([&](size_t i) { return coverage.empty() ? std::string("0") : std::to_string(coverage[i]); }, table).c_str());
        std::fprintf(f, "      \"current_mg\": %s,\n", list(current(0), table).c_str());
        std::fprintf(f, "      \"current_eg\": %s\n", list(current(P), table).c_str());
        std::fprintf(f, "    }%s\n", t + 1 < layout.tables.size() ? "," : "");
    }

    std::fprintf(f, "  }\n}\n");
    std::fclose(f);
}

/* per table: how far the tuned values are from the engine's current ones, how well they're
 * determined (median t = |value| / se) and how often the table is used */
inline void writeReport(std::FILE* f, const Layout& layout, const Result& result)
{
    const size_t P = layout.parameters();
    const auto& se = result.statistics.standardError;
    const auto& coverage = result.statistics.coverage;

    std::fprintf(f, "\n%-28s %6s %10s %10s %10s %8s %12s\n", "table", "size", "avg |Δ|", "max |Δ|", "median t", "weak", "avg used");

    for (const auto& table : layout.tables) {
        double sumDelta = 0.0;
        double maxDelta = 0.0;
        size_t weak = 0;
        double used = 0.0;
        std::vector<double> ts;

        for (uint32_t k = 0; k < table.size; k++) {
            const size_t i = table.offset + k;
            used += coverage.empty() ? 0.0 : static_cast<double>(coverage[i]);

            for (const size_t idx : { i, P + i }) {
                const double delta = std::abs(std::round(result.params[idx]) - layout.current[idx]);
                sumDelta += delta;
                maxDelta = std::max(maxDelta, delta);

                if (!se.empty() && std::isfinite(se[idx]) && se[idx] > 0.0) {
                    const double t = std::abs(result.params[idx]) / se[idx];
                    ts.push_back(t);
                    weak += t < 2.0;
                }
            }
        }

        double median = 0.0;
        if (!ts.empty()) {
            std::nth_element(ts.begin(), ts.begin() + static_cast<long>(ts.size() / 2), ts.end());
            median = ts[ts.size() / 2];
        }

        std::fprintf(f, "%-28s %6u %10.1f %10.0f %10.1f %8zu %12s\n", table.name.c_str(), table.size,
            sumDelta / (2.0 * table.size), maxDelta, median, weak,
            std::format("{:.0f}", used / table.size).c_str());
    }

    std::fprintf(f, "\nΔ: tuned (rounded) vs the engine's current values | t: |value| / standard error, weak: t < 2 (mg + eg)\n");
}

/* a summary of a data set: results, groups, complexity, the trace check, fitted K and per table coverage */
inline void writeDatasetInfo(std::FILE* out, const Dataset& data)
{
    const auto check = checkTraces(data);
    const auto coverage = computeCoverage(data);

    size_t wins = 0, draws = 0, losses = 0, scored = 0;
    for (size_t i = 0; i < data.size(); i++) {
        wins += data.result[i] > 0.75f;
        draws += data.result[i] > 0.25f && data.result[i] < 0.75f;
        losses += data.result[i] < 0.25f;
        scored += !std::isnan(data.score[i]);
    }

    size_t unused = 0;
    for (const auto c : coverage) {
        unused += c == 0;
    }

    const double n = static_cast<double>(std::max<size_t>(data.size(), 1));
    std::fprintf(out, "positions:     %zu (%zu with a score)\n", data.size(), scored);
    std::fprintf(out, "results:       %.1f%% white wins | %.1f%% draws | %.1f%% black wins\n", 100.0 * wins / n, 100.0 * draws / n, 100.0 * losses / n);
    std::fprintf(out, "parameters:    %zu in %zu tables (%zu never used)\n", data.parameters(), data.layout.tables.size(), unused);
    std::fprintf(out, "coefficients:  %.1f per position\n", static_cast<double>(data.coefficients.size()) / n);
    if (!data.layout.groups.empty()) {
        std::fprintf(out, "groups:        %.2f instances per position\n", static_cast<double>(data.instances.size()) / n);
        const auto describe = [](const Transform& t) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "%g * clamp(x, %g, %g)^%d / %g", t.scale, t.low, t.high, t.power, t.divisor);
            return std::string(buf);
        };
        for (const auto& group : data.layout.groups) {
            std::fprintf(out, "  %-20s mg: %s\n  %-20s eg: %s\n", group.name.c_str(), describe(group.mg).c_str(), "", describe(group.eg).c_str());
        }
    }
    if (data.hasComplexity()) {
        const auto describe = [out](const char* phase, const ComplexityPhase& c) {
            if (c.enabled) {
                std::fprintf(out, "  %s: s += sign(s) * clamp(c, -|s|, %g)\n", phase, c.high);
            }
        };
        std::fprintf(out, "complexity:    %.1f coefficients per position\n", static_cast<double>(data.complexityCoefficients.size()) / n);
        describe("mg", data.layout.complexity.mg);
        describe("eg", data.layout.complexity.eg);
    }
    std::fprintf(out, "trace check:   avg deviation %.3f | max %.3f (position %zu)\n", check.averageDeviation, check.maxDeviation, check.worstPosition);

    for (const auto loss : { Loss::Mse, Loss::Bce }) {
        const double K = fitK(data, loss);
        const auto targets = computeTargets(data, K, 1.0);
        std::fprintf(out, "fitted K (%s): %.4f (loss %.8f)\n", toString(loss).data(), K, staticEvalLoss(data, targets, K, loss));
    }

    std::fprintf(out, "\n%-28s %6s %14s %10s\n", "table", "size", "avg used", "unused");
    for (const auto& table : data.layout.tables) {
        double used = 0.0;
        size_t never = 0;
        for (uint32_t k = 0; k < table.size; k++) {
            used += static_cast<double>(coverage[table.offset + k]);
            never += coverage[table.offset + k] == 0;
        }
        std::fprintf(out, "%-28s %6u %14.0f %10zu\n", table.name.c_str(), table.size, used / table.size, never);
    }

}


}
