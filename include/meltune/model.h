#pragma once

/*
 * meltune - the linear model
 *
 * the evaluation of a position is reproduced as
 *
 *   E = mgFactor * sum(w * mg[i]) + egFactor * sum(w * eg[i]) + offset
 *
 * and mapped to an expected result with S = sigmoid(K * E / 400).
 *
 * the target of a position is a blend of the game result and the search score (if the data has one):
 *
 *   target = lambda * result + (1 - lambda) * sigmoid(K * score / 400)
 *
 * two losses are supported:
 *   mse: (target - S)^2                                  - the classic texel tuning loss
 *   bce: -(target * log(S) + (1 - target) * log(1 - S))  - cross entropy, steeper gradients far from the target
 */

#include "meltune/dataset.h"
#include "meltune/parallel.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace meltune {

enum class Loss : uint8_t {
    Mse,
    Bce,
};

using Parameters = std::vector<double>; /* mg[0..P) followed by eg[0..P) */

inline double sigmoid(double K, double E)
{
    return 1.0 / (1.0 + std::exp(-K * E / 400.0));
}

/* the inputs of one group instance: x_mg and x_eg */
inline std::pair<double, double> groupInputs(const Dataset& data, const GroupInstance& instance, const Parameters& params)
{
    const size_t P = data.parameters();
    double mg = 0.0;
    double eg = 0.0;
    for (const auto& c : data.coefficientsOf(instance)) {
        mg += c.weight * params[c.index];
        eg += c.weight * params[P + c.index];
    }
    return { mg, eg };
}

/* the mg and eg scores of position i before complexity and the phase factors: linear terms + groups */
inline std::pair<double, double> phaseScores(const Dataset& data, size_t i, const Parameters& params)
{
    const size_t P = data.parameters();
    double mg = 0.0;
    double eg = 0.0;

    for (const auto& c : data.coefficientsOf(i)) {
        mg += c.weight * params[c.index];
        eg += c.weight * params[P + c.index];
    }

    for (const auto& instance : data.instancesOf(i)) {
        const auto& group = data.layout.groups[instance.group];
        const auto [xmg, xeg] = groupInputs(data, instance, params);
        mg += instance.sign * group.mg(xmg);
        eg += instance.sign * group.eg(xeg);
    }

    return { mg, eg };
}

/* the complexity sums of position i: c_mg and c_eg */
inline std::pair<double, double> complexityInputs(const Dataset& data, size_t i, const Parameters& params)
{
    const size_t P = data.parameters();
    double mg = 0.0;
    double eg = 0.0;
    for (const auto& c : data.complexityOf(i)) {
        mg += c.weight * params[c.index];
        eg += c.weight * params[P + c.index];
    }
    return { mg, eg };
}

/* the evaluation the tuner models: linear terms + non linear groups + complexity (see dataset.h) */
inline double evaluate(const Dataset& data, size_t i, const Parameters& params)
{
    auto [mg, eg] = phaseScores(data, i, params);

    if (data.hasComplexity()) {
        const auto [cmg, ceg] = complexityInputs(data, i, params);
        mg = data.layout.complexity.mg(mg, cmg);
        eg = data.layout.complexity.eg(eg, ceg);
    }

    return mg * data.mgFactor[i] + eg * data.egFactor[i] + data.offset[i];
}

/* kept for engines that use the old name - the evaluation is only linear without groups and complexity */
inline double linearEvaluation(const Dataset& data, size_t i, const Parameters& params)
{
    return evaluate(data, i, params);
}

/*
 * calls fn(index, dmg, deg) for every parameter that position i depends on, with the derivative of
 * the evaluation with respect to the mg and eg value of that parameter. an index can be passed more
 * than once (eg. a linear term that is also a group input) - the derivatives add up.
 */
template<typename Fn>
inline void forEachDerivative(const Dataset& data, size_t i, const Parameters& params, Fn&& fn)
{
    double mgFactor = data.mgFactor[i];
    double egFactor = data.egFactor[i];

    if (data.hasComplexity()) {
        const auto [smg, seg] = phaseScores(data, i, params);
        const auto [cmg, ceg] = complexityInputs(data, i, params);
        const auto [dsMg, dcMg] = data.layout.complexity.mg.derivatives(smg, cmg);
        const auto [dsEg, dcEg] = data.layout.complexity.eg.derivatives(seg, ceg);

        if (dcMg != 0.0 || dcEg != 0.0) {
            for (const auto& c : data.complexityOf(i)) {
                fn(c.index, mgFactor * dcMg * c.weight, egFactor * dcEg * c.weight);
            }
        }

        /* the rest of the score goes through the complexity: d(adjusted)/ds */
        mgFactor *= dsMg;
        egFactor *= dsEg;
    }

    for (const auto& c : data.coefficientsOf(i)) {
        fn(c.index, mgFactor * c.weight, egFactor * c.weight);
    }

    for (const auto& instance : data.instancesOf(i)) {
        const auto& group = data.layout.groups[instance.group];
        const auto [xmg, xeg] = groupInputs(data, instance, params);
        const double mgBase = mgFactor * instance.sign * group.mg.derivative(xmg);
        const double egBase = egFactor * instance.sign * group.eg.derivative(xeg);
        if (mgBase == 0.0 && egBase == 0.0) {
            continue;
        }
        for (const auto& c : data.coefficientsOf(instance)) {
            fn(c.index, mgBase * c.weight, egBase * c.weight);
        }
    }
}

inline double lossOf(Loss loss, double target, double S)
{
    if (loss == Loss::Mse) {
        return (target - S) * (target - S);
    }

    constexpr double eps = 1e-12;
    return -(target * std::log(std::max(S, eps)) + (1.0 - target) * std::log(std::max(1.0 - S, eps)));
}

/* d(loss) / dE */
inline double lossDerivative(Loss loss, double K, double target, double S)
{
    if (loss == Loss::Mse) {
        return -2.0 * (target - S) * S * (1.0 - S) * K / 400.0;
    }

    return (S - target) * K / 400.0;
}

/* the targets depend on K (when blending with scores), so they're computed once K is known */
inline std::vector<float> computeTargets(const Dataset& data, double K, double lambda)
{
    std::vector<float> targets(data.size());
    const bool blend = lambda < 1.0 && data.hasScores();

    for (size_t i = 0; i < data.size(); i++) {
        double target = data.result[i];
        if (blend && !std::isnan(data.score[i])) {
            target = lambda * data.result[i] + (1.0 - lambda) * sigmoid(K, data.score[i]);
        }

        targets[i] = static_cast<float>(target);
    }

    return targets;
}

/* the average loss of the given parameters over the whole data set */
inline double averageLoss(const Dataset& data, std::span<const float> targets, const Parameters& params, double K, Loss loss)
{
    const double total = parallelSum(0, data.size(), [&](size_t i) {
        return lossOf(loss, targets[i], sigmoid(K, evaluate(data, i, params)));
    });

    return data.size() == 0 ? 0.0 : total / static_cast<double>(data.size());
}

/* the loss of every position - for paired comparisons of two parameter sets (see compareLosses) */
inline void positionLosses(const Dataset& data, std::span<const float> targets, const Parameters& params, double K, Loss loss,
    std::vector<double>& out)
{
    out.resize(data.size());
    forEachChunk(0, data.size(), [&](size_t, size_t first, size_t last) {
        for (size_t i = first; i < last; i++) {
            out[i] = lossOf(loss, targets[i], sigmoid(K, evaluate(data, i, params)));
        }
    });
}

/*
 * paired comparison of two parameter sets on the same positions: the mean loss difference a - b
 * and its standard error. a z below -2 means a is better than b with ~98% confidence - unlike two
 * average losses, the paired difference cancels out how hard the individual positions are.
 */
struct LossComparison {
    double mean = 0.0;
    double standardError = 0.0;

    double z() const
    {
        if (standardError > 0.0) {
            return mean / standardError;
        }
        /* the same difference on every position: certain, unless there is no difference */
        return mean < 0.0 ? -std::numeric_limits<double>::infinity() : (mean > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
    }
};

inline LossComparison compareLosses(std::span<const double> a, std::span<const double> b)
{
    const size_t n = std::min(a.size(), b.size());
    if (n < 2) {
        return {};
    }

    double sum = 0.0;
    double sumSquares = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double d = a[i] - b[i];
        sum += d;
        sumSquares += d * d;
    }

    const double mean = sum / static_cast<double>(n);
    const double variance = std::max(0.0, (sumSquares - sum * mean) / static_cast<double>(n - 1));
    return { mean, std::sqrt(variance / static_cast<double>(n)) };
}

/* the average loss of the engine's own static evaluation */
inline double staticEvalLoss(const Dataset& data, std::span<const float> targets, double K, Loss loss)
{
    const double total = parallelSum(0, data.size(), [&](size_t i) {
        return lossOf(loss, targets[i], sigmoid(K, data.staticEval[i]));
    });

    return data.size() == 0 ? 0.0 : total / static_cast<double>(data.size());
}

/*
 * the K that best maps the engine's static evaluation to the game results
 * the loss is unimodal in K, so a golden section search converges quickly and precisely
 */
inline double fitK(const Dataset& data, Loss loss, double low = 0.01, double high = 20.0)
{
    const auto results = computeTargets(data, 1.0, 1.0);
    const auto f = [&](double K) { return staticEvalLoss(data, results, K, loss); };

    const double phi = (std::sqrt(5.0) - 1.0) / 2.0;
    double a = low;
    double b = high;
    double c = b - phi * (b - a);
    double d = a + phi * (b - a);
    double fc = f(c);
    double fd = f(d);

    while (b - a > 1e-5) {
        if (fc < fd) {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = f(d);
        }
    }

    return (a + b) / 2.0;
}

/* computes the average gradient of the loss over a range of positions
 * keeps per thread buffers, so no allocations happen while tuning */
class GradientComputer {
public:
    explicit GradientComputer(size_t parameters)
        : m_size(2 * parameters)
        , m_local(threadCount(), Parameters(2 * parameters))
        , m_losses(threadCount())
    {
    }

    /* returns the summed loss of the range (computed with the parameters before the step) */
    double compute(const Dataset& data, std::span<const float> targets, size_t first, size_t last,
        const Parameters& params, double K, Loss loss, Parameters& gradient)
    {
        std::fill(m_losses.begin(), m_losses.end(), Loss64 {});

        forEachChunk(first, last, [&](size_t thread, size_t chunkFirst, size_t chunkLast) {
            m_losses[thread] = { accumulate(data, targets, chunkFirst, chunkLast, params, K, loss, m_local[thread].data()), true };
        });

        const double scale = 1.0 / static_cast<double>(last - first);
        std::fill(gradient.begin(), gradient.end(), 0.0);
        double totalLoss = 0.0;
        for (size_t t = 0; t < m_local.size(); t++) {
            /* a thread without positions (tiny batch) leaves its buffer untouched */
            if (m_losses[t].touched) {
                for (size_t i = 0; i < m_size; i++) {
                    gradient[i] += m_local[t][i] * scale;
                }
            }
            totalLoss += m_losses[t].value;
        }

        return totalLoss;
    }

private:
    /* gradient of [first, last) into out (2 * P values) - returns the summed loss */
    static double accumulate(const Dataset& data, std::span<const float> targets, size_t first, size_t last,
        const Parameters& params, const double K, const Loss loss, double* __restrict out)
    {
        const size_t P = data.parameters();
        std::fill(out, out + 2 * P, 0.0);

        double total = 0.0;
        for (size_t i = first; i < last; i++) {
            const double S = sigmoid(K, evaluate(data, i, params));
            const double dE = lossDerivative(loss, K, targets[i], S);
            total += lossOf(loss, targets[i], S);

            if (!data.hasGroups() && !data.hasComplexity()) {
                /* fast path - the plain linear model */
                const double mgBase = dE * data.mgFactor[i];
                const double egBase = dE * data.egFactor[i];
                for (const auto& c : data.coefficientsOf(i)) {
                    out[c.index] += mgBase * c.weight;
                    out[P + c.index] += egBase * c.weight;
                }
                continue;
            }

            forEachDerivative(data, i, params, [&](uint16_t index, double dmg, double deg) {
                out[index] += dE * dmg;
                out[P + index] += dE * deg;
            });
        }

        return total;
    }

    struct alignas(64) Loss64 {
        double value = 0.0;
        bool touched = false;
    };

    size_t m_size;
    std::vector<Parameters> m_local;
    std::vector<Loss64> m_losses;
};

/* how often each parameter is used - parameters that are hardly ever used can't be tuned reliably */
inline std::vector<uint64_t> computeCoverage(const Dataset& data)
{
    std::vector<uint64_t> coverage(data.parameters(), 0);
    for (const auto& c : data.coefficients) {
        coverage[c.index]++;
    }
    for (const auto& c : data.groupCoefficients) {
        coverage[c.index]++;
    }
    for (const auto& c : data.complexityCoefficients) {
        coverage[c.index]++;
    }

    return coverage;
}

/* deviation between the linear evaluation with the engine's current values and its static evaluation
 * a large deviation means that a term isn't traced correctly or the factors are wrong */
struct TraceCheck {
    double averageDeviation;
    double maxDeviation;
    size_t worstPosition;
};

inline TraceCheck checkTraces(const Dataset& data)
{
    double total = 0.0;
    double worst = 0.0;
    size_t worstIndex = 0;

    for (size_t i = 0; i < data.size(); i++) {
        const double deviation = std::abs(evaluate(data, i, data.layout.current) - data.staticEval[i]);
        total += deviation;
        if (deviation > worst) {
            worst = deviation;
            worstIndex = i;
        }
    }

    return { data.size() == 0 ? 0.0 : total / static_cast<double>(data.size()), worst, worstIndex };
}

/*
 * approximate standard error of each parameter (gauss-newton / least squares):
 *
 *   se_i = sqrt(residual variance / sum_j (dS_j / dtheta_i)^2)
 *
 * this ignores correlations between parameters (eg. piece values vs psqt), so it underestimates the
 * uncertainty of strongly correlated parameters - but it's a good indicator of which parameters the
 * data hardly constrains. |value| / se < 2 means the value is mostly noise.
 */
inline Parameters standardErrors(const Dataset& data, std::span<const float> targets, const Parameters& params, double K)
{
    const size_t P = data.parameters();
    std::vector<Parameters> local(threadCount(), Parameters(2 * P));
    std::vector<double> residuals(threadCount(), 0.0);

    forEachChunk(0, data.size(), [&](size_t thread, size_t first, size_t last) {
        auto& curvature = local[thread];
        double chunkResidual = 0.0;

        for (size_t i = first; i < last; i++) {
            const double S = sigmoid(K, evaluate(data, i, params));
            chunkResidual += (targets[i] - S) * (targets[i] - S);

            const double dS = K / 400.0 * S * (1.0 - S);
            forEachDerivative(data, i, params, [&](uint16_t index, double dmg, double deg) {
                curvature[index] += (dS * dmg) * (dS * dmg);
                curvature[P + index] += (dS * deg) * (dS * deg);
            });
        }

        residuals[thread] = chunkResidual;
    });

    double residual = 0.0;
    for (const double r : residuals) {
        residual += r;
    }

    const double variance = residual / static_cast<double>(std::max<size_t>(data.size(), 1));

    Parameters se(2 * P, 0.0);
    for (size_t i = 0; i < 2 * P; i++) {
        double curvature = 0.0;
        for (const auto& l : local) {
            curvature += l[i];
        }

        se[i] = curvature > 0.0 ? std::sqrt(variance / curvature) : std::numeric_limits<double>::infinity();
    }

    return se;
}

}
