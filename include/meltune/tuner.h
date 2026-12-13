#pragma once

/*
 * meltune - the tuning loop
 *
 *   meltune::Dataset data = meltune::Dataset::load("traces.mlt");
 *   meltune::Config config;            // defaults are sensible - see the members
 *   meltune::Tuner tuner(std::move(data), config);
 *   meltune::Dashboard dashboard;      // or any other meltune::Observer
 *   const meltune::Result result = tuner.run(dashboard);
 *
 * the data is shuffled once (fixed seed), a part is split off for validation and the rest is
 * trained on with mini-batches. the parameters with the best validation loss are returned.
 *
 * with Config::autoStop the tuner decides when to stop instead of running a fixed number of epochs:
 *
 *   - each epoch, the loss of every validation position is compared with the last parameters that
 *     made progress (a paired test: mean difference / its standard error = z)
 *   - no progress (z > -threshold) for `patience` epochs: the learning rate is cut
 *     by the schedule's drop rate. after `maxDrops` cuts without improvement the tune has converged.
 *   - overfitting: the validation loss is significantly worse (z > overfitThreshold) than the best one while the training
 *     loss is lower than at the best epoch, for `patience` epochs - the tune stops.
 *
 * either way the best validation parameters are returned.
 */

#include "meltune/model.h"
#include "meltune/optimizer.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <format>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace meltune {

/* --epochs auto: the tuner decides when to stop (see the top of this file) */
struct AutoStopConfig {
    bool enabled = false;
    double threshold = 1.0; /* z of the paired validation loss difference that counts as progress */
    double overfitThreshold = 2.0; /* z by which the validation loss must be worse than the best to count as overfitting */
    size_t patience = 5; /* epochs without progress before the lr is cut (and epochs of overfitting before stopping) */
    size_t maxDrops = 3; /* lr cuts before the tune counts as converged */
    size_t maxEpochs = 1000; /* hard limit */
};

enum class Init : uint8_t {
    Zero, /* start from scratch - avoids getting stuck around the engine's current values
           * (group inputs still start from their current values: a quadratic term has no gradient at 0) */
    Current, /* start from the engine's current values - fine tuning */
};

struct Config {
    size_t epochs = 100;
    size_t batchSize = 16384; /* 0 = full batch */
    OptimizerConfig optimizer {};
    ScheduleConfig schedule {};
    Loss loss = Loss::Mse;
    Init init = Init::Zero;

    std::optional<double> K {}; /* fixed K - when empty, the K fitted to the engine's static eval is used */
    double lambda = 1.0; /* weight of the game result vs. the search score in the target */

    double validationFraction = 0.1;
    uint64_t seed = 0x6d656c74646f776e;
    int threads = 0; /* 0 = all available */

    size_t patience = 0; /* stop when the validation loss hasn't improved for this many epochs (0 = never) */
    AutoStopConfig autoStop {};

    /* values that keep the engine's current value: "table", "table.mg", "table[3]", "table[3].eg" */
    std::vector<std::string> freeze {};
    size_t checkpointInterval = 10; /* epochs between checkpoints (stats + onCheckpoint) */
};

/* per parameter statistics - all vectors hold 2 * P values (mg then eg) except coverage (P) */
struct Statistics {
    Parameters standardError;
    std::vector<uint64_t> coverage;
};

struct EpochReport {
    size_t epoch;
    double learningRate;
    double trainLoss; /* running loss over the epoch's batches */
    double validationLoss;
    double bestValidationLoss;
    size_t bestEpoch;
    double gradientNorm; /* of the last batch */
    double stepSize; /* average absolute parameter change during the epoch */
    double positionsPerSecond;
    std::chrono::duration<double> elapsed;
    std::chrono::duration<double> eta; /* 0 when unknown (auto stop) */

    /* auto stop only */
    double improvementZ = 0.0; /* paired z vs the last parameters that made progress - below -threshold is progress */
    size_t epochsWithoutProgress = 0;
    size_t learningRateDrops = 0;
};

struct BatchReport {
    size_t epoch;
    size_t batch;
    size_t batches;
    double learningRate;
    double runningLoss;
};

struct StartReport {
    const Config& config;
    const Layout& layout;
    size_t trainingPositions;
    size_t validationPositions;
    size_t batches;
    double K;
    double fittedK;
    double staticEvalLoss; /* the engine's own evaluation on the validation data */
    TraceCheck traceCheck;
    bool blendsScores;
};

struct Result {
    Parameters params; /* best validation loss */
    size_t epoch;
    double K;
    double trainLoss;
    double validationLoss;
    double roundedValidationLoss; /* with all parameters rounded to integers, as the engine uses them */
    double validationMse; /* mse against the game results - comparable between losses and lambdas */
    Statistics statistics;
};

/* receives the progress of the tuning - override what you need */
class Observer {
public:
    virtual ~Observer() = default;
    virtual void onStart(const StartReport&) { }
    virtual void onBatch(const BatchReport&) { }
    virtual void onEpoch(const EpochReport&, const Parameters&) { }
    virtual void onCheckpoint(const Result&) { }
    virtual void onFinish(const Result&) { }
    virtual void onMessage(const std::string&) { }
};

/* the parameter indices (0..2P) that the freeze patterns select - throws on unknown tables */
inline std::vector<size_t> frozenIndices(const Layout& layout, const std::vector<std::string>& patterns)
{
    const size_t P = layout.parameters();
    std::vector<size_t> out;

    for (const auto& pattern : patterns) {
        std::string_view rest = pattern;
        bool mg = true;
        bool eg = true;
        if (rest.ends_with(".mg")) {
            eg = false;
            rest.remove_suffix(3);
        } else if (rest.ends_with(".eg")) {
            mg = false;
            rest.remove_suffix(3);
        }

        std::optional<uint32_t> entry;
        if (const auto open = rest.find('['); open != std::string_view::npos && rest.ends_with(']')) {
            const auto number = rest.substr(open + 1, rest.size() - open - 2);
            uint32_t value = 0;
            const auto [ptr, ec] = std::from_chars(number.data(), number.data() + number.size(), value);
            if (ec != std::errc() || ptr != number.data() + number.size()) {
                throw std::invalid_argument("meltune: bad index in --freeze " + pattern);
            }
            entry = value;
            rest = rest.substr(0, open);
        }

        const auto table = std::find_if(layout.tables.begin(), layout.tables.end(), [&](const Table& t) { return t.name == rest; });
        if (table == layout.tables.end()) {
            throw std::invalid_argument("meltune: --freeze " + pattern + ": no table named " + std::string(rest));
        }
        if (entry && *entry >= table->size) {
            throw std::invalid_argument("meltune: --freeze " + pattern + ": the table has " + std::to_string(table->size) + " entries");
        }

        const uint32_t first = entry.value_or(0);
        const uint32_t last = entry ? first + 1 : table->size;
        for (uint32_t k = first; k < last; k++) {
            if (mg) {
                out.push_back(table->offset + k);
            }
            if (eg) {
                out.push_back(P + table->offset + k);
            }
        }
    }

    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

class Tuner {
public:
    Tuner(Dataset data, Config config)
        : m_config(config)
        , m_train(std::move(data))
    {
        setThreads(static_cast<size_t>(std::max(m_config.threads, 0)));
    }

    Result run(Observer& observer)
    {
        using namespace std::chrono;

        const auto& autoStop = m_config.autoStop;
        if (autoStop.enabled && m_config.validationFraction <= 0.0) {
            throw std::invalid_argument("meltune: --epochs auto needs a validation set");
        }
        const size_t maxEpochs = autoStop.enabled ? autoStop.maxEpochs : m_config.epochs;

        const size_t P = m_train.parameters();

        observer.onMessage("checking traces..");
        const TraceCheck traceCheck = checkTraces(m_train);

        observer.onMessage("fitting K..");
        const double fittedK = fitK(m_train, m_config.loss);
        const double K = m_config.K.value_or(fittedK);

        observer.onMessage("shuffling and splitting the data..");
        m_train.shuffle(m_config.seed);
        const size_t validationSize = static_cast<size_t>(static_cast<double>(m_train.size()) * m_config.validationFraction);
        m_validation = m_train.splitOff(m_train.size() - validationSize);

        const auto trainTargets = computeTargets(m_train, K, m_config.lambda);
        const auto validationTargets = computeTargets(m_validation, K, m_config.lambda);
        const auto coverage = computeCoverage(m_train);

        const size_t batchSize = m_config.batchSize == 0 ? m_train.size() : std::min(m_config.batchSize, m_train.size());
        std::vector<size_t> batchStarts;
        for (size_t start = 0; start < m_train.size(); start += batchSize) {
            batchStarts.push_back(start);
        }

        observer.onStart({
            .config = m_config,
            .layout = m_train.layout,
            .trainingPositions = m_train.size(),
            .validationPositions = m_validation.size(),
            .batches = batchStarts.size(),
            .K = K,
            .fittedK = fittedK,
            .staticEvalLoss = staticEvalLoss(m_validation, validationTargets, K, m_config.loss),
            .traceCheck = traceCheck,
            .blendsScores = m_config.lambda < 1.0 && m_train.hasScores(),
        });

        Parameters params = m_config.init == Init::Current ? m_train.layout.current : Parameters(2 * P, 0.0);
        if (m_config.init == Init::Zero) {
            for (const auto& c : m_train.groupCoefficients) {
                params[c.index] = m_train.layout.current[c.index];
                params[P + c.index] = m_train.layout.current[P + c.index];
            }
        }
        const auto frozen = frozenIndices(m_train.layout, m_config.freeze);
        for (const size_t i : frozen) {
            params[i] = m_train.layout.current[i];
        }
        if (!frozen.empty()) {
            observer.onMessage(std::format("{} values are frozen at the engine's current values", frozen.size()));
        }

        Parameters gradient(2 * P, 0.0);
        Parameters previous(2 * P, 0.0);
        Optimizer optimizer(m_config.optimizer, 2 * P);
        GradientComputer computer(P);
        std::mt19937_64 rng { m_config.seed };

        Result best {
            .params = params,
            .epoch = 0,
            .K = K,
            .trainLoss = averageLoss(m_train, trainTargets, params, K, m_config.loss),
            .validationLoss = m_validation.size() > 0 ? averageLoss(m_validation, validationTargets, params, K, m_config.loss) : std::numeric_limits<double>::infinity(),
            .roundedValidationLoss = 0.0,
            .validationMse = 0.0,
            .statistics = {},
        };
        best.statistics.coverage = coverage;

        const auto startTime = steady_clock::now();
        auto lastBatchReport = startTime;
        size_t epochsWithoutImprovement = 0;

        /* auto stop state */
        std::vector<double> currentLosses;
        std::vector<double> anchorLosses; /* the last parameters that made progress */
        std::vector<double> bestLosses;
        if (autoStop.enabled) {
            positionLosses(m_validation, validationTargets, params, K, m_config.loss, anchorLosses);
            bestLosses = anchorLosses;
        }
        double learningRateFactor = 1.0;
        size_t drops = 0;
        size_t stale = 0;
        size_t overfitting = 0;
        std::string stopReason;

        for (size_t epoch = 1; epoch <= maxEpochs; epoch++) {
            std::shuffle(batchStarts.begin(), batchStarts.end(), rng);
            previous = params;

            double runningLoss = 0.0;
            size_t seen = 0;
            double learningRate = 0.0;

            for (size_t b = 0; b < batchStarts.size(); b++) {
                const size_t first = batchStarts[b];
                const size_t last = std::min(first + batchSize, m_train.size());

                learningRate = learningRateFactor
                    * learningRateAt(autoStop.enabled ? plateauSchedule() : m_config.schedule,
                        static_cast<double>(epoch - 1) + static_cast<double>(b) / static_cast<double>(batchStarts.size()), maxEpochs);

                runningLoss += computer.compute(m_train, trainTargets, first, last, params, K, m_config.loss, gradient);
                seen += last - first;
                for (const size_t i : frozen) {
                    gradient[i] = 0.0;
                }
                optimizer.step(params, gradient, learningRate);
                for (const size_t i : frozen) {
                    params[i] = m_train.layout.current[i]; /* also undoes adamw's weight decay */
                }

                const auto now = steady_clock::now();
                if (now - lastBatchReport > milliseconds(100)) {
                    lastBatchReport = now;
                    observer.onBatch({ epoch, b + 1, batchStarts.size(), learningRate, runningLoss / static_cast<double>(seen) });
                }
            }

            const double trainLoss = runningLoss / static_cast<double>(seen);
            /* without a validation set the training loss decides which parameters are the best */
            double validationLoss = trainLoss;
            if (autoStop.enabled) {
                positionLosses(m_validation, validationTargets, params, K, m_config.loss, currentLosses);
                validationLoss = 0.0;
                for (const double l : currentLosses) {
                    validationLoss += l;
                }
                validationLoss /= static_cast<double>(std::max<size_t>(currentLosses.size(), 1));
            } else if (m_validation.size() > 0) {
                validationLoss = averageLoss(m_validation, validationTargets, params, K, m_config.loss);
            }

            /* compared before best is updated: overfitting is measured against the previous best */
            double improvementZ = 0.0;
            if (autoStop.enabled) {
                improvementZ = compareLosses(currentLosses, anchorLosses).z();
                if (improvementZ < -autoStop.threshold) {
                    anchorLosses = currentLosses;
                    stale = 0;
                } else {
                    stale++;
                }

                const bool worseThanBest = compareLosses(currentLosses, bestLosses).z() > autoStop.overfitThreshold;
                overfitting = worseThanBest && trainLoss < best.trainLoss ? overfitting + 1 : 0;
            }

            if (validationLoss < best.validationLoss) {
                if (autoStop.enabled) {
                    bestLosses = currentLosses;
                }
                best.params = params;
                best.epoch = epoch;
                best.validationLoss = validationLoss;
                best.trainLoss = trainLoss;
                epochsWithoutImprovement = 0;
            } else {
                epochsWithoutImprovement++;
            }

            double gradientNorm = 0.0;
            double stepSize = 0.0;
            for (size_t i = 0; i < 2 * P; i++) {
                gradientNorm += gradient[i] * gradient[i];
                stepSize += std::abs(params[i] - previous[i]);
            }

            const duration<double> elapsed = steady_clock::now() - startTime;
            const double positionsPerSecond = static_cast<double>(epoch * m_train.size()) / elapsed.count();

            observer.onEpoch({
                                 .epoch = epoch,
                                 .learningRate = learningRate,
                                 .trainLoss = trainLoss,
                                 .validationLoss = validationLoss,
                                 .bestValidationLoss = best.validationLoss,
                                 .bestEpoch = best.epoch,
                                 .gradientNorm = std::sqrt(gradientNorm),
                                 .stepSize = stepSize / static_cast<double>(2 * P),
                                 .positionsPerSecond = positionsPerSecond,
                                 .elapsed = elapsed,
                                 .eta = autoStop.enabled ? duration<double>(0.0) : elapsed / static_cast<double>(epoch) * static_cast<double>(maxEpochs - epoch),
                                 .improvementZ = improvementZ,
                                 .epochsWithoutProgress = stale,
                                 .learningRateDrops = drops,
                             },
                params);

            if (m_config.patience > 0 && epochsWithoutImprovement >= m_config.patience) {
                stopReason = "validation loss stopped improving - stopping early";
            }

            if (autoStop.enabled) {
                if (overfitting >= autoStop.patience) {
                    stopReason = std::format("overfitting: validation loss significantly worse than at epoch {} while the training loss keeps falling - stopping", best.epoch);
                } else if (stale >= autoStop.patience) {
                    if (drops < autoStop.maxDrops) {
                        drops++;
                        stale = 0;
                        learningRateFactor *= m_config.schedule.dropRate;
                        observer.onMessage(std::format("no progress for {} epochs - lr x{:.2f} ({}/{})",
                            autoStop.patience, m_config.schedule.dropRate, drops, autoStop.maxDrops));
                    } else {
                        stopReason = std::format("converged: no progress after {} lr drops - stopping", drops);
                    }
                }
            }

            const bool stop = !stopReason.empty();
            const bool last = epoch == maxEpochs || stop;

            if (last || (m_config.checkpointInterval > 0 && epoch % m_config.checkpointInterval == 0)) {
                finalize(best, trainTargets, validationTargets);
                observer.onCheckpoint(best);
            }

            if (stop) {
                observer.onMessage(stopReason);
                break;
            }
        }

        observer.onFinish(best);
        return best;
    }

    const Dataset& trainingData() const
    {
        return m_train;
    }

    const Dataset& validationData() const
    {
        return m_validation;
    }

private:
    ScheduleConfig plateauSchedule() const
    {
        ScheduleConfig schedule = m_config.schedule;
        schedule.type = ScheduleType::Plateau;
        return schedule;
    }

    void finalize(Result& result, std::span<const float> trainTargets, std::span<const float> validationTargets) const
    {
        result.trainLoss = averageLoss(m_train, trainTargets, result.params, result.K, m_config.loss);

        Parameters rounded = result.params;
        for (auto& v : rounded) {
            v = std::round(v);
        }

        result.roundedValidationLoss = averageLoss(m_validation, validationTargets, rounded, result.K, m_config.loss);
        result.statistics.standardError = standardErrors(m_train, trainTargets, result.params, result.K);

        const auto results = computeTargets(m_validation, result.K, 1.0);
        result.validationMse = averageLoss(m_validation, results, result.params, result.K, Loss::Mse);
    }

    Config m_config;
    Dataset m_train;
    Dataset m_validation;
};

}
