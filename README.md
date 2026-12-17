# meltune

A Texel style tuner for hand crafted chess evaluations that any engine can plug into. Born in the [Meltdown](https://github.com/hansbinderup/meltdown-chess-engine) chess engine.

![meltune tuning Meltdown's evaluation](docs/dashboard.gif)

* **Zero cost for the engine.** The engine only includes `meltune/trace.h`. Its trace macros expand to nothing unless `MELTUNE_TRACING` is defined, so the evaluation of a normal build is untouched (for Meltdown the `.text` section of the engine is byte for byte identical with and without meltune).
* **Engine agnostic.** An engine gets a complete tuner from one call (`meltune::runTuner`): it only says how to trace a position and how its tuned values look as source code. Or it writes its traces to a `.mlt` file once and the `meltune` binary tunes that file, with no engine code involved. Engines in other languages only need to write the (simple) file format below.
* **Fast.** Positions are stored as sparse coefficients in one contiguous array and tuned with mini-batches on all cores.
* **Modern optimisation.** Adam, AdamW or NAdam, `--epochs auto` (the tuner decides when it has converged or starts to overfit), step or cosine learning rate schedules with warmup, MSE or cross entropy loss, a fitted K, blending of game results with search scores, a validation set with early stopping, and the best validation parameters are kept.
* **Non linear terms.** Terms whose sum goes through a curve, like a king danger score that is squared, and complexity (initiative) terms that scale the score towards a draw, are tuned with exact gradients (see [Non linear terms](#non-linear-terms-king-safety) and [Complexity](#complexity-initiative)).
* **SPSA for search parameters.** `meltune spsa` tunes the parameters you can only measure by playing games (search margins, reductions, time management), with fastchess playing the games. It reads the OpenBench SPSA input format, and its default method reached the same strength as OpenBench style SPSA with about a third of the games in our simulations. Chess960 is supported.
* **Numbers for the humans.** A live dashboard while tuning, plus per term standard errors, coverage and a per table report: which terms the data actually determines, which are noise, and how far the tune moved from the engine's current values.

Header only, C++20, no dependencies: the parallel loops run on a small `std::jthread` pool (`meltune/parallel.h`), no OpenMP needed.

## Plugging an engine in

### 1. Declare the terms once

Most HCE engines already have an X-macro list of their terms. meltune uses it to generate the trace:

```cpp
#include "meltune/trace.h"

#define MY_TERMS(X)      \
    X(pieceValues, 6)    \
    X(psqtKnights, 64)   \
    X(knightMobility, 9)

struct Weights { /* the engine's own tables, eg. std::array<Score, 6> pieceValues; ... */ };

MELTUNE_DECLARE_TRACE(Trace, MY_TERMS)                      // struct Trace { std::array<int16_t, 6> pieceValues; ... }
constexpr auto s_termInfos = MELTUNE_TERM_INFOS(MY_TERMS);  // names + sizes for the tuner
MELTUNE_TRACE(inline Trace g_trace {};)                     // only exists in tracing builds
```

### 2. Trace where the terms are applied

```cpp
score += weights.knightMobility[moves];
MELTUNE_TRACE(g_trace.knightMobility[moves] += us == White ? 1 : -1;)
```

Wrapping this in the engine's own `ADD_SCORE` style macro keeps the evaluation readable (see `src/evaluation/term_methods.h` in [Meltdown](https://github.com/hansbinderup/meltdown-chess-engine)). Anything inside `MELTUNE_TRACE(...)` disappears completely in normal builds.

### 3. Build the engine's tuner (tracing build only)

The quickest way is `meltune::runTuner`: the engine says how to trace one position and how its tuned values look as source code, and gets a complete tuner binary with book reading, tracing on all cores, the live dashboard, every option below and a source file that is rewritten at every checkpoint.

```cpp
#include "meltune/engine.h"

MELTUNE_TRACE(inline thread_local Trace g_trace {};)  // thread_local: books are traced on all cores

int main(int argc, char** argv)
{
    meltune::EngineTuner tuner {
        .name = "my-tuner",
        .title = "MY ENGINE TUNER",
        .defaultBook = "data/book.txt",
        .layout = [] {
            auto layout = meltune::Layout::fromInfos(s_termInfos);
            for (size_t i = 0; i < layout.parameters(); i++)
                layout.setCurrent(i, currentMg(i), currentEg(i)); // the values the engine uses now
            return layout;
        },
        .trace = [](const meltune::BookLine& line, meltune::PositionSink& sink) {
            const auto position = parseFen(line.fen);
            if (!position)
                return false;                              // counted and skipped

            g_trace = {};
            const int eval = evaluate(*position);          // fills g_trace
            sink.add({
                .mgFactor = phase / 24.0f,                 // everything the engine multiplies the mg sum with
                .egFactor = (24 - phase) / 24.0f * egScale,
                .staticEval = whitePovEval,
                .offset = 0.0f,                            // untraced (or non linear) part of the eval, white's pov
            }, meltune::flatTrace(g_trace));
            return true;
        },
        .output = "src/tuned_terms.h",
        .header = {
            .prologue = "// tuned by meltune on {date}: K {k}, epoch {epoch}, validation loss {validation_loss}\n"
                        "constexpr Weights s_weights = {{\n",
            .entry = "S({mg}, {eg}), ",                    // one entry per value; the defaults write one line per table
            .epilogue = "}};\n",
        },
        .defaultArgs = { "--k", "3" }, // engine defaults, before the command line
    };

    return meltune::runTuner(tuner, argc, argv);
}
```

```
my-tuner [book|data.mlt] [options]   trace the book (or load a traced file), tune and write src/tuned_terms.h
my-tuner export [book] <out.mlt>     only trace the book - tune the file later
my-tuner info [book|data.mlt]        data set summary, trace check and fitted K
```

**Books** can be in any of the common formats; results are always from white's point of view:

```
<fen> [1.0]                  lichess / zurichess style (1.0, 0.5, 0.0)
<fen> [0.5] 37               the same with a search score in engine units (for --lambda)
<fen> c9 "1-0";              EPD
<fen> | 37 | 1.0             fen | score | wdl
```

The result and score come from the book, `sink.add` takes the rest. Books are read in blocks and traced on all threads, and the positions keep the book's order, so the data is identical for any thread count. The trace function is called from several threads at once: keep the trace and anything else the evaluation changes per thread (`thread_local`, or one evaluator object per thread).

The source file is a set of templates: `prologue` and `epilogue` (with `{date}`, `{time}`, `{k}`, `{epoch}`, `{train_loss}`, `{validation_loss}`, `{lr}`, `{positions}`), `tableBegin` / `tableEnd` (`{name}`, `{size}`) and `entry` (`{name}`, `{index}`, `{mg}`, `{eg}`), plus `entriesPerLine` and `decimals`. `{{` and `}}` are literal braces. `--output FILE` writes it somewhere else.

### 3a. Or tune through the engine itself

Instead of a tuner binary, the engine's tracing build can answer one extra command in its UCI loop, and the `meltune` binary does the rest. It is the same `EngineTuner` as above:

```cpp
#include "meltune/uci.h"

// in the uci loop, tracing builds only
if (meltune::handleUciCommand(line, s_tuner)) {
    continue;
}
```

```
meltune tune --engine ./my-engine-tracing [book] [options]
meltune info --engine ./my-engine-tracing [book]
```

`meltune tune` sends `meltune export [book] <out.mlt>`. The engine traces the book (or its `defaultBook`) on all cores into the file and answers `meltune exported <positions>`. Next to it, it writes `out.mlt.engine` with its source file, template and `defaultArgs`, so the binary writes the same source file as `runTuner` would. Use `defaultArgs` rather than `defaults` for engine defaults, since a function can't be sent to the binary. The command line still wins over them. `--output FILE` writes the source file somewhere else, and `--traces FILE` keeps the traces so they can be tuned again with `meltune tune FILE`.

### 3b. Or only export the traces

Engines that want their own driver, or that are written in another language, write the traces to a `.mlt` file and tune it with the `meltune` binary:

```cpp
#include "meltune/dataset.h"

meltune::TraceWriter writer("traces.mlt", layout);

for (each position in the book) {
    g_trace = {};
    const int eval = evaluate(position); // fills g_trace

    writer.add({
        .result = result,          // 1.0 / 0.5 / 0.0 from white's point of view
        .score = searchScore,      // optional: white's pov, used with --lambda
        .mgFactor = phase / 24.0,
        .egFactor = (24 - phase) / 24.0 * egScale,
        .offset = 0.0f,
        .staticEval = whitePovEval,
    }, meltune::flatTrace(g_trace));
}
```

`meltune::traceBook` and `meltune::exportBook` (`meltune/book.h`) do the book reading and parallel tracing for your own driver too.

The tuner reproduces the evaluation as `mgFactor * Σ w·mg + egFactor * Σ w·eg + offset` (plus the non linear groups below, if any). Put every scaling the evaluation does (phase, endgame scale factors, fifty move scaling) into the two factors, and everything the tuner should not touch into `offset`.

### Non linear terms (king safety)

Some terms are summed first and then transformed, like a king safety that adds up attack weights into a danger score and squares it. meltune models these as **groups**:

```
x = Σ w·value                 (the group's inputs, one sum for mg and one for eg)
f(x) = scale · clamp(x, low, high)^power / divisor          (power 1 or 2)
E += sign · (mgFactor · f_mg(x_mg) + egFactor · f_eg(x_eg))
```

The inputs are ordinary terms from the same term list, so they get names, coverage and standard errors like every other term. A position holds one instance of a group per place it's applied, usually once per king with sign +1 for white's king and -1 for black's. Trace the inputs of each instance into their own trace instead of the linear one:

```cpp
// engine side: the danger terms are traced per king, from the defending king's point of view
MELTUNE_TRACE(inline thread_local std::array<TermTracer, 2> s_safetyTrace {};)
#define ADD_DANGER(term, index, king, count) MELTUNE_TRACE(s_safetyTrace[king].term[index] += count;)

// export: describe the group once in the layout
const uint16_t kingSafety = layout.addGroup({
    .name = "king safety",
    .mg = { .scale = -1.0, .power = 2, .divisor = 720.0, .low = 0.0, .high = 4000.0 }, // -min(max(x, 0), 4000)^2 / 720
    .eg = { .scale = -1.0, .power = 1, .divisor = 20.0, .low = 0.0 },                  // -max(x, 0) / 20
});

const std::array<meltune::GroupTrace, 2> groups {
    meltune::GroupTrace { kingSafety, +1, meltune::flatTrace(s_safetyTrace[White]) },
    meltune::GroupTrace { kingSafety, -1, meltune::flatTrace(s_safetyTrace[Black]) },
};
writer.add(info, meltune::flatTrace(g_trace), groups);  // or sink.add(eval, ..., groups)
```

A quadratic term has no gradient at 0, so with `--init zero` the group inputs still start from the engine's current values (the linear terms start from 0 as usual). `meltune info` prints the groups and the trace check covers them, so a wrong transform shows up as a deviation before you tune.

### Complexity (initiative)

A complexity term (also called initiative or winnable) moves the mg or eg score towards or away from a draw, depending on how hard the position is to convert: the number of pawns, pawns on both flanks, pure pawn endings and so on. The adjustment depends on the score itself, so it needs its own model:

```
s = the full mg or eg score (linear terms + groups), before the phase factors
c = Σ w·value                  (the complexity inputs of the position)
s += sign(s) · clamp(c, -|s|, high)
```

The adjustment can bring the score to 0 but never flips its sign. Enable it per phase in the layout and pass the complexity trace as the last argument:

```cpp
layout.complexity.eg.enabled = true;          // Ethereal style: eg only, high = infinity
// layout.complexity.mg = { true, 0.0 };      // Stockfish 11 style mg: the score can only shrink

writer.add(info, meltune::flatTrace(g_trace), groups, meltune::flatTrace(g_complexityTrace));
```

The complexity inputs are terms from the same term list. A phase only uses its own values (with only eg enabled, the mg values of the complexity terms are unused). Put nothing in `offset` that belongs to the score the complexity sees. The complexity terms can start from 0.

### 4. Check and tune

```
my-tuner info                     # or: meltune info traces.mlt
my-tuner --epochs auto            # or: meltune tune traces.mlt --json results.json
```

`info` replays every position with the engine's current values and compares it to the static evaluation. A deviation of a few points (integer rounding) means the traces are right. A larger one means a term isn't traced, or a scaling is missing from the factors.

An engine tuner writes its source file itself. With the `meltune` binary, take the tuned values from `results.json`, or format them with `meltune::writeHeader` (`meltune/header.h`). Meltdown's tuner (`tuner/src` in Meltdown) is a complete example of `runTuner`.

## SPSA: tuning search parameters

Texel tuning only works for the evaluation. Search margins, reductions and time management can only be measured by playing games, which is what SPSA does: every step nudges all parameters at once in random directions, plays game pairs between the two versions, and moves towards the one that scored better.

```
meltune spsa --engine ./my-engine-spsa --params params.txt --tc 8+0.08 --book 8moves_v3.pgn --option Hash=16
```

* **Parameters** come from an OpenBench SPSA input file (`name, int, value, min, max, c_end, r_end`), or, without `--params`, from the engine's UCI spin options (except Hash, Threads etc.).
* **Games** are played by [fastchess](https://github.com/Disservin/fastchess) (`--fastchess` if it's not on `PATH`). Each pair plays the same opening with the colours swapped, which cancels most of the opening luck.
* **Scheduling:** every game is its own job on a free thread (the two games of a pair share the opening with the colours swapped), and the next step's games are queued while the current step finishes, so no thread waits for a pair's or a step's slowest game. Those games are perturbed around the values before the current step is applied, so each update is at most one step late. An EPD book is read once, not by fastchess for every pair.
* **Pausing and resuming:** the state is saved after every step (`--state`, default `spsa-state.txt`) and running the same command again continues from it, so a tuning can be spread over several days. `ctrl-c` pauses: no new step is started, the games of the started steps are played to the end and applied, then meltune stops - no games are lost. A second `ctrl-c` stops at once (the games of the unfinished steps are dropped, the tuning continues from the last finished step). The current values are always in `--out` (default `spsa-values.txt`) in the OpenBench format.
* **Chess960:** `--variant frc` plays all 960 starting positions (or `--book` with your own FRC openings). The engine must support `UCI_Chess960`.
* **Live dashboard:** progress, games per second, the results of the last step, and every parameter's start value, current value and trajectory.

### Methods

| `--method` | |
|---|---|
| `adam` (default) | Several perturbations per step (`--perturbations`, default 4), played in parallel. Their gradients are averaged and fed to Adam, so every parameter gets a step size that adapts to how noisy its gradient is. |
| `openbench` | The update rule and schedules of [OpenBench](https://github.com/AndyGrant/OpenBench), with the same meaning of `c_end` and `r_end`, so settings and results carry over. |
| `rspsa` | RPROP step sizes ([Kocsis & Szepesvári](https://dke.maastrichtuniversity.nl/m.winands/documents/RSPSA.pdf)): a parameter's step grows while its gradient keeps its sign and shrinks when it flips. |

`tests/spsa_sim.cpp` compares the methods on simulated engines whose strength is a known function of 30 parameters, starting up to 20% of each range away from the optimum (47.5 Elo to gain on average):

| games | openbench | adam (x4) | rspsa (x4) |
|---|---|---|---|
| 5,000 | +4.2 | +15.0 | +6.3 |
| 20,000 | +14.6 | +33.8 | +21.3 |
| 80,000 | +35.7 | +38.4 | +39.8 |

Adam gets to what OpenBench reaches in 80,000 games in about 25,000. This is a simulation: real engines have more interactions between the parameters, so treat it as a guide.

### Engine side

Any engine that exposes its parameters as UCI spin options works. `meltune/tunable.h` makes that a one-liner, and keeps the parameters `constexpr` in normal builds:

```cpp
#include "meltune/tunable.h"

#define MY_TUNABLES(X)                     \
    X(rfpMargin, int, 81, 0, 150, 10)      \
    X(lmrDivisor, int, 220, 100, 400, 15)
    //  name,  type, value, min, max, c_end

namespace params {
MELTUNE_DECLARE_TUNABLES(MY_TUNABLES)   // constexpr - or mutable when MELTUNE_SPSA is defined
inline constexpr auto s_tunables = MELTUNE_TUNABLE_INFOS(MY_TUNABLES);
}

// uci:       for (const auto& line : meltune::uciOptionLines(params::s_tunables)) print(line);
// setoption: meltune::setTunable(params::s_tunables, name, value);
// openbench: print(meltune::openBenchInput(params::s_tunables));
```

## Adding meltune to an engine

meltune is header only, so any of these works.

### Nix flake

```nix
{
  inputs.meltune.url = "github:hansbinderup/meltune/v0.2.1"; # a release tag
  inputs.meltune.inputs.nixpkgs.follows = "nixpkgs";

  outputs = { self, nixpkgs, meltune, ... }:
    let pkgs = nixpkgs.legacyPackages.x86_64-linux; in {
      devShells.x86_64-linux.default = pkgs.mkShell {
        # the meltune binary on PATH, headers + pkg-config / cmake config for the engine's build
        packages = [ meltune.packages.x86_64-linux.default ];
      };
    };
}
```

`nix run github:hansbinderup/meltune -- tune traces.mlt` runs the tuner without installing anything. `overlays.default` adds `pkgs.meltune` for engines that compose their own nixpkgs.

Pin a release tag, and use the same tag for the headers in the engine's build (eg. the `revision` of a meson wrap), so the engine's `meltune export` and the binary speak the same version.

**Releases:** bump the version in `meson.build` and `CMakeLists.txt` (the flake reads it from `meson.build`), then run the *Create Release* workflow from the actions tab with that version. It checks the versions, builds and tests with nix, and creates the `v<version>` tag and the GitHub release.

### Meson

`subprojects/meltune.wrap`:

```ini
[wrap-git]
url = https://github.com/hansbinderup/meltune.git
revision = main
depth = 1

[provide]
meltune = meltune_dep
```

```meson
meltune_dep = dependency('meltune')   # add -Dmeltune:tools=true to also build the meltune binary
```

### CMake

```cmake
include(FetchContent)
FetchContent_Declare(meltune GIT_REPOSITORY https://github.com/hansbinderup/meltune.git GIT_TAG main)
FetchContent_MakeAvailable(meltune)
target_link_libraries(my-engine PRIVATE meltune::meltune)
```

or `find_package(meltune)` after installing it (nix, or `cmake --install`).

### Anything else

Copy or submodule the repository and add `include/` to the include path. Only `meltune/trace.h` is needed in the engine itself.

## Building

```
meson setup build && meson test -C build      # or
cmake -B build && cmake --build build && ctest --test-dir build      # or
nix build
```

Without a build system: `g++ -O3 -std=c++20 -pthread -Iinclude src/main.cpp -o meltune`.

### Tests

The tests need [Catch2](https://github.com/catchorg/Catch2) v3. Meson and CMake fetch it when it isn't installed, and the nix build takes it from nixpkgs. Engines that use meltune as a subproject don't build the tests and never need Catch2.

* `tests/unit`: the unit tests (`meltune-unit-tests`, run a part with eg. `meltune-unit-tests "[autostop]"`). Synthetic data sets with known values check that tuning finds them (linear terms, groups, complexity, every optimizer), the gradients against numerical derivatives, the file format including old and broken files, the thread pool, auto stop and overfitting, the options, the output and SPSA.
* `tests/cli`: the `meltune` binary end to end, including `meltune spsa` against a fake engine and a fake fastchess.
* `tests/spsa_sim.cpp`: compares the SPSA methods on simulated engines (`--quick` runs as a test, `--grid` sweeps the adam settings).

CI runs everything on every pull request and push to main: meson with gcc and clang (warnings are errors), address, undefined behaviour and thread sanitizers, CMake and nix.

## Options

```
--epochs N|auto       passes over the training data (default 100). auto: drop the lr when the
                      validation loss stops improving significantly, stop when it has converged
                      or starts to overfit
--auto-z X            auto: z of the validation improvement that counts as progress (default 1.0)
--auto-patience N     auto: epochs without progress before an lr drop (default 5)
--auto-drops N        auto: lr drops before stopping (default 3)
--max-epochs N        auto: hard limit (default 1000)
--batch N             positions per step, 0 = full batch (default 16384)
--optimizer NAME      adam | adamw | nadam (default adam)
--weight-decay X      adamw weight decay (default 0)
--bias-correction     textbook adam bias correction (default off - larger first steps)
--lr X                learning rate in eval units (default 1.0)
--schedule NAME       step | cosine | constant (default step)
--drop-every N        step: epochs between lr drops (default 25)
--drop-rate X         step / auto: lr multiplier per drop (default 0.3)
--warmup N            epochs of linear lr warmup (default 0)
--min-lr X            cosine: final lr relative to the initial (default 0.01)
--loss NAME           mse | bce (default mse)
--k X                 fixed K (default: fitted to the engine's static eval)
--lambda X            target = lambda * result + (1 - lambda) * score (default 1.0, needs scores)
--init NAME           zero | current (default zero)
--validation X        fraction kept for validation (default 0.1)
--patience N          stop after N epochs without validation improvement (default 0 = off)
--checkpoint N        epochs between checkpoints / results (default 10)
--positions N         max positions to load
--threads N           threads (default all)
--seed N              shuffle seed
--json FILE           write the results with statistics as json
--log FILE            write progress as json lines
--plain               plain output instead of the live dashboard
```

### Freezing values

`--freeze` keeps values at the engine's current ones while everything else is tuned: a whole table (`--freeze psqtKings`), one phase (`--freeze pawnSquareRuleBonus.mg`), one entry (`--freeze kingZone[3]`) or one entry in one phase (`--freeze kingZone[3].eg`). It can be repeated. Use it for values the data can't determine, such as the mg value of a term that only applies when the mg factor is close to 0: Adam scales every step to the same size, so a tiny gradient that always points the same way can push such a value very far.

### Letting the tuner decide when to stop

With `--epochs auto` there's no epoch count to pick. After every epoch the tuner compares the loss of each validation position with the last parameters that made progress. It's a paired test: the mean loss difference divided by its standard error gives a z score. Pairing cancels out how hard the individual positions are, so even small improvements show up.

* **Progress:** z below -1 (`--auto-z`). The new parameters become the reference.
* **Plateau:** no progress for 5 epochs (`--auto-patience`). The learning rate is cut by `--drop-rate` (x0.3).
* **Converged:** still no progress after 3 cuts (`--auto-drops`). The tune stops.
* **Overfitting:** the validation loss is significantly worse than the best one (z above 2) while the training loss is lower than at the best epoch, for 5 epochs. The tune stops.

Either way the parameters with the best validation loss are kept. On 400k positions of Meltdown traces, auto stopped by itself after 48 epochs at the same validation loss as the 100 epoch default (0.06848 vs 0.06848). Larger data sets make the test more sensitive, so they train for longer before it stops.

## What the numbers mean

* **K** maps the evaluation to a win probability, `sigmoid(K * eval / 400)`. meltune fits K to the engine's static evaluation (golden section search). A fitted K far from the K you tune with means the evaluation is on a different scale. Changing K rescales every tuned value, so search margins may need retuning.
* **Validation loss** is measured on positions that are never trained on. If it stops improving while the training loss keeps dropping, the terms overfit. The parameters with the best validation loss are returned.
* **Rounded** is the validation loss with every value rounded to an integer, as the engine uses them.
* **Engine eval** is the loss of the engine's current static evaluation on the validation set, the baseline to beat.
* **Standard error (± se)** is a Gauss-Newton estimate of how precisely the data determines a value. It ignores correlations between terms (eg. piece values vs. PSQT), so it underestimates the uncertainty of strongly correlated terms.
* **t = |value| / se**. Below 2 the value is mostly noise: the term is hardly used, or it overlaps with other terms. Such terms are candidates to merge, shrink or remove.
* **Coverage** is the number of training positions that use a term. Terms used in very few positions can't be tuned reliably.

## File format (.mlt)

Little endian. A header, followed by one record per position until the end of the file.

```
header:
  char[8]   "MELTUNE2"
  u32       number of tables
  per table: u16 name length, name bytes, u32 size
  f64[2*P]  current values: mg[0..P) then eg[0..P)    (P = sum of all table sizes, max 65536)
  u32       number of groups
  per group: u16 name length, name bytes, then for mg and eg:
             f64 scale, i32 power, f64 divisor, f64 low, f64 high
  complexity: for mg and eg: u8 enabled, f64 high

position:
  f32       result        (1.0 / 0.5 / 0.0, white's pov)
  f32       score         (search score, white's pov, NaN if unknown)
  f32       mg factor
  f32       eg factor
  f32       offset        (white's pov)
  f32       static eval   (white's pov)
  u16       n
  n x { u16 parameter index, i16 weight }
  u8        number of group instances
  per instance: u16 group, i8 sign, u16 n, n x { u16 parameter index, i16 weight }
  u16       n complexity coefficients, n x { u16 parameter index, i16 weight }
```

Files with the older `MELTUNE1` magic (no groups, no complexity) still load.

## Library

`#include "meltune/meltune.h"` for everything. `meltune::runTuner` (`meltune/engine.h`) is the complete engine tuner, and `meltune::handleUciCommand` (`meltune/uci.h`) lets the `meltune` binary tune through the engine. Underneath, `meltune::traceBook` reads and traces books, `meltune::Tuner` runs the training loop and reports to an `meltune::Observer` (`Dashboard`, `JsonlLogger` or your own). See `src/main.cpp` for the standalone binary and `tests/unit/test_tuner.cpp` for examples that tune synthetic evaluations.
