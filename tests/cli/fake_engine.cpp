/*
 * a uci engine with a tracing build for the command line tests: it answers 'meltune export' with
 * meltune::handleUciCommand and writes its default book (fake-book.txt) to the working directory
 */

#include "../unit/fake_engine.h"
#include "../unit/helpers.h"

#include "meltune/uci.h"

#include <iostream>
#include <string>

int main()
{
    const auto [data, hidden] = test::linearDataset(3000);
    test::writeFakeBook("fake-book.txt", data);

    const meltune::EngineTuner tuner {
        .name = "fake-engine",
        .title = "FAKE ENGINE",
        .defaultBook = "fake-book.txt",
        .layout = [layout = data.layout] { return layout; },
        .trace = test::fakeEngine(data.parameters()),
        .output = "fake-tuned.h",
        .header = { .prologue = "// tuned with K {k}\n", .epilogue = "// end\n" },
        .defaultArgs = { "--k", "1" },
    };

    for (std::string line; std::getline(std::cin, line);) {
        if (meltune::handleUciCommand(line, tuner)) {
            continue;
        }
        if (line == "uci") {
            std::cout << "id name fake\nuciok" << std::endl;
        } else if (line == "quit") {
            break;
        }
    }
    return 0;
}
