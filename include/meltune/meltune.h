#pragma once

/* meltune - everything a tuner needs. the evaluation only needs "meltune/trace.h" (and "meltune/tunable.h" for
 * SPSA parameters), an engine's tuner main only "meltune/engine.h" */

#include "meltune/book.h"
#include "meltune/dashboard.h"
#include "meltune/dataset.h"
#include "meltune/engine.h"
#include "meltune/header.h"
#include "meltune/model.h"
#include "meltune/optimizer.h"
#include "meltune/options.h"
#include "meltune/output.h"
#include "meltune/spsa.h"
#include "meltune/trace.h"
#include "meltune/tunable.h"
#include "meltune/tuner.h"
#include "meltune/uci.h"
