/* built without MELTUNE_TRACING: MELTUNE_TRACE(...) must disappear */

#ifdef MELTUNE_TRACING
#error "this file must be built without MELTUNE_TRACING"
#endif

#include "meltune/trace.h"

bool traceDisabledRunsCode()
{
    bool ran = false;
    MELTUNE_TRACE(ran = true;)
    return ran;
}
