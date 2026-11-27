// vulkan/src/pack/q36_run_trap.cpp — the qwen35/q36 engine seam, trapped at whole-run level.
//
// src/qwen35/q36_engine.cu is a self-contained 4,000-line translation unit: its kernels are TU-internal
// (__global__ in the same file as the host wrappers), so unlike strata::kernels and strata::prefill there
// is no header contract to generate traps from. Its ENTIRE public surface is one function
// (include/strata/qwen35/engine.hpp): int run(int argc, char** argv). generate.cpp links it under
// STRATA_HAVE_QWEN35 and calls it for the qwen35moe family; the qwen4exp/pack path reaches the same
// engine for the draft block. Per the port law, the whole family names itself and stops: the Vulkan
// q36 port (Phase 7.1, the Flash-Next engine family) replaces this file with the real launcher —
// link order: this object sits at tail.
#include <stdexcept>

namespace strata::vk_engine { void missing(const char* name); }

namespace strata::qwen35 {
int run(int, char**) { strata::vk_engine::missing("strata::qwen35::run (the q36 engine: whole family not ported)"); return 86; }
}  // namespace strata::qwen35
