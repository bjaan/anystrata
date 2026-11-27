// vulkan/src/pack/remote_expert_opt_trap.cpp — the RemoteExpertOpt seam, trapped per method.
//
// src/core/remote_expert_opt.cu holds host wrappers AND 2 __global__ kernels in one TU (no nvcc here):
// the class methods are replaced by named traps, the same contract as the generated rosters. The
// engine only reaches this path with --remote-expert-opt (a multi-card feature), so the traps are far
// from any single-GPU run; they exist so the link completes and the flag names its cost. Real port:
// a Vulkan twin here wins the link (this object sits at link tail). Private members (prepare/reduce/
// accumulate/metadata_bytes) get twins too: remote_experts.cpp is a FRIEND and calls them.
#include "strata/core/remote_expert_opt.hpp"

namespace strata::vk_engine { void missing(const char* name); }

namespace strata::core {
using strata::vk_engine::missing;

RemoteExpertOpt::~RemoteExpertOpt() { missing("strata::core::RemoteExpertOpt (not ported to Vulkan)"); }
void RemoteExpertOpt::attach(RemoteExperts&) { missing("strata::core::RemoteExpertOpt::attach"); }
bool RemoteExpertOpt::init(std::string& err) {
    missing("strata::core::RemoteExpertOpt::init (--remote-expert-opt is not ported to Vulkan)");
    err = "RemoteExpertOpt: no Vulkan implementation"; return false;
}
bool RemoteExpertOpt::owns(int64_t, int32_t) const { missing("strata::core::RemoteExpertOpt::owns"); return false; }
bool RemoteExpertOpt::adapt(const std::vector<float>&, const std::vector<int32_t>&,
                            const std::vector<std::pair<int32_t, int32_t>>&, int, ExpertSource&) {
    missing("strata::core::RemoteExpertOpt::adapt"); return false;
}
void RemoteExpertOpt::begin(const float*, int, int) { missing("strata::core::RemoteExpertOpt::begin"); }
void RemoteExpertOpt::copy_rows(float*, const float*, int, int, const int32_t*, const int32_t*, void*) const {
    missing("strata::core::RemoteExpertOpt::copy_rows");
}
void RemoteExpertOpt::combine(float*, float*, int, int, const uint32_t*, uint32_t, void*) const {
    missing("strata::core::RemoteExpertOpt::combine");
}
size_t RemoteExpertOpt::metadata_bytes() { missing("strata::core::RemoteExpertOpt::metadata_bytes"); return 0; }
void RemoteExpertOpt::prepare(const RemoteExperts&, void*) const {
    missing("strata::core::RemoteExpertOpt::prepare");
}
bool RemoteExpertOpt::reduce(RemoteExperts&, const void*, std::string& err) {
    missing("strata::core::RemoteExpertOpt::reduce"); err = "RemoteExpertOpt: no Vulkan implementation"; return false;
}
void RemoteExpertOpt::accumulate(const RemoteExperts&) { missing("strata::core::RemoteExpertOpt::accumulate"); }
}  // namespace strata::core
