// vulkan/src/pack/gemm_vk.cpp — strata::prefill::Gemm on the Vulkan backend (Phase 7.1).
//
// The CUDA body (src/prefill/gemm.cu) is: a cuBLAS handle + dequant scratch + three product methods.
// Here every piece already has an honest Vulkan twin, so the class is thin:
//   - cublasCreate/SetStream/SetWorkspace/SetMathMode: the compat cublas IS a host library here
//     (vulkan/src/runtime/vk_blas.cpp): GPU tiled mm_gemm.comp for f16-in/f32-out and f32-in shapes,
//     a CPU ordered-fallback otherwise; CUDA_R_16BF operands go through it exactly as they do on the
//     pre-sm_80 CUDA cards (Gemm::bf16's raw GemmEx call — the conversion paths below it are gated
//     by current_cc() 7.x; this backend reports cc 10.1, and the compat layer answers BF16 directly).
//   - cudaMalloc/cudaMemcpy for the scratch/workspace: the compat arena (wrapped offsets), like every
//     other allocation in the port.
//   - Gemm::native: the GGUF-block dequant into the scratch goes through strata::kernels::dequant_f16
//     — STILL A NAMED TRAP (PORT-STATUS row 30: the dequant family's f16/f32 variants are todo).
//     That is this file's honest halt line: the class links, the modern products run, and the packed
//     weight path says what it still needs, in words, before any product is computed wrong.
// rdna2_sgemm / hipblaslt / the f16-algo workaround table: CUDA/HIP-only branches, not compiled here.
#include "strata/prefill/gemm.hpp"
#include "strata/kernels/dequant_bf16.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <string>

namespace strata::prefill {

namespace {
void note(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS)
        std::fprintf(stderr, "prefill gemm vk: %s: cublas status %d\n", what, (int) s);
}
}  // namespace

Gemm::~Gemm() {
    if (handle_) cublasDestroy((cublasHandle_t) handle_);
    if (tc_w_) cudaFree(tc_w_);          // the old-card conversion buffers: never allocated here
    if (tc_x_) cudaFree(tc_x_);
    if (!external_) {
        if (scratch_) cudaFree(scratch_);
        if (workspace_) cudaFree(workspace_);
    }
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    workspace_ = workspace;
    note(cublasSetWorkspace(h, workspace_, ws_bytes), "cublasSetWorkspace");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    return true;
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    const size_t ws = 32u << 20;
    if (const cudaError_t e = cudaMalloc(&workspace_, ws); e != cudaSuccess) {
        err = std::string("prefill gemm: workspace of 32 MiB: ") + cudaGetErrorString(e);
        return false;
    }
    note(cublasSetWorkspace(h, workspace_, ws), "cublasSetWorkspace");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    if (scratch_elems > 0) {
        if (const cudaError_t e = cudaMalloc((void**) &scratch_, (size_t) scratch_elems * 2); e != cudaSuccess) {
            err = std::string("prefill gemm: dequant scratch of ") + std::to_string(scratch_elems * 2 >> 20) +
                  " MiB: " + cudaGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    return true;
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    cublasSetWorkspace((cublasHandle_t) handle_, workspace_, ws_bytes);
}

bool Gemm::bf16_converts_x() const { return false; }        // no FP16 tensor-core conversion path here
bool Gemm::bf16_hcd_exact(const uint16_t*, int64_t, const uint16_t*, float*, int64_t, int64_t, int64_t) {
    return false;                                            // the RDNA2 WMMA probe: not this backend
}

// The raw BF16 product: what CUDA's bf16() reaches on any card >= sm_80 (and what its old-card paths
// emulate). The compat cublas answers CUDA_R_16BF on the GPU tiles (mm_gemm f32 accumulate) or the
// ordered CPU fallback; beta rides through as on CUDA.
void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta, int64_t ldx, bool) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    const float alpha = 1.0f;
    // column-major cuBLAS like the CUDA file: C[N,T] = W[N,K] * X[K,T] with W transposed
    if (const cublasStatus_t s = cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N,
                                              (int) N, (int) T, (int) (ldx > K ? ldx : K), &alpha,
                                              W, CUDA_R_16BF, (int) K,
                                              X, CUDA_R_16BF, (int) (ldx > K ? ldx : K),
                                              &beta, Y, CUDA_R_32F, (int) ldy,
                                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        s != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm vk: bf16 GemmEx (%lld x %lld x %lld): status %d\n",
                     (long long) T, (long long) N, (long long) K, (int) s);
        std::exit(1);   // CUDA's raw path aborts the same way on a failed product: never silent zeros
    }
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    const float alpha = 1.0f;
    if (const cublasStatus_t s = cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N,
                                              (int) N, (int) T, (int) K, &alpha,
                                              W, CUDA_R_16F, (int) K,
                                              X, CUDA_R_16F, (int) K,
                                              &beta, Y, CUDA_R_32F, (int) ldy,
                                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        s != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm vk: f16 GemmEx (%lld x %lld x %lld): status %d\n",
                     (long long) T, (long long) N, (long long) K, (int) s);
        std::exit(1);
    }
}

// GGUF-block weights: dequant to the FP16 scratch (strata::kernels::dequant_f16 — the port's next
// named frontier, PORT-STATUS row 30), then the FP16 product. Row-slice loop as the CUDA file's.
void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta, int64_t ldx) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    if (ldx > 0 && ldx != K) {
        std::fprintf(stderr, "prefill gemm vk: a padded X (ldx %lld, K %lld) needs STRATA_PF_PAD's path "
                             "(HIP-only in the CUDA tree)\n", (long long) ldx, (long long) K);
        std::exit(1);
    }
    const int64_t rows = N * K > scratch_elems_ ? scratch_elems_ / K : N;
    if (rows <= 0) {
        std::fprintf(stderr, "prefill gemm vk: the scratch (%lld elems) cannot hold a K=%lld row\n",
                     (long long) scratch_elems_, (long long) K);
        std::exit(1);
    }
    for (int64_t r0 = 0; r0 < N; r0 += rows) {
        const int64_t n = std::min(rows, N - r0);
        strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);   // trap by name until ported
        f16(X, scratch_, Y + r0, T, n, K, ldy, beta);
    }
}

}  // namespace strata::prefill
