#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// look ahead for a small-batch quantized MUL_MAT/MUL_MAT_ID reading dst (or a contiguous reshape of dst),
// and reserve a Q8_1 buffer in ctx.src1_cache so the producer can write Q8_1 alongside F32
void * ggml_cuda_src1_cache_prepare_q8_1(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int out_idx, const ggml_tensor * dst,
        int64_t & out_ncols_padded);
