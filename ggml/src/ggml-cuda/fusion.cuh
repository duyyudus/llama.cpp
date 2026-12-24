#pragma once

#include "common-context.cuh"
#include "ggml-backend-impl.h"

static inline bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// may_alias is a src that the fused kernel reads completely before it writes over it,
// a contiguous src with the same type, data and size as may_alias (e.g. a reshape of it) is skipped too
// check_inputs: also check inputs (sources without an op): an out node can reuse the memory of an input that only the fused nodes read
bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                          const int           node_idx,
                                          const int           node_count,
                                          const int *         out_nodes,
                                          const int           out_count,
                                          const ggml_tensor * may_alias    = nullptr,
                                          const bool          check_inputs = false);

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] distinct type tags for mmq_few q8_1 layouts stored in scratch op_params[1]
static constexpr int GGML_CUDA_CONVERT_TYPE_MMQ_FEW_D4       = (int) GGML_TYPE_COUNT + 1;
static constexpr int GGML_CUDA_CONVERT_TYPE_MMQ_FEW_DS4      = (int) GGML_TYPE_COUNT + 2;
static constexpr int GGML_CUDA_CONVERT_TYPE_MMQ_FEW_NVFP4_D4 = (int) GGML_TYPE_COUNT + 3;

static inline ggml_tensor * ggml_cuda_convert_scratch_any(const ggml_tensor * producer) {
    if ((producer->op != GGML_OP_MUL && producer->op != GGML_OP_GLU && producer->op != GGML_OP_ADD) || producer->extra == nullptr) {
        return nullptr;
    }
    ggml_tensor * scratch = (ggml_tensor *) producer->extra;
    GGML_ASSERT(scratch->op == GGML_OP_NONE && scratch->type == GGML_TYPE_I8 && scratch->extra == producer);
    return scratch;
}

// Persistent consumer hint encoded in scratch->name as "cs:<ds_layout>:<min_ncols>:<max_ncols>:<allow_mmvq>"
// where ds_layout is 0 (none), 1 (D4), 2 (DS4), or 3 (NVFP4 D4).
static inline void ggml_cuda_convert_scratch_set_hint(ggml_tensor * scratch, int ds_layout, int min_ncols, int max_ncols, bool allow_mmvq) {
    snprintf(scratch->name, sizeof(scratch->name), "cs:%d:%d:%d:%d", ds_layout, min_ncols, max_ncols, allow_mmvq ? 1 : 0);
}

static inline void ggml_cuda_convert_scratch_get_hint(const ggml_tensor * scratch, int & ds_layout, int & min_ncols, int & max_ncols, bool & allow_mmvq) {
    ds_layout  = 0;
    min_ncols  = 0;
    max_ncols  = 0;
    allow_mmvq = true;
    const char * s = scratch->name;
    if (s[0] != 'c' || s[1] != 's' || s[2] != ':') {
        return;
    }
    ds_layout = s[3] - '0';
    if (s[4] != ':') {
        ds_layout = 0;
        return;
    }
    int p = 5;
    int v = 0;
    while (s[p] >= '0' && s[p] <= '9') {
        v = v * 10 + (s[p] - '0');
        ++p;
    }
    min_ncols = v;
    if (s[p] != ':') {
        ds_layout = 0;
        return;
    }
    ++p;
    v = 0;
    while (s[p] >= '0' && s[p] <= '9') {
        v = v * 10 + (s[p] - '0');
        ++p;
    }
    max_ncols = v;
    if (s[p] == ':' && (s[p + 1] == '0' || s[p + 1] == '1')) {
        allow_mmvq = (s[p + 1] == '1');
    }
}

// [TAG_CONVERT_SCRATCH] reserve the converted copy of producer outputs read by quantized matmuls (called from graph_optimize)
void ggml_cuda_convert_add_scratch(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] the rows of src1 as type, written by its producer in this evaluation, or nullptr
const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type);

// [TAG_CONVERT_SCRATCH] the rows of src1 in mmq_few q8_1 layout (ds_layout: 1=D4, 2=DS4, 3=NVFP4 D4), or nullptr
const void * ggml_cuda_convert_lookup_mmq_few(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int ds_layout);

// move MUL_MATs on one src1 together for MMVQ groups, return whether groups exist (called from graph_optimize)
bool ggml_cuda_fusion_reorder_mul_mat_vec_q(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph);
