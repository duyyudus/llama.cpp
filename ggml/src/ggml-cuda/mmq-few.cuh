#pragma once

#include "common-context.cuh"

#include "mm.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// fusion: only the scalar weight scale of an NVFP4 or F8_E4M3 src0 (x_scale) and the requested src1 precision of the MUL_MAT, applied in the write-back.
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

static constexpr int MMQ_FEW_MAX_GROUP_SIZE = 8; // max. MUL_MATs per few-row group

// whether few-row groups have a kernel for this weight type on this GPU
bool ggml_cuda_mul_mat_q_few_group_supported(ggml_type type, int cc);

// whether a MUL_MAT that ggml_cuda_should_use_mmq_few accepts can be in a group, by its batch size and src1 precision
bool ggml_cuda_mul_mat_q_few_groupable(const ggml_tensor * dst, int cc);

// n MUL_MATs on one contiguous 2D F32 src1: src1 is quantized once and all MUL_MATs run in one launch. Scalar weight scales are applied.
void ggml_cuda_mul_mat_q_few_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n);
