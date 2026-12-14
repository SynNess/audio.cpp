#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"

struct htp_concat_context {
    struct htp_ops_context * octx;
    uint32_t dim;
    uint32_t type_size;
    uint64_t total_rows;
};

static void concat_copy_row(
        uint8_t * dst,
        const uint8_t * src,
        uint32_t count,
        uint32_t dst_stride,
        uint32_t src_stride,
        uint32_t type_size) {

    if (dst_stride == type_size &&
        src_stride == type_size) {
        memcpy(dst, src, (size_t) count * type_size);
        return;
    }

    for (uint32_t i = 0; i < count; ++i) {
        memcpy(dst + (size_t) i * dst_stride,
               src + (size_t) i * src_stride,
               type_size);
    }
}

static void concat_worker(
        unsigned int nth,
        unsigned int ith,
        void * data) {

    const struct htp_concat_context * ct = data;
    const struct htp_tensor * a = ct->octx->src[0];
    const struct htp_tensor * b = ct->octx->src[1];
    const struct htp_tensor * dst = ct->octx->dst;

    const uint64_t begin = ct->total_rows * ith / nth;
    const uint64_t end = ct->total_rows * (ith + 1) / nth;

    for (uint64_t row = begin; row < end; ++row) {

        uint32_t idx[4] = {
            0,
            row % dst->ne[1],
            (row / dst->ne[1]) % dst->ne[2],
            row / ((uint64_t) dst->ne[1] * dst->ne[2])
        };

        uint8_t * out = (uint8_t *) dst->data
            + (size_t) idx[1] * dst->nb[1]
            + (size_t) idx[2] * dst->nb[2]
            + (size_t) idx[3] * dst->nb[3];

        if (ct->dim == 0) {
            const uint8_t * pa = (const uint8_t *) a->data
                + (size_t) idx[1] * a->nb[1]
                + (size_t) idx[2] * a->nb[2]
                + (size_t) idx[3] * a->nb[3];

            const uint8_t * pb = (const uint8_t *) b->data
                + (size_t) idx[1] * b->nb[1]
                + (size_t) idx[2] * b->nb[2]
                + (size_t) idx[3] * b->nb[3];

            concat_copy_row(
                out, pa, a->ne[0],
                dst->nb[0], a->nb[0], ct->type_size);

            concat_copy_row(
                out + (size_t) a->ne[0] * dst->nb[0],
                pb, b->ne[0],
                dst->nb[0], b->nb[0], ct->type_size);

        } else {
            const struct htp_tensor * src = a;

            if (idx[ct->dim] >= a->ne[ct->dim]) {
                idx[ct->dim] -= a->ne[ct->dim];
                src = b;
            }

            const uint8_t * in = (const uint8_t *) src->data
                + (size_t) idx[1] * src->nb[1]
                + (size_t) idx[2] * src->nb[2]
                + (size_t) idx[3] * src->nb[3];

            concat_copy_row(
                out, in, dst->ne[0],
                dst->nb[0], src->nb[0], ct->type_size);
        }
    }
}

int op_concat(struct htp_ops_context * octx) {
    const struct htp_tensor * a = octx->src[0];
    const struct htp_tensor * b = octx->src[1];
    const struct htp_tensor * dst = octx->dst;

    if (!a || !b || !dst) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const int32_t dim = octx->op_params[0];

    if (dim < 0 || dim >= 4) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (a->type != b->type || a->type != dst->type) {
        return HTP_STATUS_NO_SUPPORT;
    }

    uint32_t type_size;

    switch (a->type) {
        case HTP_TYPE_F32: type_size = 4; break;
        case HTP_TYPE_F16: type_size = 2; break;
        default: return HTP_STATUS_NO_SUPPORT;
    }

    for (int i = 0; i < 4; ++i) {
        if (!a->ne[i] || !b->ne[i]) {
            return HTP_STATUS_INVAL_PARAMS;
        }

        if (i == dim) {
            if ((uint64_t) dst->ne[i] !=
                (uint64_t) a->ne[i] + b->ne[i]) {
                return HTP_STATUS_INVAL_PARAMS;
            }
        } else {
            if (a->ne[i] != b->ne[i] ||
                dst->ne[i] != a->ne[i]) {
                return HTP_STATUS_INVAL_PARAMS;
            }
        }
    }

    uint64_t stride = type_size;

    for (int i = 0; i < 4; ++i) {
        if (dst->ne[i] > 1 && dst->nb[i] != stride) {
            return HTP_STATUS_NO_SUPPORT;
        }
        stride *= dst->ne[i];
    }

    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return HTP_STATUS_OK;
    }

    const uint64_t rows =
        (uint64_t) dst->ne[1] *
        dst->ne[2] *
        dst->ne[3];

    uint32_t threads = octx->n_threads;

    if (threads > rows) {
        threads = (uint32_t) rows;
    }

    if (!threads) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    struct htp_concat_context ct = {
        .octx = octx,
        .dim = (uint32_t) dim,
        .type_size = type_size,
        .total_rows = rows,
    };

    worker_pool_run_func(
        octx->ctx->worker_pool,
        concat_worker,
        &ct,
        threads);

    return HTP_STATUS_OK;
}
