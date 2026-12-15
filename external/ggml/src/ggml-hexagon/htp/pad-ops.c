#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"

struct htp_pad_context {
    struct htp_ops_context * octx;
    uint32_t left[4];
    uint32_t type_size;
    uint64_t total_rows;
};

static void pad_worker(
        unsigned int nth,
        unsigned int ith,
        void * data) {

    const struct htp_pad_context * ct = data;
    const struct htp_tensor * src = ct->octx->src[0];
    const struct htp_tensor * dst = ct->octx->dst;

    const uint64_t begin = ct->total_rows * ith / nth;
    const uint64_t end = ct->total_rows * (ith + 1) / nth;

    const size_t row_bytes =
        (size_t) dst->ne[0] * ct->type_size;

    for (uint64_t row = begin; row < end; ++row) {

        const uint32_t i1 = row % dst->ne[1];
        const uint32_t i2 =
            (row / dst->ne[1]) % dst->ne[2];
        const uint32_t i3 =
            row / ((uint64_t) dst->ne[1] * dst->ne[2]);

        uint8_t * out = (uint8_t *) dst->data
            + (size_t) i1 * dst->nb[1]
            + (size_t) i2 * dst->nb[2]
            + (size_t) i3 * dst->nb[3];

        const int64_t s1 = (int64_t) i1 - ct->left[1];
        const int64_t s2 = (int64_t) i2 - ct->left[2];
        const int64_t s3 = (int64_t) i3 - ct->left[3];

        if (s1 < 0 || s1 >= src->ne[1] ||
            s2 < 0 || s2 >= src->ne[2] ||
            s3 < 0 || s3 >= src->ne[3]) {

            memset(out, 0, row_bytes);
            continue;
        }

        const uint8_t * in = (const uint8_t *) src->data
            + (size_t) s1 * src->nb[1]
            + (size_t) s2 * src->nb[2]
            + (size_t) s3 * src->nb[3];

        const size_t left_bytes =
            (size_t) ct->left[0] * ct->type_size;

        const size_t copy_bytes =
            (size_t) src->ne[0] * ct->type_size;

        const size_t right_bytes =
            row_bytes - left_bytes - copy_bytes;

        memset(out, 0, left_bytes);

        if (src->nb[0] == ct->type_size) {
            memcpy(out + left_bytes, in, copy_bytes);
        } else {
            for (uint32_t i = 0; i < src->ne[0]; ++i) {
                memcpy(
                    out + left_bytes +
                        (size_t) i * ct->type_size,
                    in + (size_t) i * src->nb[0],
                    ct->type_size);
            }
        }

        memset(out + left_bytes + copy_bytes,
               0, right_bytes);
    }
}

int op_pad(struct htp_ops_context * octx) {

    const struct htp_tensor * src = octx->src[0];
    const struct htp_tensor * dst = octx->dst;

    if (!src || !dst) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (src->type != dst->type ||
        octx->op_params[8] != 0) {
        return HTP_STATUS_NO_SUPPORT;
    }

    uint32_t type_size;

    switch (src->type) {
        case HTP_TYPE_F32: type_size = 4; break;
        case HTP_TYPE_F16: type_size = 2; break;
        default: return HTP_STATUS_NO_SUPPORT;
    }

    struct htp_pad_context ct = {
        .octx = octx,
        .type_size = type_size,
    };

    uint64_t stride = type_size;

    for (int i = 0; i < 4; ++i) {

        const int32_t left = octx->op_params[2 * i];
        const int32_t right = octx->op_params[2 * i + 1];

        if (left < 0 || right < 0) {
            return HTP_STATUS_NO_SUPPORT;
        }

        if (!src->ne[i] || !dst->ne[i]) {
            return HTP_STATUS_INVAL_PARAMS;
        }

        if ((uint64_t) dst->ne[i] !=
            (uint64_t) src->ne[i] + left + right) {
            return HTP_STATUS_INVAL_PARAMS;
        }

        if (dst->ne[i] > 1 && dst->nb[i] != stride) {
            return HTP_STATUS_NO_SUPPORT;
        }

        ct.left[i] = (uint32_t) left;
        stride *= dst->ne[i];
    }

    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return HTP_STATUS_OK;
    }

    ct.total_rows =
        (uint64_t) dst->ne[1] *
        dst->ne[2] *
        dst->ne[3];

    uint32_t threads = octx->n_threads;

    if (threads > ct.total_rows) {
        threads = (uint32_t) ct.total_rows;
    }

    if (!threads) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    worker_pool_run_func(
        octx->ctx->worker_pool,
        pad_worker,
        &ct,
        threads);

    return HTP_STATUS_OK;
}
