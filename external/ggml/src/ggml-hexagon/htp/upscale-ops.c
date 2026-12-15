#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"

struct htp_upscale_context {
    struct htp_ops_context * octx;
    float scale[4];
    uint64_t total_rows;
};

static inline uint32_t upscale_index(
        uint32_t index,
        float scale,
        uint32_t limit) {

    // Match GGML CPU nearest-neighbour coordinate mapping.
    const uint64_t mapped =
        (uint64_t) ((float) index / scale);

    // Protect against floating-point boundary rounding.
    return mapped < limit ?
        (uint32_t) mapped : limit - 1;
}

static void upscale_worker(
        unsigned int nth,
        unsigned int ith,
        void * data) {

    const struct htp_upscale_context * ct = data;
    const struct htp_tensor * src = ct->octx->src[0];
    const struct htp_tensor * dst = ct->octx->dst;

    const uint64_t begin =
        ct->total_rows * ith / nth;

    const uint64_t end =
        ct->total_rows * (ith + 1) / nth;

    for (uint64_t row = begin; row < end; ++row) {

        const uint32_t i1 = row % dst->ne[1];

        const uint32_t i2 =
            (row / dst->ne[1]) % dst->ne[2];

        const uint32_t i3 =
            row / ((uint64_t) dst->ne[1] * dst->ne[2]);

        const uint32_t s1 =
            upscale_index(i1, ct->scale[1], src->ne[1]);

        const uint32_t s2 =
            upscale_index(i2, ct->scale[2], src->ne[2]);

        const uint32_t s3 =
            upscale_index(i3, ct->scale[3], src->ne[3]);

        const uint8_t * in = (const uint8_t *) src->data
            + (size_t) s1 * src->nb[1]
            + (size_t) s2 * src->nb[2]
            + (size_t) s3 * src->nb[3];

        uint8_t * out = (uint8_t *) dst->data
            + (size_t) i1 * dst->nb[1]
            + (size_t) i2 * dst->nb[2]
            + (size_t) i3 * dst->nb[3];

        // Fast path: width unchanged and contiguous input.
        if (src->ne[0] == dst->ne[0] &&
            src->nb[0] == sizeof(float)) {

            memcpy(out, in,
                (size_t) dst->ne[0] * sizeof(float));

            continue;
        }

        // Fast path for integer horizontal expansion.
        if (dst->ne[0] >= src->ne[0] &&
            dst->ne[0] % src->ne[0] == 0) {

            const uint32_t repeat =
                dst->ne[0] / src->ne[0];

            for (uint32_t x = 0; x < src->ne[0]; ++x) {

                uint32_t value;

                memcpy(&value,
                    in + (size_t) x * src->nb[0],
                    sizeof(value));

                for (uint32_t r = 0; r < repeat; ++r) {
                    memcpy(
                        out + ((size_t) x * repeat + r)
                            * sizeof(value),
                        &value, sizeof(value));
                }
            }

            continue;
        }

        // General nearest-neighbour mapping.
        for (uint32_t x = 0; x < dst->ne[0]; ++x) {

            const uint32_t sx =
                upscale_index(x, ct->scale[0], src->ne[0]);

            memcpy(
                out + (size_t) x * sizeof(float),
                in + (size_t) sx * src->nb[0],
                sizeof(float));
        }
    }
}

int op_upscale(struct htp_ops_context * octx) {

    const struct htp_tensor * src = octx->src[0];
    const struct htp_tensor * dst = octx->dst;

    if (!src || !dst) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (src->type != HTP_TYPE_F32 ||
        dst->type != HTP_TYPE_F32 ||
        octx->op_params[0] != 0) {

        return HTP_STATUS_NO_SUPPORT;
    }

    struct htp_upscale_context ct = {
        .octx = octx,
    };

    uint64_t stride = sizeof(float);

    for (int i = 0; i < 4; ++i) {

        if (!src->ne[i] || !dst->ne[i]) {
            return HTP_STATUS_INVAL_PARAMS;
        }

        if (dst->ne[i] > 1 && dst->nb[i] != stride) {
            return HTP_STATUS_NO_SUPPORT;
        }

        ct.scale[i] =
            (float) dst->ne[i] / src->ne[i];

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
        upscale_worker,
        &ct,
        threads);

    return HTP_STATUS_OK;
}
