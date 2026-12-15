#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"

struct htp_im2col_context {
    struct htp_ops_context * octx;
    int64_t iw, ih, ic, batches;
    int64_t kw, kh, ow, oh;
    int32_t s0, s1, p0, p1, d0, d1;
    bool is_2d;
    uint32_t dst_size;
    uint64_t total_rows;
};

static void im2col_worker(
        unsigned int nth,
        unsigned int ith,
        void * data) {

    const struct htp_im2col_context * ct = data;
    const struct htp_tensor * src = ct->octx->src[1];
    const struct htp_tensor * dst = ct->octx->dst;

    const uint64_t begin = ct->total_rows * ith / nth;
    const uint64_t end = ct->total_rows * (ith + 1) / nth;

    const size_t batch_stride =
        ct->is_2d ? src->nb[3] : src->nb[2];

    const size_t channel_stride =
        ct->is_2d ? src->nb[2] : src->nb[1];

    for (uint64_t row = begin; row < end; ++row) {

        const int64_t ox = row % ct->ow;
        const int64_t oy = (row / ct->ow) % ct->oh;
        const int64_t batch = row / (ct->ow * ct->oh);

        uint8_t * out = (uint8_t *) dst->data
            + row * dst->ne[0] * ct->dst_size;

        for (int64_t c = 0; c < ct->ic; ++c) {

            const uint8_t * plane =
                (const uint8_t *) src->data
                + batch * batch_stride
                + c * channel_stride;

            for (int64_t ky = 0; ky < ct->kh; ++ky) {
                const int64_t iy =
                    oy * ct->s1 + ky * ct->d1 - ct->p1;

                for (int64_t kx = 0; kx < ct->kw; ++kx) {
                    const int64_t ix =
                        ox * ct->s0 + kx * ct->d0 - ct->p0;

                    if (ix < 0 || ix >= ct->iw ||
                        iy < 0 || iy >= ct->ih) {

                        memset(out, 0, ct->dst_size);

                    } else {
                        const uint8_t * in = plane
                            + ix * src->nb[0]
                            + (ct->is_2d ? iy * src->nb[1] : 0);

                        if (src->type == dst->type) {
                            memcpy(out, in, ct->dst_size);
                        } else {
                            float value;
                            memcpy(&value, in, sizeof(value));

                            __fp16 half = (__fp16) value;
                            memcpy(out, &half, sizeof(half));
                        }
                    }

                    out += ct->dst_size;
                }
            }
        }
    }
}

int op_im2col(struct htp_ops_context * octx) {

    const struct htp_tensor * kernel = octx->src[0];
    const struct htp_tensor * src = octx->src[1];
    const struct htp_tensor * dst = octx->dst;

    if (!kernel || !src || !dst) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (dst->type == HTP_TYPE_F16) {
        if (kernel->type != HTP_TYPE_F16 ||
            (src->type != HTP_TYPE_F16 &&
             src->type != HTP_TYPE_F32)) {
            return HTP_STATUS_NO_SUPPORT;
        }
    } else if (dst->type == HTP_TYPE_F32) {
        if (src->type != HTP_TYPE_F32) {
            return HTP_STATUS_NO_SUPPORT;
        }
    } else {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (octx->op_params[6] != 0 &&
        octx->op_params[6] != 1) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const bool is_2d = octx->op_params[6] == 1;

    struct htp_im2col_context ct = {
        .octx = octx,
        .is_2d = is_2d,
        .iw = src->ne[0],
        .ih = is_2d ? src->ne[1] : 1,
        .ic = is_2d ? src->ne[2] : src->ne[1],
        .batches = is_2d ? src->ne[3] : src->ne[2],
        .kw = kernel->ne[0],
        .kh = is_2d ? kernel->ne[1] : 1,
        .ow = dst->ne[1],
        .oh = is_2d ? dst->ne[2] : 1,
        .s0 = octx->op_params[0],
        .s1 = is_2d ? octx->op_params[1] : 1,
        .p0 = octx->op_params[2],
        .p1 = is_2d ? octx->op_params[3] : 0,
        .d0 = octx->op_params[4],
        .d1 = is_2d ? octx->op_params[5] : 1,
        .dst_size = dst->type == HTP_TYPE_F16 ? 2 : 4,
    };

    if (ct.s0 <= 0 || ct.s1 <= 0 ||
        ct.d0 <= 0 || ct.d1 <= 0 ||
        ct.p0 < 0 || ct.p1 < 0 ||
        ct.iw <= 0 || ct.ih <= 0 ||
        ct.ic <= 0 || ct.batches <= 0 ||
        ct.kw <= 0 || ct.kh <= 0 ||
        ct.ow <= 0 || ct.oh <= 0) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const int64_t channels =
        is_2d ? kernel->ne[2] : kernel->ne[1];

    if (channels != ct.ic ||
        dst->ne[0] != ct.ic * ct.kh * ct.kw ||
        dst->ne[2] != (is_2d ? ct.oh : ct.batches) ||
        dst->ne[3] != (is_2d ? ct.batches : 1) ||
        (!is_2d && src->ne[3] != 1)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const int64_t width =
        ct.iw + 2LL * ct.p0 -
        ct.d0 * (ct.kw - 1) - 1;

    const int64_t height =
        ct.ih + 2LL * ct.p1 -
        ct.d1 * (ct.kh - 1) - 1;

    if (width < 0 || height < 0 ||
        ct.ow != width / ct.s0 + 1 ||
        ct.oh != height / ct.s1 + 1) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    uint64_t stride = ct.dst_size;

    for (int i = 0; i < 4; ++i) {
        if (!dst->ne[i] ||
            (dst->ne[i] > 1 && dst->nb[i] != stride)) {
            return HTP_STATUS_NO_SUPPORT;
        }
        stride *= dst->ne[i];
    }

    if (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE) {
        return HTP_STATUS_OK;
    }

    ct.total_rows =
        (uint64_t) ct.batches * ct.oh * ct.ow;

    uint32_t threads = octx->n_threads;

    if (threads > ct.total_rows) {
        threads = (uint32_t) ct.total_rows;
    }

    if (!threads) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    worker_pool_run_func(
        octx->ctx->worker_pool,
        im2col_worker,
        &ct,
        threads);

    return HTP_STATUS_OK;
}
