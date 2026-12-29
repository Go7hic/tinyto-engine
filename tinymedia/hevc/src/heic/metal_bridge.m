// Pure Objective-C Metal compute bridge for tinymedia-hevc hybrid GPU acceleration.
// Uses only Apple system frameworks (Metal, Foundation) and unified shared memory
// (MTLResourceStorageModeShared) with pooled per-slot buffers for concurrent frames.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <pthread.h>

typedef struct {
    uint32_t src_w, src_h, padded_w, padded_h;
    uint32_t coarse_w, coarse_h;
    uint32_t cols32, rows32, cols16, rows16, cols8, rows8;
    int32_t  b_weight, num_refs, radius_px, _pad;
} MeParams;

typedef struct {
    uint32_t w, h, need_next;
    float    absorb;
    uint32_t y_off, cb_off, cr_off, _pad;
} Ssim2YuvParams;

typedef struct {
    uint32_t w, h, need_next;
    float    absorb;
} Ssim2LinParams;

typedef struct {
    uint32_t w, h, num_planes, plane_stride;
    float    mi1, mi3, mi5;
    float    mp1, mp3, mp5;
    uint32_t _pad0, _pad1;
} Ssim2BlurParams;

typedef struct {
    uint32_t len, need_edge, need_ssim, out_offset;
} Ssim2ReduceParams;

#define MAX_SLOTS 6
#define SSIM2_GROUPS 64
#define SSIM2_MAX_SCALES 6

typedef struct {
    id<MTLBuffer> in_yuv;
    id<MTLBuffer> partials;
    id<MTLBuffer> x[3];
    id<MTLBuffer> y[3];
    id<MTLBuffer> mx;
    id<MTLBuffer> my;
    id<MTLBuffer> xy;
    id<MTLBuffer> tmp[3];
    id<MTLBuffer> lin_a[2];
    id<MTLBuffer> lin_b[2];
    size_t cap_yuv;
    size_t cap_plane;
    size_t cap_lin0;
    size_t cap_lin1;
} Ssim2Slot;

typedef struct {
    id<MTLBuffer> src;
    id<MTLBuffer> ref0;
    id<MTLBuffer> ref1;
    id<MTLBuffer> c_src;
    id<MTLBuffer> c_ref0;
    id<MTLBuffer> c_ref1;
    id<MTLBuffer> out32;
    id<MTLBuffer> out16;
    id<MTLBuffer> out8;
    size_t cap_src;
    size_t cap_ref0;
    size_t cap_ref1;
    size_t cap_c_src;
    size_t cap_c_ref0;
    size_t cap_c_ref1;
    size_t cap_out32;
    size_t cap_out16;
    size_t cap_out8;
    int in_use;
} MetalSlot;

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso_down4;
    id<MTLComputePipelineState> pso_me16;
    id<MTLComputePipelineState> pso_me32;
    id<MTLComputePipelineState> pso_me8;
    id<MTLComputePipelineState> pso_s2_yuv;
    id<MTLComputePipelineState> pso_s2_lin;
    id<MTLComputePipelineState> pso_s2_bh;
    id<MTLComputePipelineState> pso_s2_bv;
    id<MTLComputePipelineState> pso_s2_edge;
    id<MTLComputePipelineState> pso_s2_ssim;
    pthread_mutex_t lock;
    pthread_cond_t cv;
    pthread_mutex_t s2_lock;
    MetalSlot slots[MAX_SLOTS];
    Ssim2Slot s2_slot;
    int initialized;
    int ready;
    int s2_ready;
} MetalContext;

static MetalContext g_ctx;
static pthread_mutex_t g_init_lock = PTHREAD_MUTEX_INITIALIZER;

int32_t tinymedia_metal_init(const char *msl_src, const char *ssim2_msl_src) {
    pthread_mutex_lock(&g_init_lock);
    if (g_ctx.initialized) {
        int32_t ready = g_ctx.ready;
        pthread_mutex_unlock(&g_init_lock);
        return ready;
    }
    g_ctx.initialized = 1;
    pthread_mutex_init(&g_ctx.lock, NULL);
    pthread_cond_init(&g_ctx.cv, NULL);
    pthread_mutex_init(&g_ctx.s2_lock, NULL);
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev && msl_src) {
            NSError *err = nil;
            NSString *src = [NSString stringWithUTF8String:msl_src];
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            opts.fastMathEnabled = YES;
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
            if (lib) {
                id<MTLFunction> f_down4 = [lib newFunctionWithName:@"me_downsample_4x"];
                id<MTLFunction> f_me16  = [lib newFunctionWithName:@"me_16x16_full"];
                id<MTLFunction> f_me32  = [lib newFunctionWithName:@"me_32x32_refine"];
                id<MTLFunction> f_me8   = [lib newFunctionWithName:@"me_8x8_refine"];
                if (f_down4 && f_me16 && f_me32 && f_me8) {
                    g_ctx.pso_down4 = [dev newComputePipelineStateWithFunction:f_down4 error:&err];
                    g_ctx.pso_me16  = [dev newComputePipelineStateWithFunction:f_me16  error:&err];
                    g_ctx.pso_me32  = [dev newComputePipelineStateWithFunction:f_me32  error:&err];
                    g_ctx.pso_me8   = [dev newComputePipelineStateWithFunction:f_me8   error:&err];
                    g_ctx.queue     = [dev newCommandQueue];
                    if (g_ctx.pso_down4 && g_ctx.pso_me16 && g_ctx.pso_me32 && g_ctx.pso_me8 && g_ctx.queue) {
                        g_ctx.device = dev;
                        g_ctx.ready = 1;
                    }
                }
            }
            if (g_ctx.ready && ssim2_msl_src) {
                NSError *s2_err = nil;
                NSString *s2_src = [NSString stringWithUTF8String:ssim2_msl_src];
                MTLCompileOptions *s2_opts = [[MTLCompileOptions alloc] init];
                // Strict IEEE-754 math to match CPU SSIMULACRA2 precision.
                s2_opts.fastMathEnabled = NO;
                id<MTLLibrary> s2_lib = [dev newLibraryWithSource:s2_src options:s2_opts error:&s2_err];
                if (s2_lib) {
                    id<MTLFunction> f_yuv  = [s2_lib newFunctionWithName:@"ssim2_yuv420_to_scale0"];
                    id<MTLFunction> f_lin  = [s2_lib newFunctionWithName:@"ssim2_linear_to_xyb_and_down2"];
                    id<MTLFunction> f_tr   = [s2_lib newFunctionWithName:@"ssim2_transpose"];
                    id<MTLFunction> f_bv   = [s2_lib newFunctionWithName:@"ssim2_blur_vert"];
                    id<MTLFunction> f_edge = [s2_lib newFunctionWithName:@"ssim2_edge_and_moments"];
                    id<MTLFunction> f_ssim = [s2_lib newFunctionWithName:@"ssim2_ssim_reduce"];
                    if (f_yuv && f_lin && f_tr && f_bv && f_edge && f_ssim) {
                        g_ctx.pso_s2_yuv  = [dev newComputePipelineStateWithFunction:f_yuv  error:&s2_err];
                        g_ctx.pso_s2_lin  = [dev newComputePipelineStateWithFunction:f_lin  error:&s2_err];
                        g_ctx.pso_s2_bh   = [dev newComputePipelineStateWithFunction:f_tr   error:&s2_err];
                        g_ctx.pso_s2_bv   = [dev newComputePipelineStateWithFunction:f_bv   error:&s2_err];
                        g_ctx.pso_s2_edge = [dev newComputePipelineStateWithFunction:f_edge error:&s2_err];
                        g_ctx.pso_s2_ssim = [dev newComputePipelineStateWithFunction:f_ssim error:&s2_err];
                        if (g_ctx.pso_s2_yuv && g_ctx.pso_s2_lin && g_ctx.pso_s2_bh
                            && g_ctx.pso_s2_bv && g_ctx.pso_s2_edge && g_ctx.pso_s2_ssim) {
                            g_ctx.s2_ready = 1;
                        }
                    }
                }
            }
        }
    }
    int32_t ready = g_ctx.ready;
    pthread_mutex_unlock(&g_init_lock);
    return ready;
}

static MetalSlot *acquire_slot(void) {
    pthread_mutex_lock(&g_ctx.lock);
    for (;;) {
        for (int i = 0; i < MAX_SLOTS; ++i) {
            if (!g_ctx.slots[i].in_use) {
                g_ctx.slots[i].in_use = 1;
                pthread_mutex_unlock(&g_ctx.lock);
                return &g_ctx.slots[i];
            }
        }
        pthread_cond_wait(&g_ctx.cv, &g_ctx.lock);
    }
}

static void release_slot(MetalSlot *slot) {
    pthread_mutex_lock(&g_ctx.lock);
    slot->in_use = 0;
    pthread_cond_signal(&g_ctx.cv);
    pthread_mutex_unlock(&g_ctx.lock);
}

static int ensure_buf(id<MTLBuffer> __strong *buf, size_t *cap, size_t needed) {
    if (needed == 0) needed = 16;
    if (*cap >= needed && *buf != nil) return 1;
    size_t alloc_sz = (needed + 4095) & ~(size_t)4095;
    id<MTLBuffer> b = [g_ctx.device newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
    if (!b) return 0;
    *buf = b;
    *cap = alloc_sz;
    return 1;
}

static int32_t run_me(
    const uint8_t *src, uint32_t src_w, uint32_t src_h,
    uint32_t padded_w, uint32_t padded_h,
    const uint8_t *ref0, const uint8_t *ref1,
    int32_t b_weight, int32_t num_refs, int32_t radius_px,
    int16_t *out32, int16_t *out16, int16_t *out8)
{
    if (!g_ctx.ready) return 0;
    if (!src || !ref0 || (num_refs == 2 && !ref1) || !out32 || !out16 || !out8) return 0;

    @autoreleasepool {
        MetalSlot *slot = acquire_slot();
        size_t src_bytes = (size_t)src_w * (size_t)src_h;
        size_t ref_bytes = (size_t)padded_w * (size_t)padded_h;
        uint32_t cw = src_w / 4;
        uint32_t ch = src_h / 4;
        size_t coarse_bytes = (size_t)(cw > 0 ? cw : 1) * (size_t)(ch > 0 ? ch : 1);
        uint32_t cols32 = (padded_w + 31) / 32;
        uint32_t rows32 = (padded_h + 31) / 32;
        uint32_t cols16 = (padded_w + 15) / 16;
        uint32_t rows16 = (padded_h + 15) / 16;
        uint32_t cols8  = (padded_w + 7)  / 8;
        uint32_t rows8  = (padded_h + 7)  / 8;
        size_t out32_bytes = (size_t)cols32 * rows32 * 16;
        size_t out16_bytes = (size_t)cols16 * rows16 * 16;
        size_t out8_bytes  = (size_t)cols8  * rows8  * 16;

        int ok = ensure_buf(&slot->src, &slot->cap_src, src_bytes)
              && ensure_buf(&slot->ref0, &slot->cap_ref0, ref_bytes)
              && ensure_buf(&slot->ref1, &slot->cap_ref1, ref_bytes)
              && ensure_buf(&slot->c_src, &slot->cap_c_src, coarse_bytes)
              && ensure_buf(&slot->c_ref0, &slot->cap_c_ref0, coarse_bytes)
              && ensure_buf(&slot->c_ref1, &slot->cap_c_ref1, coarse_bytes)
              && ensure_buf(&slot->out32, &slot->cap_out32, out32_bytes)
              && ensure_buf(&slot->out16, &slot->cap_out16, out16_bytes)
              && ensure_buf(&slot->out8, &slot->cap_out8, out8_bytes);
        if (!ok) {
            release_slot(slot);
            return 0;
        }

        memcpy(slot->src.contents, src, src_bytes);
        memcpy(slot->ref0.contents, ref0, ref_bytes);
        if (num_refs == 2) {
            memcpy(slot->ref1.contents, ref1, ref_bytes);
        }

        MeParams params = {
            src_w, src_h, padded_w, padded_h,
            cw, ch,
            cols32, rows32, cols16, rows16, cols8, rows8,
            b_weight, num_refs, radius_px, 0
        };

        id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        if (cw > 0 && ch > 0) {
            [enc setComputePipelineState:g_ctx.pso_down4];
            MTLSize grid_c = MTLSizeMake(cw, ch, 1);
            MTLSize tg_c = MTLSizeMake(16, 16, 1);

            uint32_t dims_src[4] = { src_w, src_h, src_w, cw };
            [enc setBuffer:slot->src offset:0 atIndex:0];
            [enc setBuffer:slot->c_src offset:0 atIndex:1];
            [enc setBytes:dims_src length:sizeof(dims_src) atIndex:2];
            [enc dispatchThreads:grid_c threadsPerThreadgroup:tg_c];

            uint32_t dims_ref[4] = { src_w, src_h, padded_w, cw };
            [enc setBuffer:slot->ref0 offset:0 atIndex:0];
            [enc setBuffer:slot->c_ref0 offset:0 atIndex:1];
            [enc setBytes:dims_ref length:sizeof(dims_ref) atIndex:2];
            [enc dispatchThreads:grid_c threadsPerThreadgroup:tg_c];

            if (num_refs == 2) {
                [enc setBuffer:slot->ref1 offset:0 atIndex:0];
                [enc setBuffer:slot->c_ref1 offset:0 atIndex:1];
                [enc setBytes:dims_ref length:sizeof(dims_ref) atIndex:2];
                [enc dispatchThreads:grid_c threadsPerThreadgroup:tg_c];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        [enc setComputePipelineState:g_ctx.pso_me16];
        [enc setBuffer:slot->src offset:0 atIndex:0];
        [enc setBuffer:slot->ref0 offset:0 atIndex:1];
        [enc setBuffer:(num_refs == 2 ? slot->ref1 : slot->ref0) offset:0 atIndex:2];
        [enc setBuffer:slot->c_src offset:0 atIndex:3];
        [enc setBuffer:slot->c_ref0 offset:0 atIndex:4];
        [enc setBuffer:(num_refs == 2 ? slot->c_ref1 : slot->c_ref0) offset:0 atIndex:5];
        [enc setBuffer:slot->out16 offset:0 atIndex:6];
        [enc setBytes:&params length:sizeof(params) atIndex:7];
        [enc dispatchThreads:MTLSizeMake(cols16, rows16, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:g_ctx.pso_me32];
        [enc setBuffer:slot->src offset:0 atIndex:0];
        [enc setBuffer:slot->ref0 offset:0 atIndex:1];
        [enc setBuffer:(num_refs == 2 ? slot->ref1 : slot->ref0) offset:0 atIndex:2];
        [enc setBuffer:slot->out16 offset:0 atIndex:3];
        [enc setBuffer:slot->out32 offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(cols32, rows32, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

        [enc setComputePipelineState:g_ctx.pso_me8];
        [enc setBuffer:slot->src offset:0 atIndex:0];
        [enc setBuffer:slot->ref0 offset:0 atIndex:1];
        [enc setBuffer:(num_refs == 2 ? slot->ref1 : slot->ref0) offset:0 atIndex:2];
        [enc setBuffer:slot->out16 offset:0 atIndex:3];
        [enc setBuffer:slot->out8 offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(cols8, rows8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        int status_ok = (cb.status == MTLCommandBufferStatusCompleted);
        if (status_ok) {
            memcpy(out32, slot->out32.contents, out32_bytes);
            memcpy(out16, slot->out16.contents, out16_bytes);
            memcpy(out8,  slot->out8.contents,  out8_bytes);
        }
        release_slot(slot);
        return status_ok ? 1 : 0;
    }
}

int32_t tinymedia_metal_estimate_bi(
    const uint8_t *src, uint32_t src_w, uint32_t src_h,
    uint32_t padded_w, uint32_t padded_h,
    const uint8_t *ref0, const uint8_t *ref1,
    int32_t b_weight, int32_t radius_px,
    int16_t *out32, int16_t *out16, int16_t *out8)
{
    return run_me(src, src_w, src_h, padded_w, padded_h, ref0, ref1, b_weight, 2, radius_px, out32, out16, out8);
}

int32_t tinymedia_metal_estimate_uni(
    const uint8_t *src, uint32_t src_w, uint32_t src_h,
    uint32_t padded_w, uint32_t padded_h,
    const uint8_t *ref0, int32_t radius_px,
    int16_t *out32, int16_t *out16, int16_t *out8)
{
    return run_me(src, src_w, src_h, padded_w, padded_h, ref0, NULL, 8, 1, radius_px, out32, out16, out8);
}

static int ensure_buf_private(id<MTLBuffer> __strong *buf, size_t *cap, size_t needed) {
    if (needed == 0) needed = 16;
    if (*cap >= needed && *buf != nil) return 1;
    size_t alloc_sz = (needed + 4095) & ~(size_t)4095;
    id<MTLBuffer> b = [g_ctx.device newBufferWithLength:alloc_sz options:MTLResourceStorageModePrivate];
    if (!b) return 0;
    *buf = b;
    *cap = alloc_sz;
    return 1;
}

static void copy_plane_strided(uint8_t *dst, const uint8_t *src, uint32_t w, uint32_t h, uint32_t stride) {
    if (stride == w) {
        memcpy(dst, src, (size_t)w * (size_t)h);
    } else {
        for (uint32_t r = 0; r < h; ++r) {
            memcpy(dst + (size_t)r * w, src + (size_t)r * stride, w);
        }
    }
}

// Compute all 6-scale SSIMULACRA2 averages on Metal GPU in a single command buffer.
// `needs[level * 3 + c]`: bit 0 = edge, bit 1 = ssim.
// `gauss9`: [mul_in[0..3], mul_prev[0..3], vert_mul_prev[0..3]].
// Writes `out_ssim[level * 6 + c * 2 + n]` and `out_edge[level * 12 + c * 4 + k]`.
int32_t tinymedia_metal_ssimulacra2_yuv420(
    const uint8_t *src_y, const uint8_t *src_cb, const uint8_t *src_cr,
    uint32_t src_y_stride, uint32_t src_c_stride,
    const uint8_t *rec_y, const uint8_t *rec_cb, const uint8_t *rec_cr,
    uint32_t rec_y_stride, uint32_t rec_c_stride,
    uint32_t w0, uint32_t h0,
    uint32_t total_scales,
    const uint8_t *needs,
    const float *gauss9,
    float absorb,
    double *out_ssim,
    double *out_edge)
{
    if (!g_ctx.ready || !g_ctx.s2_ready) return 0;
    if (w0 < 8 || h0 < 8 || total_scales == 0 || total_scales > SSIM2_MAX_SCALES) return 0;
    if (!src_y || !src_cb || !src_cr || !rec_y || !rec_cb || !rec_cr) return 0;
    if (!needs || !gauss9 || !out_ssim || !out_edge) return 0;

    pthread_mutex_lock(&g_ctx.s2_lock);
    int32_t result = 0;
    @autoreleasepool {
        Ssim2Slot *s = &g_ctx.s2_slot;
        uint32_t cw0 = w0 >> 1;
        uint32_t ch0 = h0 >> 1;
        size_t y_bytes = (size_t)w0 * (size_t)h0;
        size_t c_bytes = (size_t)cw0 * (size_t)ch0;
        size_t frame_bytes = y_bytes + 2 * c_bytes;
        size_t yuv_bytes = 2 * frame_bytes;
        size_t plane_bytes = (size_t)w0 * (size_t)h0 * sizeof(float);
        uint32_t w1 = (w0 + 1u) >> 1;
        uint32_t h1 = (h0 + 1u) >> 1;
        uint32_t w2 = (w1 + 1u) >> 1;
        uint32_t h2 = (h1 + 1u) >> 1;
        size_t lin0_bytes = (size_t)w1 * (size_t)h1 * 4 * sizeof(float);
        size_t lin1_bytes = (size_t)w2 * (size_t)h2 * 4 * sizeof(float);
        size_t partials_bytes = (size_t)SSIM2_MAX_SCALES * 3 * SSIM2_GROUPS * 6 * sizeof(float);

        int ok = ensure_buf(&s->in_yuv, &s->cap_yuv, yuv_bytes);
        if (ok && s->partials == nil) {
            s->partials = [g_ctx.device newBufferWithLength:partials_bytes options:MTLResourceStorageModeShared];
            ok = (s->partials != nil);
        }
        size_t plane_cap = s->cap_plane;
        if (ok && (plane_cap < plane_bytes || s->x[0] == nil)) {
            size_t alloc_sz = (plane_bytes + 4095) & ~(size_t)4095;
            ok = 1;
            for (int c = 0; c < 3 && ok; ++c) {
                s->x[c]   = [g_ctx.device newBufferWithLength:alloc_sz options:MTLResourceStorageModePrivate];
                s->y[c]   = [g_ctx.device newBufferWithLength:alloc_sz options:MTLResourceStorageModePrivate];
                s->tmp[c] = [g_ctx.device newBufferWithLength:alloc_sz options:MTLResourceStorageModePrivate];
                ok = (s->x[c] != nil && s->y[c] != nil && s->tmp[c] != nil);
            }
            if (ok) {
                s->mx = [g_ctx.device newBufferWithLength:alloc_sz options:MTLResourceStorageModePrivate];
                s->my = [g_ctx.device newBufferWithLength:alloc_sz options:MTLResourceStorageModePrivate];
                s->xy = [g_ctx.device newBufferWithLength:alloc_sz options:MTLResourceStorageModePrivate];
                ok = (s->mx != nil && s->my != nil && s->xy != nil);
            }
            if (ok) s->cap_plane = alloc_sz;
        }
        if (ok) {
            size_t cap0 = s->cap_lin0;
            ok = ensure_buf_private(&s->lin_a[0], &cap0, lin0_bytes);
            if (ok) {
                size_t cap0b = s->cap_lin0;
                ok = ensure_buf_private(&s->lin_b[0], &cap0b, lin0_bytes);
                if (ok) s->cap_lin0 = cap0;
            }
        }
        if (ok) {
            size_t cap1 = s->cap_lin1;
            ok = ensure_buf_private(&s->lin_a[1], &cap1, lin1_bytes);
            if (ok) {
                size_t cap1b = s->cap_lin1;
                ok = ensure_buf_private(&s->lin_b[1], &cap1b, lin1_bytes);
                if (ok) s->cap_lin1 = cap1;
            }
        }

        if (ok) {
            uint8_t *yuv_ptr = (uint8_t *)s->in_yuv.contents;
            uint32_t src_y_off  = 0;
            uint32_t src_cb_off = (uint32_t)y_bytes;
            uint32_t src_cr_off = (uint32_t)(y_bytes + c_bytes);
            uint32_t rec_y_off  = (uint32_t)frame_bytes;
            uint32_t rec_cb_off = (uint32_t)(frame_bytes + y_bytes);
            uint32_t rec_cr_off = (uint32_t)(frame_bytes + y_bytes + c_bytes);

            copy_plane_strided(yuv_ptr + src_y_off,  src_y,  w0,  h0,  src_y_stride);
            copy_plane_strided(yuv_ptr + src_cb_off, src_cb, cw0, ch0, src_c_stride);
            copy_plane_strided(yuv_ptr + src_cr_off, src_cr, cw0, ch0, src_c_stride);
            copy_plane_strided(yuv_ptr + rec_y_off,  rec_y,  w0,  h0,  rec_y_stride);
            copy_plane_strided(yuv_ptr + rec_cb_off, rec_cb, cw0, ch0, rec_c_stride);
            copy_plane_strided(yuv_ptr + rec_cr_off, rec_cr, cw0, ch0, rec_c_stride);

            id<MTLCommandBuffer> cb = [g_ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            uint32_t ws[SSIM2_MAX_SCALES];
            uint32_t hs[SSIM2_MAX_SCALES];
            uint32_t w = w0, h = h0;
            for (uint32_t level = 0; level < total_scales; ++level) {
                if (level > 0) {
                    w = (w + 1u) >> 1;
                    h = (h + 1u) >> 1;
                }
                ws[level] = w;
                hs[level] = h;
                uint32_t len = w * h;
                uint32_t more = (level + 1u < total_scales) ? 1u : 0u;
                uint32_t out_w = (w + 1u) >> 1;
                uint32_t out_h = (h + 1u) >> 1;

                if (level == 0) {
                    [enc setComputePipelineState:g_ctx.pso_s2_yuv];
                    Ssim2YuvParams p_src = { w, h, more, absorb, src_y_off, src_cb_off, src_cr_off, 0 };
                    [enc setBuffer:s->in_yuv offset:0 atIndex:0];
                    [enc setBuffer:s->x[0] offset:0 atIndex:1];
                    [enc setBuffer:s->x[1] offset:0 atIndex:2];
                    [enc setBuffer:s->x[2] offset:0 atIndex:3];
                    [enc setBuffer:s->lin_a[0] offset:0 atIndex:4];
                    [enc setBytes:&p_src length:sizeof(p_src) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(out_w, out_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                    Ssim2YuvParams p_rec = { w, h, more, absorb, rec_y_off, rec_cb_off, rec_cr_off, 0 };
                    [enc setBuffer:s->in_yuv offset:0 atIndex:0];
                    [enc setBuffer:s->y[0] offset:0 atIndex:1];
                    [enc setBuffer:s->y[1] offset:0 atIndex:2];
                    [enc setBuffer:s->y[2] offset:0 atIndex:3];
                    [enc setBuffer:s->lin_b[0] offset:0 atIndex:4];
                    [enc setBytes:&p_rec length:sizeof(p_rec) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(out_w, out_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                } else {
                    uint32_t cur_idx  = (level - 1u) & 1u;
                    uint32_t next_idx = level & 1u;
                    [enc setComputePipelineState:g_ctx.pso_s2_lin];
                    Ssim2LinParams lp = { w, h, more, absorb };
                    [enc setBuffer:s->lin_a[cur_idx] offset:0 atIndex:0];
                    [enc setBuffer:s->x[0] offset:0 atIndex:1];
                    [enc setBuffer:s->x[1] offset:0 atIndex:2];
                    [enc setBuffer:s->x[2] offset:0 atIndex:3];
                    [enc setBuffer:s->lin_a[next_idx] offset:0 atIndex:4];
                    [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(out_w, out_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

                    [enc setBuffer:s->lin_b[cur_idx] offset:0 atIndex:0];
                    [enc setBuffer:s->y[0] offset:0 atIndex:1];
                    [enc setBuffer:s->y[1] offset:0 atIndex:2];
                    [enc setBuffer:s->y[2] offset:0 atIndex:3];
                    [enc setBuffer:s->lin_b[next_idx] offset:0 atIndex:4];
                    [enc setBytes:&lp length:sizeof(lp) atIndex:5];
                    [enc dispatchThreads:MTLSizeMake(out_w, out_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                for (uint32_t c = 0; c < 3; ++c) {
                    uint8_t nd = needs[level * 3 + c];
                    uint32_t need_edge = nd & 1u;
                    uint32_t need_ssim = (nd >> 1u) & 1u;
                    if (!need_edge && !need_ssim) continue;

                    uint32_t slot_base = (level * 3u + c) * (SSIM2_GROUPS * 6u);

                    // 1. Coalesced 2D blur: x[c], y[c] -> mx, my
                    //    (a) transpose (w x h) -> (h x w) into tmp[0..1]
                    uint32_t tx_wh = (w + 15u) >> 4;
                    uint32_t ty_wh = (h + 15u) >> 4;
                    uint32_t tx_hw = (h + 15u) >> 4;
                    uint32_t ty_hw = (w + 15u) >> 4;
                    Ssim2BlurParams tr_wh2 = { w, h, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
                    [enc setComputePipelineState:g_ctx.pso_s2_bh];
                    [enc setBuffer:s->x[c] offset:0 atIndex:0];
                    [enc setBuffer:s->y[c] offset:0 atIndex:1];
                    [enc setBuffer:s->x[c] offset:0 atIndex:2];
                    [enc setBuffer:s->tmp[0] offset:0 atIndex:3];
                    [enc setBuffer:s->tmp[1] offset:0 atIndex:4];
                    [enc setBuffer:s->tmp[2] offset:0 atIndex:5];
                    [enc setBytes:&tr_wh2 length:sizeof(tr_wh2) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(tx_wh, ty_wh, 2) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    //    (b) coalesced column blur on (h x w) into mx, my
                    Ssim2BlurParams bh2 = {
                        h, w, 2, 0,
                        gauss9[0], gauss9[1], gauss9[2],
                        gauss9[6], gauss9[7], gauss9[8],
                        0, 0
                    };
                    [enc setComputePipelineState:g_ctx.pso_s2_bv];
                    [enc setBuffer:s->tmp[0] offset:0 atIndex:0];
                    [enc setBuffer:s->tmp[1] offset:0 atIndex:1];
                    [enc setBuffer:s->tmp[2] offset:0 atIndex:2];
                    [enc setBuffer:s->mx offset:0 atIndex:3];
                    [enc setBuffer:s->my offset:0 atIndex:4];
                    [enc setBuffer:s->xy offset:0 atIndex:5];
                    [enc setBytes:&bh2 length:sizeof(bh2) atIndex:6];
                    [enc dispatchThreads:MTLSizeMake(h, 2, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    //    (c) transpose (h x w) -> (w x h) into tmp[0..1]
                    Ssim2BlurParams tr_hw2 = { h, w, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
                    [enc setComputePipelineState:g_ctx.pso_s2_bh];
                    [enc setBuffer:s->mx offset:0 atIndex:0];
                    [enc setBuffer:s->my offset:0 atIndex:1];
                    [enc setBuffer:s->xy offset:0 atIndex:2];
                    [enc setBuffer:s->tmp[0] offset:0 atIndex:3];
                    [enc setBuffer:s->tmp[1] offset:0 atIndex:4];
                    [enc setBuffer:s->tmp[2] offset:0 atIndex:5];
                    [enc setBytes:&tr_hw2 length:sizeof(tr_hw2) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(tx_hw, ty_hw, 2) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    //    (d) coalesced vertical blur on (w x h) into mx, my
                    Ssim2BlurParams bv2 = {
                        w, h, 2, 0,
                        gauss9[0], gauss9[1], gauss9[2],
                        gauss9[6], gauss9[7], gauss9[8],
                        0, 0
                    };
                    [enc setComputePipelineState:g_ctx.pso_s2_bv];
                    [enc setBuffer:s->tmp[0] offset:0 atIndex:0];
                    [enc setBuffer:s->tmp[1] offset:0 atIndex:1];
                    [enc setBuffer:s->tmp[2] offset:0 atIndex:2];
                    [enc setBuffer:s->mx offset:0 atIndex:3];
                    [enc setBuffer:s->my offset:0 atIndex:4];
                    [enc setBuffer:s->xy offset:0 atIndex:5];
                    [enc setBytes:&bv2 length:sizeof(bv2) atIndex:6];
                    [enc dispatchThreads:MTLSizeMake(w, 2, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    // 2. Edge diff reduction + in-place x*x, y*y, x*y
                    Ssim2ReduceParams rp_edge = { len, need_edge, need_ssim, slot_base };
                    [enc setComputePipelineState:g_ctx.pso_s2_edge];
                    [enc setBuffer:s->x[c] offset:0 atIndex:0];
                    [enc setBuffer:s->y[c] offset:0 atIndex:1];
                    [enc setBuffer:s->mx offset:0 atIndex:2];
                    [enc setBuffer:s->my offset:0 atIndex:3];
                    [enc setBuffer:s->xy offset:0 atIndex:4];
                    [enc setBuffer:s->partials offset:0 atIndex:5];
                    [enc setBytes:&rp_edge length:sizeof(rp_edge) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(SSIM2_GROUPS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (need_ssim) {
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        // 3. Coalesced 2D blur of x[c] (s11), y[c] (s22), xy (s12) in-place
                        Ssim2BlurParams tr_wh3 = { w, h, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
                        [enc setComputePipelineState:g_ctx.pso_s2_bh];
                        [enc setBuffer:s->x[c] offset:0 atIndex:0];
                        [enc setBuffer:s->y[c] offset:0 atIndex:1];
                        [enc setBuffer:s->xy offset:0 atIndex:2];
                        [enc setBuffer:s->tmp[0] offset:0 atIndex:3];
                        [enc setBuffer:s->tmp[1] offset:0 atIndex:4];
                        [enc setBuffer:s->tmp[2] offset:0 atIndex:5];
                        [enc setBytes:&tr_wh3 length:sizeof(tr_wh3) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(tx_wh, ty_wh, 3) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        Ssim2BlurParams bh3 = {
                            h, w, 3, 0,
                            gauss9[0], gauss9[1], gauss9[2],
                            gauss9[6], gauss9[7], gauss9[8],
                            0, 0
                        };
                        [enc setComputePipelineState:g_ctx.pso_s2_bv];
                        [enc setBuffer:s->tmp[0] offset:0 atIndex:0];
                        [enc setBuffer:s->tmp[1] offset:0 atIndex:1];
                        [enc setBuffer:s->tmp[2] offset:0 atIndex:2];
                        [enc setBuffer:s->x[c] offset:0 atIndex:3];
                        [enc setBuffer:s->y[c] offset:0 atIndex:4];
                        [enc setBuffer:s->xy offset:0 atIndex:5];
                        [enc setBytes:&bh3 length:sizeof(bh3) atIndex:6];
                        [enc dispatchThreads:MTLSizeMake(h, 3, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        Ssim2BlurParams tr_hw3 = { h, w, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
                        [enc setComputePipelineState:g_ctx.pso_s2_bh];
                        [enc setBuffer:s->x[c] offset:0 atIndex:0];
                        [enc setBuffer:s->y[c] offset:0 atIndex:1];
                        [enc setBuffer:s->xy offset:0 atIndex:2];
                        [enc setBuffer:s->tmp[0] offset:0 atIndex:3];
                        [enc setBuffer:s->tmp[1] offset:0 atIndex:4];
                        [enc setBuffer:s->tmp[2] offset:0 atIndex:5];
                        [enc setBytes:&tr_hw3 length:sizeof(tr_hw3) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(tx_hw, ty_hw, 3) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        Ssim2BlurParams bv3 = {
                            w, h, 3, 0,
                            gauss9[0], gauss9[1], gauss9[2],
                            gauss9[6], gauss9[7], gauss9[8],
                            0, 0
                        };
                        [enc setComputePipelineState:g_ctx.pso_s2_bv];
                        [enc setBuffer:s->tmp[0] offset:0 atIndex:0];
                        [enc setBuffer:s->tmp[1] offset:0 atIndex:1];
                        [enc setBuffer:s->tmp[2] offset:0 atIndex:2];
                        [enc setBuffer:s->x[c] offset:0 atIndex:3];
                        [enc setBuffer:s->y[c] offset:0 atIndex:4];
                        [enc setBuffer:s->xy offset:0 atIndex:5];
                        [enc setBytes:&bv3 length:sizeof(bv3) atIndex:6];
                        [enc dispatchThreads:MTLSizeMake(w, 3, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        // 4. SSIM reduction
                        Ssim2ReduceParams rp_ssim = { len, 0, 1, slot_base + SSIM2_GROUPS * 4u };
                        [enc setComputePipelineState:g_ctx.pso_s2_ssim];
                        [enc setBuffer:s->mx offset:0 atIndex:0];
                        [enc setBuffer:s->my offset:0 atIndex:1];
                        [enc setBuffer:s->x[c] offset:0 atIndex:2];
                        [enc setBuffer:s->y[c] offset:0 atIndex:3];
                        [enc setBuffer:s->xy offset:0 atIndex:4];
                        [enc setBuffer:s->partials offset:0 atIndex:5];
                        [enc setBytes:&rp_ssim length:sizeof(rp_ssim) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(SSIM2_GROUPS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            if (cb.status == MTLCommandBufferStatusCompleted) {
                const float *partials = (const float *)s->partials.contents;
                for (uint32_t level = 0; level < total_scales; ++level) {
                    double inv_n = 1.0 / (double)((size_t)ws[level] * (size_t)hs[level]);
                    for (uint32_t c = 0; c < 3; ++c) {
                        uint8_t nd = needs[level * 3 + c];
                        uint32_t slot_base = (level * 3u + c) * (SSIM2_GROUPS * 6u);
                        if (nd & 1u) {
                            double e0 = 0.0, e1 = 0.0, e2 = 0.0, e3 = 0.0;
                            const float *ep = partials + slot_base;
                            for (uint32_t g = 0; g < SSIM2_GROUPS; ++g) {
                                e0 += (double)ep[g * 4 + 0];
                                e1 += (double)ep[g * 4 + 1];
                                e2 += (double)ep[g * 4 + 2];
                                e3 += (double)ep[g * 4 + 3];
                            }
                            out_edge[level * 12 + c * 4 + 0] = inv_n * e0;
                            out_edge[level * 12 + c * 4 + 1] = sqrt(sqrt(inv_n * e1));
                            out_edge[level * 12 + c * 4 + 2] = inv_n * e2;
                            out_edge[level * 12 + c * 4 + 3] = sqrt(sqrt(inv_n * e3));
                        } else {
                            out_edge[level * 12 + c * 4 + 0] = 0.0;
                            out_edge[level * 12 + c * 4 + 1] = 0.0;
                            out_edge[level * 12 + c * 4 + 2] = 0.0;
                            out_edge[level * 12 + c * 4 + 3] = 0.0;
                        }
                        if (nd & 2u) {
                            double s0 = 0.0, s1 = 0.0;
                            const float *sp = partials + slot_base + SSIM2_GROUPS * 4u;
                            for (uint32_t g = 0; g < SSIM2_GROUPS; ++g) {
                                s0 += (double)sp[g * 2 + 0];
                                s1 += (double)sp[g * 2 + 1];
                            }
                            out_ssim[level * 6 + c * 2 + 0] = inv_n * s0;
                            out_ssim[level * 6 + c * 2 + 1] = sqrt(sqrt(inv_n * s1));
                        } else {
                            out_ssim[level * 6 + c * 2 + 0] = 0.0;
                            out_ssim[level * 6 + c * 2 + 1] = 0.0;
                        }
                    }
                }
                result = 1;
            }
        }
    }
    pthread_mutex_unlock(&g_ctx.s2_lock);
    return result;
}
