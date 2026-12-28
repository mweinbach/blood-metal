// Exception-safe MRC Objective-C C-ABI shim wrapping Apple Metal.framework for blood_metal_rt.

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if __has_feature(objc_arc)
#error "metal_shim.m must be compiled with -fno-objc-arc for exception-safe MRC cleanup"
#endif

extern void *objc_autoreleasePoolPush(void);
extern void objc_autoreleasePoolPop(void *pool);

static inline void bm_release_nothrow(id NS_RELEASES_ARGUMENT obj) {
    if (obj != nil) {
        @try {
            [obj release];
        } @catch (id ignored) {
            (void)ignored;
        }
    }
}

static void bm_release_inflight_nothrow(bool can_release, id NS_RELEASES_ARGUMENT obj);

static inline void bm_pop_pool_nothrow(void *pool) {
    if (pool != NULL) {
        @try {
            objc_autoreleasePoolPop(pool);
        } @catch (id ignored) {
            (void)ignored;
        }
    }
}

_Static_assert(sizeof(size_t) == 8 && sizeof(NSUInteger) == 8 && sizeof(uintptr_t) == 8, "LP64 required");
_Static_assert(MTL_TENSOR_MAX_RANK == 16, "MTL_TENSOR_MAX_RANK must be 16");

static _Thread_local char g_bm_err[2048];
static _Thread_local uint64_t g_last_gpu_ns = 0;

static uint64_t bm_seconds_to_ns(double sec) {
    if (!(sec > 0.0) || !isfinite(sec)) {
        return 0;
    }
    double ns = sec * 1e9;
    if (ns >= 0x1.0p64) {
        return UINT64_MAX;
    }
    return (uint64_t)ns;
}

static uint64_t bm_cb_gpu_ns(id<MTLCommandBuffer> cb) {
    if (cb == nil) {
        return 0;
    }
    CFTimeInterval s = cb.GPUStartTime;
    CFTimeInterval e = cb.GPUEndTime;
    return (e > s) ? bm_seconds_to_ns(e - s) : 0;
}

static void bm_clear_err(void) {
    g_bm_err[0] = '\0';
}

static void bm_set_err(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void bm_set_err(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(g_bm_err, sizeof(g_bm_err), fmt, ap);
    va_end(ap);
    if (n < 0) {
        g_bm_err[0] = '\0';
        return;
    }
    g_bm_err[sizeof(g_bm_err) - 1] = '\0';
}

static void bm_set_nserror(const char *prefix, NSError *err) {
    if (err != nil) {
        NSString *desc = err.localizedDescription;
        if (desc != nil) {
            const char *utf8 = desc.UTF8String;
            if (utf8 != NULL) {
                bm_set_err("%s: %s", prefix, utf8);
                return;
            }
        }
    }
    bm_set_err("%s", prefix);
}

static void bm_set_exception(id ex) {
    @try {
        if (ex != nil && [ex isKindOfClass:[NSException class]]) {
            NSException *nsex = (NSException *)ex;
            NSString *name_str = nsex.name;
            NSString *reason_str = nsex.reason;
            const char *name_utf8 = (name_str != nil) ? name_str.UTF8String : NULL;
            const char *reason_utf8 = (reason_str != nil) ? reason_str.UTF8String : NULL;
            bm_set_err(
                "NSException (%s): %s",
                name_utf8 != NULL ? name_utf8 : "",
                reason_utf8 != NULL ? reason_utf8 : ""
            );
        } else if (ex != nil) {
            NSString *desc = [ex description];
            const char *desc_utf8 = (desc != nil) ? desc.UTF8String : NULL;
            bm_set_err("Objective-C exception: %s", desc_utf8 != NULL ? desc_utf8 : "");
        } else {
            bm_set_err("Objective-C exception (nil)");
        }
    } @catch (id ignored) {
        (void)ignored;
        bm_set_err("Objective-C exception (failed to format)");
    }
}

// --- Generation-counted, type-tagged handle table ---

typedef enum : uint8_t {
    BM_KIND_NONE = 0,
    BM_KIND_DEVICE = 1,
    BM_KIND_QUEUE = 2,
    BM_KIND_LIBRARY = 3,
    BM_KIND_FUNCTION = 4,
    BM_KIND_COMPUTE_PSO = 5,
    BM_KIND_RENDER_PSO = 6,
    BM_KIND_MESH_PSO = 7,
    BM_KIND_BUFFER = 8,
    BM_KIND_TEXTURE = 9,
    BM_KIND_TENSOR = 10,
    BM_KIND_QUEUE4 = 11,
    BM_KIND_TILE_PSO = 12,
    BM_KIND_DEPTH_STATE = 13,
    BM_KIND_ICB = 14,
    BM_KIND_RESIDENCY_SET = 15,
    BM_KIND_BINARY_ARCHIVE = 16,
    BM_KIND_SHARED_EVENT = 17,
    BM_KIND_COUNTER_HEAP = 18,
    BM_KIND_COMPUTE_CTX4 = 19,
} BmKind;

#define BM_BUF_FLAG_READONLY 1u
#define BM_PSO_FLAG_TG_MULT_SIMD 1u
#define BM_PSO_FLAG_PERSISTENT 2u

typedef struct {
    id obj;
    uint32_t gen;
    uint8_t kind;
    uint8_t raster_enabled;
    uint8_t reserved[2];
    uint64_t color0_fmt;
} BmSlot;

static pthread_mutex_t g_tbl_mu = PTHREAD_MUTEX_INITIALIZER;
static BmSlot *g_tbl = NULL;
static size_t g_tbl_cap = 0;

static const char *bm_kind_name(uint8_t kind) {
    switch (kind) {
        case BM_KIND_DEVICE: return "device";
        case BM_KIND_QUEUE: return "command queue";
        case BM_KIND_LIBRARY: return "library";
        case BM_KIND_FUNCTION: return "function";
        case BM_KIND_COMPUTE_PSO: return "compute pipeline";
        case BM_KIND_RENDER_PSO: return "render pipeline";
        case BM_KIND_MESH_PSO: return "mesh pipeline";
        case BM_KIND_BUFFER: return "buffer";
        case BM_KIND_TEXTURE: return "texture";
        case BM_KIND_TENSOR: return "tensor";
        case BM_KIND_QUEUE4: return "Metal 4 command queue";
        case BM_KIND_TILE_PSO: return "tile pipeline";
        case BM_KIND_DEPTH_STATE: return "depth-stencil state";
        case BM_KIND_ICB: return "indirect command buffer";
        case BM_KIND_RESIDENCY_SET: return "residency set";
        case BM_KIND_BINARY_ARCHIVE: return "binary archive";
        case BM_KIND_SHARED_EVENT: return "shared event";
        case BM_KIND_COUNTER_HEAP: return "counter heap";
        case BM_KIND_COMPUTE_CTX4: return "Metal 4 compute context";
        default: return "unknown";
    }
}

static uint64_t bm_alloc_handle_ex(id obj, BmKind kind, uint8_t raster_enabled, uint8_t flags, uint8_t flags2, uint64_t color0_fmt) {
    if (obj == nil || kind == BM_KIND_NONE) {
        return 0;
    }
    id retained = [obj retain];
    pthread_mutex_lock(&g_tbl_mu);
    size_t idx = g_tbl_cap;
    for (size_t i = 0; i < g_tbl_cap; i++) {
        if (g_tbl[i].obj == nil) {
            idx = i;
            break;
        }
    }
    if (idx == g_tbl_cap) {
        if (g_tbl_cap >= (size_t)UINT32_MAX) {
            pthread_mutex_unlock(&g_tbl_mu);
            bm_release_nothrow(retained);
            bm_set_err("Metal handle table exhausted");
            return 0;
        }
        size_t new_cap = (g_tbl_cap == 0) ? 64 : (g_tbl_cap * 2);
        if (new_cap < g_tbl_cap || new_cap > (size_t)UINT32_MAX) {
            new_cap = (size_t)UINT32_MAX;
        }
        // Allocate a zero-initialized array and transfer owned slot pointers.
        BmSlot *new_arr = (BmSlot *)calloc(new_cap, sizeof(BmSlot));
        if (new_arr == NULL) {
            pthread_mutex_unlock(&g_tbl_mu);
            bm_release_nothrow(retained);
            bm_set_err("out of memory growing Metal handle table");
            return 0;
        }
        for (size_t i = 0; i < g_tbl_cap; i++) {
            new_arr[i] = g_tbl[i];
            g_tbl[i].obj = nil;
        }
        free(g_tbl);
        g_tbl = new_arr;
        g_tbl_cap = new_cap;
    }
    uint32_t gen = (g_tbl[idx].gen + 1u) & 0xFFFFFFu;
    if (gen == 0) {
        gen = 1u;
    }
    g_tbl[idx].obj = retained;
    g_tbl[idx].gen = gen;
    g_tbl[idx].kind = (uint8_t)kind;
    g_tbl[idx].raster_enabled = raster_enabled;
    g_tbl[idx].reserved[0] = flags;
    g_tbl[idx].reserved[1] = flags2;
    g_tbl[idx].color0_fmt = color0_fmt;
    pthread_mutex_unlock(&g_tbl_mu);
    return ((uint64_t)(uint8_t)kind << 56) | ((uint64_t)(gen & 0xFFFFFFu) << 32) | (uint64_t)(idx + 1u);
}

static uint64_t bm_alloc_handle(id obj, BmKind kind, uint8_t raster_enabled, uint64_t color0_fmt) {
    return bm_alloc_handle_ex(obj, kind, raster_enabled, 0, 0, color0_fmt);
}

static id bm_get_handle_ex(uint64_t h, BmKind expected_kind, uint8_t *out_raster, uint8_t *out_flags, uint8_t *out_flags2, uint64_t *out_fmt) NS_RETURNS_RETAINED;
static id bm_get_handle_ex(uint64_t h, BmKind expected_kind, uint8_t *out_raster, uint8_t *out_flags, uint8_t *out_flags2, uint64_t *out_fmt) {
    if (h == 0) {
        bm_set_err("null Metal %s handle", bm_kind_name((uint8_t)expected_kind));
        return nil;
    }
    uint8_t kind = (uint8_t)(h >> 56);
    uint32_t gen = (uint32_t)((h >> 32) & 0xFFFFFFu);
    uint32_t idx_plus_one = (uint32_t)(h & 0xFFFFFFFFu);
    if (gen == 0 || idx_plus_one == 0) {
        bm_set_err("forged or invalid Metal %s handle", bm_kind_name((uint8_t)expected_kind));
        return nil;
    }
    if (kind != (uint8_t)expected_kind) {
        bm_set_err(
            "wrong Metal handle kind: expected %s, got %s",
            bm_kind_name((uint8_t)expected_kind),
            bm_kind_name(kind)
        );
        return nil;
    }
    size_t idx = (size_t)(idx_plus_one - 1u);
    id res = nil;
    pthread_mutex_lock(&g_tbl_mu);
    @try {
        if (idx < g_tbl_cap &&
            g_tbl[idx].obj != nil &&
            g_tbl[idx].kind == (uint8_t)expected_kind &&
            (g_tbl[idx].gen & 0xFFFFFFu) == gen) {
            res = [g_tbl[idx].obj retain];
            if (out_raster != NULL) {
                *out_raster = g_tbl[idx].raster_enabled;
            }
            if (out_flags != NULL) {
                *out_flags = g_tbl[idx].reserved[0];
            }
            if (out_flags2 != NULL) {
                *out_flags2 = g_tbl[idx].reserved[1];
            }
            if (out_fmt != NULL) {
                *out_fmt = g_tbl[idx].color0_fmt;
            }
        }
    } @finally {
        pthread_mutex_unlock(&g_tbl_mu);
    }
    if (res == nil) {
        bm_set_err("stale or invalid Metal %s handle", bm_kind_name((uint8_t)expected_kind));
    }
    return res;
}

static id bm_get_handle(uint64_t h, BmKind expected_kind, uint8_t *out_raster, uint64_t *out_fmt) NS_RETURNS_RETAINED;
static id bm_get_handle(uint64_t h, BmKind expected_kind, uint8_t *out_raster, uint64_t *out_fmt) {
    return bm_get_handle_ex(h, expected_kind, out_raster, NULL, NULL, out_fmt);
}

static id bm_get_resource_handle_ex(uint64_t h, BmKind *out_kind, uint8_t *out_flags, uint8_t *out_flags2) NS_RETURNS_RETAINED;
static id bm_get_resource_handle_ex(uint64_t h, BmKind *out_kind, uint8_t *out_flags, uint8_t *out_flags2) {
    if (h == 0) {
        bm_set_err("null Metal resource handle");
        return nil;
    }
    uint8_t kind = (uint8_t)(h >> 56);
    if (kind != BM_KIND_BUFFER && kind != BM_KIND_TEXTURE && kind != BM_KIND_TENSOR && kind != BM_KIND_ICB) {
        bm_set_err(
            "wrong Metal handle kind: expected buffer, texture, tensor, or indirect command buffer, got %s",
            bm_kind_name(kind)
        );
        return nil;
    }
    id obj = bm_get_handle_ex(h, (BmKind)kind, NULL, out_flags, out_flags2, NULL);
    if (obj != nil && out_kind != NULL) {
        *out_kind = (BmKind)kind;
    }
    return obj;
}

static id bm_get_resource_handle(uint64_t h, BmKind *out_kind) NS_RETURNS_RETAINED;
static id bm_get_resource_handle(uint64_t h, BmKind *out_kind) {
    return bm_get_resource_handle_ex(h, out_kind, NULL, NULL);
}

static bool bm_resource_is_readonly(BmKind kind, uint8_t flags, uint8_t flags2) {
    if (kind == BM_KIND_BUFFER) {
        return (flags & BM_BUF_FLAG_READONLY) != 0;
    }
    if (kind == BM_KIND_TENSOR) {
        return ((flags | flags2) & BM_BUF_FLAG_READONLY) != 0;
    }
    return false;
}

static id bm_get_render_pso_handle(uint64_t h, BmKind *out_kind, uint8_t *out_flags) NS_RETURNS_RETAINED;
static id bm_get_render_pso_handle(uint64_t h, BmKind *out_kind, uint8_t *out_flags) {
    if (h == 0) {
        bm_set_err("null Metal render pipeline handle");
        return nil;
    }
    uint8_t kind = (uint8_t)(h >> 56);
    if (kind != BM_KIND_RENDER_PSO && kind != BM_KIND_MESH_PSO && kind != BM_KIND_TILE_PSO) {
        bm_set_err(
            "wrong Metal handle kind: expected render, mesh, or tile pipeline, got %s",
            bm_kind_name(kind)
        );
        return nil;
    }
    id obj = bm_get_handle_ex(h, (BmKind)kind, NULL, out_flags, NULL, NULL);
    if (obj != nil && out_kind != NULL) {
        *out_kind = (BmKind)kind;
    }
    return obj;
}

// --- Helpers & validators ---

static size_t bm_copy_bytes(const char *src, size_t len, uint8_t *dst, size_t cap) {
    if (src == NULL || len == 0) {
        return 0;
    }
    if (dst != NULL && cap > 0) {
        size_t n = len < cap ? len : cap;
        memcpy(dst, src, n);
    }
    return len;
}

static NSString *bm_nsstring_from_utf8(const uint8_t *bytes, size_t len, const char *label, bool allow_nul) {
    if (len == 0) {
        return @"";
    }
    if (bytes == NULL) {
        bm_set_err("%s pointer is NULL with non-zero length %zu", label, len);
        return nil;
    }
    if (!allow_nul && memchr(bytes, '\0', len) != NULL) {
        bm_set_err("%s contains embedded NUL byte", label);
        return nil;
    }
    NSString *s = [[[NSString alloc] initWithBytes:bytes length:len encoding:NSUTF8StringEncoding] autorelease];
    if (s == nil) {
        bm_set_err("%s is not valid UTF-8", label);
        return nil;
    }
    return s;
}

static bool bm_is_valid_language_version(uint64_t v) {
    switch (v) {
        case 0:
        case 0x20000: // MTLLanguageVersion2_0
        case 0x20001: // MTLLanguageVersion2_1
        case 0x20002: // MTLLanguageVersion2_2
        case 0x20003: // MTLLanguageVersion2_3
        case 0x20004: // MTLLanguageVersion2_4
        case 0x30000: // MTLLanguageVersion3_0
        case 0x30001: // MTLLanguageVersion3_1
        case 0x30002: // MTLLanguageVersion3_2
            return true;
        case 0x40000: // MTLLanguageVersion4_0
            if (@available(macOS 26.0, *)) {
                return true;
            }
            return false;
        case 0x40001: // MTLLanguageVersion4_1
            if (@available(macOS 27.0, *)) {
                return true;
            }
            return false;
        default:
            return false;
    }
}

static bool bm_is_rgba8_format(MTLPixelFormat fmt) {
    switch (fmt) {
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB:
        case MTLPixelFormatRGBA8Snorm:
        case MTLPixelFormatRGBA8Uint:
        case MTLPixelFormatRGBA8Sint:
        case MTLPixelFormatBGRA8Unorm:
        case MTLPixelFormatBGRA8Unorm_sRGB:
            return true;
        default:
            return false;
    }
}

static bool bm_is_valid_shared_color_format(uint64_t fmt) {
    switch (fmt) {
        case MTLPixelFormatR8Unorm:
        case MTLPixelFormatR8Uint:
        case MTLPixelFormatRG8Unorm:
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB:
        case MTLPixelFormatRGBA8Snorm:
        case MTLPixelFormatRGBA8Uint:
        case MTLPixelFormatRGBA8Sint:
        case MTLPixelFormatBGRA8Unorm:
        case MTLPixelFormatBGRA8Unorm_sRGB:
        case MTLPixelFormatRGB10A2Unorm:
        case MTLPixelFormatRG11B10Float:
        case MTLPixelFormatR16Uint:
        case MTLPixelFormatRG16Uint:
        case MTLPixelFormatRGBA16Uint:
        case MTLPixelFormatR16Float:
        case MTLPixelFormatRG16Float:
        case MTLPixelFormatRGBA16Float:
        case MTLPixelFormatR32Float:
        case MTLPixelFormatRG32Float:
        case MTLPixelFormatRGBA32Float:
        case MTLPixelFormatR32Uint:
        case MTLPixelFormatRGBA32Uint:
        case MTLPixelFormatR32Sint:
        case MTLPixelFormatRGBA32Sint:
            return true;
        default:
            return false;
    }
}

static bool bm_is_valid_color_format(uint64_t fmt) {
    if (bm_is_valid_shared_color_format(fmt)) {
        return true;
    }
    switch (fmt) {
        case MTLPixelFormatR16Unorm:
        case MTLPixelFormatRG16Unorm:
        case MTLPixelFormatRGB9E5Float:
        case MTLPixelFormatRGBA16Unorm:
            return true;
        default:
            return false;
    }
}

static bool bm_is_integer_color_format(uint64_t fmt) {
    switch (fmt) {
        case MTLPixelFormatR8Uint:
        case MTLPixelFormatR16Uint:
        case MTLPixelFormatRG16Uint:
        case MTLPixelFormatR32Uint:
        case MTLPixelFormatR32Sint:
        case MTLPixelFormatRGBA8Uint:
        case MTLPixelFormatRGBA8Sint:
        case MTLPixelFormatRGBA16Uint:
        case MTLPixelFormatRGBA32Uint:
        case MTLPixelFormatRGBA32Sint:
            return true;
        default:
            return false;
    }
}

static bool bm_is_depth_format(uint64_t fmt) {
    return fmt == MTLPixelFormatDepth16Unorm ||
           fmt == MTLPixelFormatDepth32Float ||
           fmt == MTLPixelFormatDepth32Float_Stencil8;
}

static bool bm_is_depth_stencil_format(uint64_t fmt) {
    return bm_is_depth_format(fmt) || fmt == MTLPixelFormatStencil8;
}

static bool bm_is_32bit_channel_format(uint64_t fmt) {
    switch (fmt) {
        case MTLPixelFormatR32Uint:
        case MTLPixelFormatR32Sint:
        case MTLPixelFormatR32Float:
        case MTLPixelFormatRG32Float:
        case MTLPixelFormatRGBA32Uint:
        case MTLPixelFormatRGBA32Sint:
        case MTLPixelFormatRGBA32Float:
            return true;
        default:
            return false;
    }
}

static bool bm_is_32bit_float_format(uint64_t fmt) {
    return fmt == MTLPixelFormatR32Float ||
           fmt == MTLPixelFormatRG32Float ||
           fmt == MTLPixelFormatRGBA32Float;
}

static bool bm_is_lossy_supported_format(uint64_t fmt) {
    switch (fmt) {
        case MTLPixelFormatR8Unorm:
        case MTLPixelFormatR16Unorm:
        case MTLPixelFormatR16Float:
        case MTLPixelFormatRG8Unorm:
        case MTLPixelFormatRG16Unorm:
        case MTLPixelFormatRG16Float:
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB:
        case MTLPixelFormatRGBA8Snorm:
        case MTLPixelFormatBGRA8Unorm:
        case MTLPixelFormatBGRA8Unorm_sRGB:
        case MTLPixelFormatRGB10A2Unorm:
        case MTLPixelFormatRGBA16Unorm:
        case MTLPixelFormatRGBA16Float:
            return true;
        default:
            return false;
    }
}

static uint64_t bm_pixel_format_bpp(uint64_t fmt) {
    switch (fmt) {
        case MTLPixelFormatR8Unorm:
        case MTLPixelFormatR8Uint:
        case MTLPixelFormatStencil8:
            return 1;
        case MTLPixelFormatR16Unorm:
        case MTLPixelFormatR16Uint:
        case MTLPixelFormatR16Float:
        case MTLPixelFormatRG8Unorm:
        case MTLPixelFormatDepth16Unorm:
            return 2;
        case MTLPixelFormatR32Uint:
        case MTLPixelFormatR32Sint:
        case MTLPixelFormatR32Float:
        case MTLPixelFormatRG16Unorm:
        case MTLPixelFormatRG16Uint:
        case MTLPixelFormatRG16Float:
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB:
        case MTLPixelFormatRGBA8Snorm:
        case MTLPixelFormatRGBA8Uint:
        case MTLPixelFormatRGBA8Sint:
        case MTLPixelFormatBGRA8Unorm:
        case MTLPixelFormatBGRA8Unorm_sRGB:
        case MTLPixelFormatRGB10A2Unorm:
        case MTLPixelFormatRG11B10Float:
        case MTLPixelFormatRGB9E5Float:
        case MTLPixelFormatDepth32Float:
            return 4;
        case MTLPixelFormatRG32Float:
        case MTLPixelFormatRGBA16Unorm:
        case MTLPixelFormatRGBA16Uint:
        case MTLPixelFormatRGBA16Float:
            return 8;
        case MTLPixelFormatRGBA32Uint:
        case MTLPixelFormatRGBA32Sint:
        case MTLPixelFormatRGBA32Float:
            return 16;
        default:
            return 0;
    }
}

static bool bm_is_valid_sample_count(id<MTLDevice> dev, uint64_t sample_count) {
    if (sample_count != 1 && sample_count != 2 && sample_count != 4 && sample_count != 8) {
        bm_set_err("sample_count %llu must be one of {1, 2, 4, 8}", (unsigned long long)sample_count);
        return false;
    }
    if (sample_count > 1 && ![dev supportsTextureSampleCount:(NSUInteger)sample_count]) {
        bm_set_err("device does not support sample_count %llu", (unsigned long long)sample_count);
        return false;
    }
    return true;
}

static void bm_apply_blend_mode(MTLRenderPipelineColorAttachmentDescriptor *att, uint64_t blend_mode) {
    switch (blend_mode) {
        case 0:
            att.blendingEnabled = NO;
            break;
        case 1: // Alpha
            att.blendingEnabled = YES;
            att.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            att.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            att.rgbBlendOperation = MTLBlendOperationAdd;
            att.sourceAlphaBlendFactor = MTLBlendFactorOne;
            att.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            att.alphaBlendOperation = MTLBlendOperationAdd;
            break;
        case 2: // Additive
            att.blendingEnabled = YES;
            att.sourceRGBBlendFactor = MTLBlendFactorOne;
            att.destinationRGBBlendFactor = MTLBlendFactorOne;
            att.rgbBlendOperation = MTLBlendOperationAdd;
            att.sourceAlphaBlendFactor = MTLBlendFactorOne;
            att.destinationAlphaBlendFactor = MTLBlendFactorOne;
            att.alphaBlendOperation = MTLBlendOperationAdd;
            break;
        case 3: // PremulAlpha
            att.blendingEnabled = YES;
            att.sourceRGBBlendFactor = MTLBlendFactorOne;
            att.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            att.rgbBlendOperation = MTLBlendOperationAdd;
            att.sourceAlphaBlendFactor = MTLBlendFactorOne;
            att.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            att.alphaBlendOperation = MTLBlendOperationAdd;
            break;
        default:
            break;
    }
}

static bool bm_resource_device_and_memoryless(id obj, BmKind kind, id<MTLDevice> *out_dev, bool *out_memless) {
    switch (kind) {
        case BM_KIND_BUFFER: {
            id<MTLBuffer> b = (id<MTLBuffer>)obj;
            *out_dev = b.device;
            *out_memless = (b.storageMode == MTLStorageModeMemoryless);
            return true;
        }
        case BM_KIND_TEXTURE: {
            id<MTLTexture> t = (id<MTLTexture>)obj;
            *out_dev = t.device;
            *out_memless = (t.storageMode == MTLStorageModeMemoryless);
            return true;
        }
        case BM_KIND_ICB: {
            id<MTLIndirectCommandBuffer> icb = (id<MTLIndirectCommandBuffer>)obj;
            *out_dev = icb.device;
            *out_memless = (icb.storageMode == MTLStorageModeMemoryless);
            return true;
        }
        case BM_KIND_TENSOR: {
            if (@available(macOS 26.0, *)) {
                id<MTLTensor> tt = (id<MTLTensor>)obj;
                *out_dev = tt.device;
                *out_memless = (tt.storageMode == MTLStorageModeMemoryless);
                return true;
            }
            bm_set_err("MTLTensor requires macOS 26.0 or later");
            return false;
        }
        default:
            bm_set_err("unsupported Metal resource handle kind");
            return false;
    }
}

static bool bm_validate_compute_tg(
    size_t op_idx,
    id<MTLComputePipelineState> pso,
    uint8_t pso_flags,
    MTLSize max_tg_dims,
    uint64_t max_tg_mem,
    uint64_t active_dyn_tg_mem,
    uint64_t tx,
    uint64_t ty,
    uint64_t tz
);

// --- Exported C ABI ---

void bm_release(uint64_t h) {
    void *pool = objc_autoreleasePoolPush();
    @try {
        if (h == 0) {
            goto done;
        }
        uint8_t kind = (uint8_t)(h >> 56);
        uint32_t gen = (uint32_t)((h >> 32) & 0xFFFFFFu);
        uint32_t idx_plus_one = (uint32_t)(h & 0xFFFFFFFFu);
        if (kind == BM_KIND_NONE || gen == 0 || idx_plus_one == 0) {
            goto done;
        }
        size_t idx = (size_t)(idx_plus_one - 1u);
        id tmp = nil;
        pthread_mutex_lock(&g_tbl_mu);
        if (idx < g_tbl_cap &&
            g_tbl[idx].obj != nil &&
            g_tbl[idx].kind == kind &&
            (g_tbl[idx].gen & 0xFFFFFFu) == gen) {
            tmp = g_tbl[idx].obj;
            g_tbl[idx].obj = nil;
            g_tbl[idx].kind = BM_KIND_NONE;
            g_tbl[idx].raster_enabled = 0;
            g_tbl[idx].reserved[0] = 0;
            g_tbl[idx].reserved[1] = 0;
            g_tbl[idx].color0_fmt = 0;
            g_tbl[idx].gen = (g_tbl[idx].gen + 1u) & 0xFFFFFFu;
            if (g_tbl[idx].gen == 0) {
                g_tbl[idx].gen = 1u;
            }
        }
        pthread_mutex_unlock(&g_tbl_mu);
        bm_release_nothrow(tmp);
    done:;
    } @finally {
        bm_pop_pool_nothrow(pool);
    }
}

size_t bm_last_error(uint8_t *buf, size_t cap) {
    void *pool = objc_autoreleasePoolPush();
    size_t ret = 0;
    @try {
        size_t len = strnlen(g_bm_err, sizeof(g_bm_err));
        ret = bm_copy_bytes(g_bm_err, len, buf, cap);
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_create_default_device(void) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> dev = nil;
    @try {
        bm_clear_err();
        dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            bm_set_err("MTLCreateSystemDefaultDevice returned nil");
            goto done;
        }
        ret = bm_alloc_handle(dev, BM_KIND_DEVICE, 0, 0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(dev);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

size_t bm_device_name(uint64_t dev, uint8_t *buf, size_t cap) {
    void *pool = objc_autoreleasePoolPush();
    size_t ret = 0;
    id<MTLDevice> d = nil;
    @try {
        d = bm_get_handle(dev, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        NSString *name = d.name;
        if (name == nil) {
            goto done;
        }
        const char *utf8 = name.UTF8String;
        if (utf8 == NULL) {
            goto done;
        }
        ret = bm_copy_bytes(utf8, strlen(utf8), buf, cap);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_device_supports_family(uint64_t dev, int64_t family_raw) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = 0;
    id<MTLDevice> d = nil;
    @try {
        d = bm_get_handle(dev, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        ret = [d supportsFamily:(MTLGPUFamily)family_raw] ? 1 : 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_device_max_tg_mem(uint64_t dev) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    @try {
        d = bm_get_handle(dev, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        ret = (uint64_t)d.maxThreadgroupMemoryLength;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_command_queue(uint64_t dev) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id<MTLCommandQueue> q = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        q = [d newCommandQueue];
        if (q == nil) {
            bm_set_err("newCommandQueue returned nil");
            goto done;
        }
        ret = bm_alloc_handle(q, BM_KIND_QUEUE, 0, 0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(q);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_library_source(uint64_t dev, const uint8_t *src, size_t len, uint64_t lang_ver_raw) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    MTLCompileOptions *opts = nil;
    id<MTLLibrary> lib = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        if (!bm_is_valid_language_version(lang_ver_raw)) {
            bm_set_err("invalid Metal language version 0x%llx", (unsigned long long)lang_ver_raw);
            goto done;
        }
        NSString *source = bm_nsstring_from_utf8(src, len, "library source", true);
        if (source == nil) {
            goto done;
        }
        opts = [[MTLCompileOptions alloc] init];
        if (opts == nil) {
            bm_set_err("MTLCompileOptions alloc/init returned nil");
            goto done;
        }
        if (lang_ver_raw != 0) {
            opts.languageVersion = (MTLLanguageVersion)lang_ver_raw;
        }
        NSError *err = nil;
        lib = [d newLibraryWithSource:source options:opts error:&err];
        if (lib == nil) {
            bm_set_nserror("newLibraryWithSource failed", err);
            goto done;
        }
        ret = bm_alloc_handle(lib, BM_KIND_LIBRARY, 0, 0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(lib);
        bm_release_nothrow(opts);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_library_file(uint64_t dev, const uint8_t *path, size_t len) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id<MTLLibrary> lib = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        if (len == 0) {
            bm_set_err("library file path is empty");
            goto done;
        }
        NSString *ns_path = bm_nsstring_from_utf8(path, len, "library path", false);
        if (ns_path == nil) {
            goto done;
        }
        NSURL *url = [NSURL fileURLWithPath:ns_path];
        if (url == nil) {
            bm_set_err("invalid library file path");
            goto done;
        }
        NSError *err = nil;
        lib = [d newLibraryWithURL:url error:&err];
        if (lib == nil) {
            bm_set_nserror("newLibraryWithURL failed", err);
            goto done;
        }
        ret = bm_alloc_handle(lib, BM_KIND_LIBRARY, 0, 0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(lib);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_function(uint64_t lib, const uint8_t *name, size_t len) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLLibrary> l = nil;
    id<MTLFunction> fn = nil;
    @try {
        bm_clear_err();
        l = bm_get_handle(lib, BM_KIND_LIBRARY, NULL, NULL);
        if (l == nil) {
            goto done;
        }
        if (len == 0) {
            bm_set_err("function name is empty");
            goto done;
        }
        NSString *ns_name = bm_nsstring_from_utf8(name, len, "function name", false);
        if (ns_name == nil) {
            goto done;
        }
        fn = [l newFunctionWithName:ns_name];
        if (fn == nil) {
            bm_set_err("Metal function not found: %s", ns_name.UTF8String ? ns_name.UTF8String : "");
            goto done;
        }
        ret = bm_alloc_handle(fn, BM_KIND_FUNCTION, 0, 0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(fn);
        bm_release_nothrow(l);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

// Pipeline reflection is opt-in for graph authors. Keep the lean production
// path intact. The layout is [SIMD width, max threads, static bytes, live,
// writable, readonly, unsupported bindings] with one bit per buffer index.
int32_t bm_reflect_compute_layout(uint64_t dev, uint64_t fn,
                                  uint64_t *result, size_t result_len) {
    void *pool = objc_autoreleasePoolPush();
    id<MTLDevice> d = nil;
    id<MTLFunction> f = nil;
    id<MTLComputePipelineState> pso = nil;
    int32_t ok = 0;
    @try {
        bm_clear_err();
        if (!result || result_len != 7) {
            bm_set_err("compute reflection requires a seven word destination");
            goto done;
        }
        d = bm_get_handle(dev, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) goto done;
        f = bm_get_handle(fn, BM_KIND_FUNCTION, NULL, NULL);
        if (f == nil) goto done;
        if (f.device != d || f.functionType != MTLFunctionTypeKernel) {
            bm_set_err("expected a compute function from this Metal device");
            goto done;
        }
        if (@available(macOS 13.0, *)) {
            MTLComputePipelineReflection *reflection = nil;
            NSError *err = nil;
            pso = [d newComputePipelineStateWithFunction:f
                                                 options:MTLPipelineOptionBindingInfo
                                              reflection:&reflection error:&err];
            if (!pso || !reflection) {
                bm_set_nserror("could not obtain compute pipeline reflection", err);
                goto done;
            }
            uint64_t live = 0, written = 0, readonly = 0, others = 0;
            for (id<MTLBinding> arg in reflection.bindings) {
                if (!arg.used) continue;
                if (arg.type != MTLBindingTypeBuffer || arg.index >= 64) {
                    ++others;
                    continue;
                }
                const uint64_t bit = UINT64_C(1) << arg.index;
                live |= bit;
                if (arg.access == MTLBindingAccessReadOnly) readonly |= bit;
                else written |= bit;
            }
            result[0] = pso.threadExecutionWidth;
            result[1] = pso.maxTotalThreadsPerThreadgroup;
            result[2] = pso.staticThreadgroupMemoryLength;
            result[3] = live;
            result[4] = written;
            result[5] = readonly;
            result[6] = others;
            ok = 1;
        } else {
            bm_set_err("binding reflection requires macOS 13 or newer");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ok = 0;
    } @finally {
        bm_release_nothrow(pso);
        bm_release_nothrow(f);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ok;
}

uint64_t bm_new_compute_pipeline(uint64_t dev, uint64_t fn) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id<MTLFunction> f = nil;
    id<MTLComputePipelineState> pso = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        f = bm_get_handle(fn, BM_KIND_FUNCTION, NULL, NULL);
        if (f == nil) {
            goto done;
        }
        if (f.device != d) {
            bm_set_err("compute function belongs to a different Metal device");
            goto done;
        }
        if (f.functionType != MTLFunctionTypeKernel) {
            bm_set_err("compute pipeline requires a kernel function (got functionType=%lu)", (unsigned long)f.functionType);
            goto done;
        }
        NSError *err = nil;
        pso = [d newComputePipelineStateWithFunction:f error:&err];
        if (pso == nil) {
            bm_set_nserror("newComputePipelineStateWithFunction failed", err);
            goto done;
        }
        ret = bm_alloc_handle(pso, BM_KIND_COMPUTE_PSO, 0, 0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(pso);
        bm_release_nothrow(f);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_compute_pipeline_max_threads(uint64_t pso) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLComputePipelineState> p = nil;
    @try {
        p = bm_get_handle(pso, BM_KIND_COMPUTE_PSO, NULL, NULL);
        if (p == nil) {
            goto done;
        }
        ret = (uint64_t)p.maxTotalThreadsPerThreadgroup;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(p);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_compute_pipeline_static_tg_mem(uint64_t pso) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLComputePipelineState> p = nil;
    @try {
        p = bm_get_handle(pso, BM_KIND_COMPUTE_PSO, NULL, NULL);
        if (p == nil) {
            goto done;
        }
        ret = (uint64_t)p.staticThreadgroupMemoryLength;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(p);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_buffer(uint64_t dev, uint64_t len_bytes) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id<MTLBuffer> buf = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        if (len_bytes == 0) {
            bm_set_err("buffer length must be greater than zero");
            goto done;
        }
        uint64_t max_len = (uint64_t)d.maxBufferLength;
        if (len_bytes > max_len) {
            bm_set_err(
                "buffer length %llu exceeds device maxBufferLength %llu",
                (unsigned long long)len_bytes,
                (unsigned long long)max_len
            );
            goto done;
        }
        buf = [d newBufferWithLength:(NSUInteger)len_bytes options:MTLResourceStorageModeShared];
        if (buf == nil) {
            bm_set_err("newBufferWithLength(%llu) returned nil", (unsigned long long)len_bytes);
            goto done;
        }
        ret = bm_alloc_handle(buf, BM_KIND_BUFFER, 0, 0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(buf);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_buffer_bytes(uint64_t dev, const uint8_t *data, size_t len) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id<MTLBuffer> buf = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        if (len == 0) {
            bm_set_err("buffer byte slice length must be greater than zero");
            goto done;
        }
        if (data == NULL) {
            bm_set_err("buffer data pointer is NULL");
            goto done;
        }
        uint64_t max_len = (uint64_t)d.maxBufferLength;
        if ((uint64_t)len > max_len) {
            bm_set_err(
                "buffer length %zu exceeds device maxBufferLength %llu",
                len,
                (unsigned long long)max_len
            );
            goto done;
        }
        buf = [d newBufferWithBytes:data length:len options:MTLResourceStorageModeShared];
        if (buf == nil) {
            bm_set_err("newBufferWithBytes(%zu) returned nil", len);
            goto done;
        }
        ret = bm_alloc_handle(buf, BM_KIND_BUFFER, 0, 0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(buf);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_buffer_length(uint64_t buf) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLBuffer> b = nil;
    @try {
        b = bm_get_handle(buf, BM_KIND_BUFFER, NULL, NULL);
        if (b == nil) {
            goto done;
        }
        ret = (uint64_t)b.length;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(b);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_buffer_write(uint64_t buf, uint64_t offset, const uint8_t *data, size_t len) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLBuffer> b = nil;
    @try {
        bm_clear_err();
        uint8_t bflags = 0;
        b = bm_get_handle_ex(buf, BM_KIND_BUFFER, NULL, &bflags, NULL, NULL);
        if (b == nil) {
            goto done;
        }
        if ((bflags & BM_BUF_FLAG_READONLY) != 0) {
            bm_set_err("cannot write to read-only mmap buffer");
            goto done;
        }
        if (len > 0 && data == NULL) {
            bm_set_err("buffer write source pointer is NULL");
            goto done;
        }
        uint64_t buflen = (uint64_t)b.length;
        if (offset > buflen || (uint64_t)len > buflen - offset) {
            bm_set_err(
                "buffer write out of bounds: offset=%llu len=%zu buffer_len=%llu",
                (unsigned long long)offset,
                len,
                (unsigned long long)buflen
            );
            goto done;
        }
        if (b.storageMode != MTLStorageModeShared) {
            bm_set_err("buffer storage mode %lu is not CPU-accessible", (unsigned long)b.storageMode);
            goto done;
        }
        if (len == 0) {
            ret = 0;
            goto done;
        }
        void *dst = b.contents;
        if (dst == NULL) {
            bm_set_err("buffer contents are not CPU-accessible");
            goto done;
        }
        memcpy((uint8_t *)dst + offset, data, len);
        ret = 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(b);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_buffer_read(uint64_t buf, uint64_t offset, uint8_t *out, size_t len) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLBuffer> b = nil;
    @try {
        bm_clear_err();
        b = bm_get_handle(buf, BM_KIND_BUFFER, NULL, NULL);
        if (b == nil) {
            goto done;
        }
        if (len > 0 && out == NULL) {
            bm_set_err("buffer read destination pointer is NULL");
            goto done;
        }
        uint64_t buflen = (uint64_t)b.length;
        if (offset > buflen || (uint64_t)len > buflen - offset) {
            bm_set_err(
                "buffer read out of bounds: offset=%llu len=%zu buffer_len=%llu",
                (unsigned long long)offset,
                len,
                (unsigned long long)buflen
            );
            goto done;
        }
        if (b.storageMode != MTLStorageModeShared) {
            bm_set_err("buffer storage mode %lu is not CPU-accessible", (unsigned long)b.storageMode);
            goto done;
        }
        if (len == 0) {
            ret = 0;
            goto done;
        }
        const void *src = b.contents;
        if (src == NULL) {
            bm_set_err("buffer contents are not CPU-accessible");
            goto done;
        }
        memcpy(out, (const uint8_t *)src + offset, len);
        ret = 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(b);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_texture_2d(
    uint64_t dev,
    uint64_t width,
    uint64_t height,
    uint64_t pixel_format_raw,
    uint64_t usage_raw
) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id<MTLTexture> tex = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        if (width == 0 || height == 0 || width > 16384 || height > 16384) {
            bm_set_err(
                "texture dimensions %llux%llu out of valid range (1..16384)",
                (unsigned long long)width,
                (unsigned long long)height
            );
            goto done;
        }
        if (!bm_is_valid_shared_color_format(pixel_format_raw)) {
            bm_set_err("unsupported or invalid texture pixel format %llu", (unsigned long long)pixel_format_raw);
            goto done;
        }
        const uint64_t allowed_usage = (uint64_t)(
            MTLTextureUsageShaderRead |
            MTLTextureUsageShaderWrite |
            MTLTextureUsageRenderTarget |
            MTLTextureUsagePixelFormatView
        );
        if ((usage_raw & ~allowed_usage) != 0) {
            bm_set_err("texture usage 0x%llx contains unsupported bits", (unsigned long long)usage_raw);
            goto done;
        }
        MTLTextureDescriptor *desc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:(MTLPixelFormat)pixel_format_raw
                                         width:(NSUInteger)width
                                        height:(NSUInteger)height
                                     mipmapped:NO];
        if (desc == nil) {
            bm_set_err("texture2DDescriptorWithPixelFormat returned nil");
            goto done;
        }
        desc.storageMode = MTLStorageModeShared;
        desc.usage = (MTLTextureUsage)usage_raw;
        tex = [d newTextureWithDescriptor:desc];
        if (tex == nil) {
            bm_set_err("newTextureWithDescriptor returned nil");
            goto done;
        }
        ret = bm_alloc_handle(tex, BM_KIND_TEXTURE, 0, 0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(tex);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_texture_width(uint64_t tex) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLTexture> t = nil;
    @try {
        t = bm_get_handle(tex, BM_KIND_TEXTURE, NULL, NULL);
        if (t == nil) {
            goto done;
        }
        ret = (uint64_t)t.width;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(t);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_texture_height(uint64_t tex) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLTexture> t = nil;
    @try {
        t = bm_get_handle(tex, BM_KIND_TEXTURE, NULL, NULL);
        if (t == nil) {
            goto done;
        }
        ret = (uint64_t)t.height;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(t);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_texture_read_rgba8(
    uint64_t tex,
    uint64_t x,
    uint64_t y,
    uint64_t w,
    uint64_t h,
    uint8_t *out,
    size_t cap
) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLTexture> t = nil;
    @try {
        bm_clear_err();
        t = bm_get_handle(tex, BM_KIND_TEXTURE, NULL, NULL);
        if (t == nil) {
            goto done;
        }
        if (t.textureType != MTLTextureType2D) {
            bm_set_err("texture_read_rgba8 requires a 2D texture (got textureType=%lu)", (unsigned long)t.textureType);
            goto done;
        }
        MTLStorageMode sm = t.storageMode;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        bool cpu_readable = (sm == MTLStorageModeShared || sm == MTLStorageModeManaged);
#pragma clang diagnostic pop
        if (!cpu_readable) {
            bm_set_err("texture storage mode %lu is not CPU-readable", (unsigned long)sm);
            goto done;
        }
        if (!bm_is_rgba8_format(t.pixelFormat)) {
            bm_set_err("texture pixel format %lu is not a 4-byte RGBA8/BGRA8 format", (unsigned long)t.pixelFormat);
            goto done;
        }
        uint64_t tw = (uint64_t)t.width;
        uint64_t th = (uint64_t)t.height;
        if (x > tw || w > tw - x || y > th || h > th - y) {
            bm_set_err(
                "texture read region (%llu,%llu %llux%llu) out of bounds for %llux%llu",
                (unsigned long long)x,
                (unsigned long long)y,
                (unsigned long long)w,
                (unsigned long long)h,
                (unsigned long long)tw,
                (unsigned long long)th
            );
            goto done;
        }
        if (w == 0 || h == 0) {
            ret = 0;
            goto done;
        }
        if (w > UINT64_MAX / 4) {
            bm_set_err("texture read row byte size overflow");
            goto done;
        }
        uint64_t row_bytes = w * 4;
        if (h > UINT64_MAX / row_bytes) {
            bm_set_err("texture read total byte size overflow");
            goto done;
        }
        uint64_t total_bytes = row_bytes * h;
        if (total_bytes > (uint64_t)cap) {
            bm_set_err(
                "texture read output buffer too small: need=%llu cap=%zu",
                (unsigned long long)total_bytes,
                cap
            );
            goto done;
        }
        if (out == NULL) {
            bm_set_err("texture read output pointer is NULL");
            goto done;
        }
        MTLRegion region = MTLRegionMake2D((NSUInteger)x, (NSUInteger)y, (NSUInteger)w, (NSUInteger)h);
        [t getBytes:out bytesPerRow:(NSUInteger)row_bytes fromRegion:region mipmapLevel:0];
        ret = 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(t);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_render_pipeline(uint64_t dev, uint64_t vert_fn, uint64_t frag_fn, uint64_t color0_fmt_raw) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id<MTLFunction> vf = nil;
    id<MTLFunction> ff = nil;
    MTLRenderPipelineDescriptor *desc = nil;
    id<MTLRenderPipelineState> pso = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        vf = bm_get_handle(vert_fn, BM_KIND_FUNCTION, NULL, NULL);
        if (vf == nil) {
            goto done;
        }
        if (vf.device != d) {
            bm_set_err("vertex function belongs to a different Metal device");
            goto done;
        }
        if (vf.functionType != MTLFunctionTypeVertex) {
            bm_set_err("render pipeline requires a vertex function (got functionType=%lu)", (unsigned long)vf.functionType);
            goto done;
        }
        uint8_t raster_enabled = 0;
        uint64_t stored_fmt = 0;
        if (frag_fn != 0) {
            ff = bm_get_handle(frag_fn, BM_KIND_FUNCTION, NULL, NULL);
            if (ff == nil) {
                goto done;
            }
            if (ff.device != d) {
                bm_set_err("fragment function belongs to a different Metal device");
                goto done;
            }
            if (ff.functionType != MTLFunctionTypeFragment) {
                bm_set_err("render pipeline fragment argument is not a fragment function (got functionType=%lu)", (unsigned long)ff.functionType);
                goto done;
            }
            if (color0_fmt_raw != 0 && !bm_is_valid_shared_color_format(color0_fmt_raw)) {
                bm_set_err("unsupported or invalid render pipeline color0 pixel format %llu", (unsigned long long)color0_fmt_raw);
                goto done;
            }
            raster_enabled = 1;
            stored_fmt = color0_fmt_raw;
        }
        desc = [[MTLRenderPipelineDescriptor alloc] init];
        if (desc == nil) {
            bm_set_err("MTLRenderPipelineDescriptor alloc/init returned nil");
            goto done;
        }
        desc.vertexFunction = vf;
        if (ff == nil) {
            desc.rasterizationEnabled = NO;
        } else {
            desc.fragmentFunction = ff;
            if (color0_fmt_raw != 0) {
                desc.colorAttachments[0].pixelFormat = (MTLPixelFormat)color0_fmt_raw;
            }
        }
        NSError *err = nil;
        pso = [d newRenderPipelineStateWithDescriptor:desc error:&err];
        if (pso == nil) {
            bm_set_nserror("newRenderPipelineStateWithDescriptor failed", err);
            goto done;
        }
        ret = bm_alloc_handle(pso, BM_KIND_RENDER_PSO, raster_enabled, stored_fmt);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(pso);
        bm_release_nothrow(desc);
        bm_release_nothrow(ff);
        bm_release_nothrow(vf);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_mesh_pipeline(
    uint64_t dev,
    uint64_t obj_fn,
    uint64_t mesh_fn,
    uint64_t frag_fn,
    uint64_t color0_fmt_raw,
    uint64_t payload_len
) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id<MTLFunction> of = nil;
    id<MTLFunction> mf = nil;
    id<MTLFunction> ff = nil;
    MTLMeshRenderPipelineDescriptor *desc = nil;
    id<MTLRenderPipelineState> pso = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        if (![d supportsFamily:MTLGPUFamilyMetal3]) {
            bm_set_err("device does not support MTLGPUFamilyMetal3 required for mesh pipelines");
            goto done;
        }
        if (payload_len > 16384) {
            bm_set_err("mesh pipeline payload_len %llu exceeds maximum 16384", (unsigned long long)payload_len);
            goto done;
        }
        if (obj_fn != 0) {
            of = bm_get_handle(obj_fn, BM_KIND_FUNCTION, NULL, NULL);
            if (of == nil) {
                goto done;
            }
            if (of.device != d) {
                bm_set_err("object function belongs to a different Metal device");
                goto done;
            }
            if (of.functionType != MTLFunctionTypeObject) {
                bm_set_err("mesh pipeline object argument is not an object function (got functionType=%lu)", (unsigned long)of.functionType);
                goto done;
            }
        } else if (payload_len != 0) {
            bm_set_err("mesh pipeline payload_len must be 0 when obj_fn is null");
            goto done;
        }
        mf = bm_get_handle(mesh_fn, BM_KIND_FUNCTION, NULL, NULL);
        if (mf == nil) {
            goto done;
        }
        if (mf.device != d) {
            bm_set_err("mesh function belongs to a different Metal device");
            goto done;
        }
        if (mf.functionType != MTLFunctionTypeMesh) {
            bm_set_err("mesh pipeline requires a mesh function (got functionType=%lu)", (unsigned long)mf.functionType);
            goto done;
        }
        uint8_t raster_enabled = 0;
        uint64_t stored_fmt = 0;
        if (frag_fn != 0) {
            ff = bm_get_handle(frag_fn, BM_KIND_FUNCTION, NULL, NULL);
            if (ff == nil) {
                goto done;
            }
            if (ff.device != d) {
                bm_set_err("fragment function belongs to a different Metal device");
                goto done;
            }
            if (ff.functionType != MTLFunctionTypeFragment) {
                bm_set_err("mesh pipeline fragment argument is not a fragment function (got functionType=%lu)", (unsigned long)ff.functionType);
                goto done;
            }
            if (color0_fmt_raw != 0 && !bm_is_valid_shared_color_format(color0_fmt_raw)) {
                bm_set_err("unsupported or invalid mesh pipeline color0 pixel format %llu", (unsigned long long)color0_fmt_raw);
                goto done;
            }
            raster_enabled = 1;
            stored_fmt = color0_fmt_raw;
        }
        desc = [[MTLMeshRenderPipelineDescriptor alloc] init];
        if (desc == nil) {
            bm_set_err("MTLMeshRenderPipelineDescriptor alloc/init returned nil");
            goto done;
        }
        if (of != nil) {
            desc.objectFunction = of;
        }
        desc.meshFunction = mf;
        if (ff == nil) {
            desc.rasterizationEnabled = NO;
        } else {
            desc.fragmentFunction = ff;
            if (color0_fmt_raw != 0) {
                desc.colorAttachments[0].pixelFormat = (MTLPixelFormat)color0_fmt_raw;
            }
        }
        if (payload_len > 0) {
            desc.payloadMemoryLength = (NSUInteger)payload_len;
        }
        NSError *err = nil;
        pso = [d newRenderPipelineStateWithMeshDescriptor:desc
                                                  options:MTLPipelineOptionNone
                                               reflection:nil
                                                    error:&err];
        if (pso == nil) {
            bm_set_nserror("newRenderPipelineStateWithMeshDescriptor failed", err);
            goto done;
        }
        ret = bm_alloc_handle_ex(pso, BM_KIND_MESH_PSO, raster_enabled, (of != nil) ? 1u : 0u, 0u, stored_fmt);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(pso);
        bm_release_nothrow(desc);
        bm_release_nothrow(ff);
        bm_release_nothrow(mf);
        bm_release_nothrow(of);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_dispatch_compute_grid_ex(
    uint64_t queue,
    uint64_t pso,
    const uint64_t *bufs,
    size_t nbufs,
    const uint64_t *slots,
    size_t nslots,
    const uint64_t *texs,
    size_t ntexs,
    const uint64_t *tslots,
    size_t ntslots,
    uint64_t tg_mem_bytes,
    uint64_t tg_mem_slot,
    uint64_t gx,
    uint64_t gy,
    uint64_t gz,
    uint64_t tx,
    uint64_t ty,
    uint64_t tz,
    const uint64_t *use_handles,
    size_t use_count,
    const uint64_t *use_usages,
    size_t usage_count
) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLCommandQueue> q = nil;
    id<MTLComputePipelineState> pipeline = nil;
    id<MTLBuffer> bound_bufs[31] = { nil };
    id<MTLTexture> bound_texs[128] = { nil };
    id use_res[256] = { nil };
    size_t retained_use_count = 0;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    bool ended = false;
    bool committed = false;
    bool completed = false;
    @try {
        bm_clear_err();
        g_last_gpu_ns = 0;
        q = bm_get_handle(queue, BM_KIND_QUEUE, NULL, NULL);
        if (q == nil) {
            goto done;
        }
        uint8_t pso_flags = 0;
        pipeline = bm_get_handle_ex(pso, BM_KIND_COMPUTE_PSO, NULL, &pso_flags, NULL, NULL);
        if (pipeline == nil) {
            goto done;
        }
        id<MTLDevice> dev = q.device;
        if (dev == nil || pipeline.device != dev) {
            bm_set_err("compute pipeline belongs to a different Metal device");
            goto done;
        }
        if (nbufs != nslots) {
            bm_set_err("buffer count (%zu) does not match slot count (%zu)", nbufs, nslots);
            goto done;
        }
        if (ntexs != ntslots) {
            bm_set_err("texture count (%zu) does not match slot count (%zu)", ntexs, ntslots);
            goto done;
        }
        if (nbufs > 0 && (bufs == NULL || slots == NULL)) {
            bm_set_err("buffer/slot slice pointer is NULL with non-zero length %zu", nbufs);
            goto done;
        }
        if (ntexs > 0 && (texs == NULL || tslots == NULL)) {
            bm_set_err("texture/slot slice pointer is NULL with non-zero length %zu", ntexs);
            goto done;
        }
        if (use_count != usage_count) {
            bm_set_err("useResource handle count (%zu) does not match usage count (%zu)", use_count, usage_count);
            goto done;
        }
        if (use_count > 256) {
            bm_set_err("useResource count %zu exceeds limit 256", use_count);
            goto done;
        }
        if (use_count > 0 && (use_handles == NULL || use_usages == NULL)) {
            bm_set_err("useResource pointer is NULL with non-zero count %zu", use_count);
            goto done;
        }
        if (gx == 0 || gy == 0 || gz == 0) {
            bm_set_err("grid dimensions must all be greater than zero");
            goto done;
        }
        if (gx > (uint64_t)UINT32_MAX || gy > (uint64_t)UINT32_MAX || gz > (uint64_t)UINT32_MAX) {
            bm_set_err(
                "grid dimensions (%llu,%llu,%llu) exceed UINT32_MAX",
                (unsigned long long)gx,
                (unsigned long long)gy,
                (unsigned long long)gz
            );
            goto done;
        }
        if (tg_mem_bytes > 0 && tg_mem_slot >= 31) {
            bm_set_err("threadgroup memory slot %llu exceeds Metal limit (0..30)", (unsigned long long)tg_mem_slot);
            goto done;
        }
        if ((tg_mem_bytes % 16) != 0) {
            bm_set_err("threadgroup memory length %llu must be a multiple of 16 bytes", (unsigned long long)tg_mem_bytes);
            goto done;
        }
        if (!bm_validate_compute_tg(
                0,
                pipeline,
                pso_flags,
                dev.maxThreadsPerThreadgroup,
                (uint64_t)dev.maxThreadgroupMemoryLength,
                tg_mem_bytes,
                tx,
                ty,
                tz)) {
            goto done;
        }
        if ((gx % tx != 0) || (gy % ty != 0) || (gz % tz != 0)) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            bool supports_nonuniform =
                [dev supportsFamily:MTLGPUFamilyApple4] || [dev supportsFamily:MTLGPUFamilyMac2];
#pragma clang diagnostic pop
            if (!supports_nonuniform) {
                bm_set_err(
                    "non-uniform grid (%llu,%llu,%llu) with threadgroup (%llu,%llu,%llu) requires Apple4 or Mac2 GPU family",
                    (unsigned long long)gx,
                    (unsigned long long)gy,
                    (unsigned long long)gz,
                    (unsigned long long)tx,
                    (unsigned long long)ty,
                    (unsigned long long)tz
                );
                goto done;
            }
        }

        for (size_t i = 0; i < nbufs; i++) {
            uint64_t slot = slots[i];
            if (slot >= 31) {
                bm_set_err("buffer slot %llu at index %zu exceeds Metal limit (0..30)", (unsigned long long)slot, i);
                goto done;
            }
            id<MTLBuffer> b = bm_get_handle(bufs[i], BM_KIND_BUFFER, NULL, NULL);
            if (b == nil) {
                goto done;
            }
            id<MTLBuffer> prev = bound_bufs[slot];
            bound_bufs[slot] = b;
            bm_release_nothrow(prev);
            if (b.device != dev) {
                bm_set_err("buffer at index %zu belongs to a different Metal device", i);
                goto done;
            }
        }

        for (size_t i = 0; i < ntexs; i++) {
            uint64_t slot = tslots[i];
            if (slot >= 128) {
                bm_set_err("texture slot %llu at index %zu exceeds Metal limit (0..127)", (unsigned long long)slot, i);
                goto done;
            }
            id<MTLTexture> t = bm_get_handle(texs[i], BM_KIND_TEXTURE, NULL, NULL);
            if (t == nil) {
                goto done;
            }
            id<MTLTexture> prev = bound_texs[slot];
            bound_texs[slot] = t;
            bm_release_nothrow(prev);
            if (t.device != dev) {
                bm_set_err("texture at index %zu belongs to a different Metal device", i);
                goto done;
            }
            if (t.storageMode == MTLStorageModeMemoryless) {
                bm_set_err("compute texture at index %zu cannot use memoryless storage", i);
                goto done;
            }
            MTLTextureUsage usage = t.usage;
            if (usage != MTLTextureUsageUnknown &&
                (usage & (MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite)) == 0) {
                bm_set_err("compute texture at index %zu lacks ShaderRead/ShaderWrite usage", i);
                goto done;
            }
        }

        for (size_t i = 0; i < use_count; i++) {
            uint64_t u = use_usages[i];
            if (u == 0 || (u & ~3ULL) != 0) {
                bm_set_err("useResource usage 0x%llx at index %zu is invalid (expected Read=1, Write=2)", (unsigned long long)u, i);
                goto done;
            }
            BmKind rkind = BM_KIND_NONE;
            uint8_t rflags = 0;
            uint8_t rflags2 = 0;
            id r = bm_get_resource_handle_ex(use_handles[i], &rkind, &rflags, &rflags2);
            if (r == nil) {
                goto done;
            }
            use_res[retained_use_count++] = r;
            if ((u & (uint64_t)MTLResourceUsageWrite) != 0 && bm_resource_is_readonly(rkind, rflags, rflags2)) {
                bm_set_err(
                    "useResource handle at index %zu cannot request write usage on a read-only %s",
                    i,
                    bm_kind_name((uint8_t)rkind)
                );
                goto done;
            }
            id<MTLDevice> rdev = nil;
            bool rmemless = false;
            if (!bm_resource_device_and_memoryless(r, rkind, &rdev, &rmemless)) {
                goto done;
            }
            if (rdev != dev) {
                bm_set_err("useResource handle at index %zu belongs to a different Metal device", i);
                goto done;
            }
            if (rmemless) {
                bm_set_err("useResource handle at index %zu cannot use memoryless storage", i);
                goto done;
            }
        }

        id<MTLCommandBuffer> cb_raw = [q commandBuffer];
        if (cb_raw == nil) {
            bm_set_err("commandBuffer returned nil");
            goto done;
        }
        cb = [cb_raw retain];
        enc = [cb computeCommandEncoder];
        if (enc == nil) {
            bm_set_err("computeCommandEncoder returned nil");
            goto done;
        }
        [enc setComputePipelineState:pipeline];
        for (size_t s = 0; s < 31; s++) {
            if (bound_bufs[s] != nil) {
                [enc setBuffer:bound_bufs[s] offset:0 atIndex:s];
            }
        }
        for (size_t s = 0; s < 128; s++) {
            if (bound_texs[s] != nil) {
                [enc setTexture:bound_texs[s] atIndex:s];
            }
        }
        if (tg_mem_bytes > 0) {
            [enc setThreadgroupMemoryLength:(NSUInteger)tg_mem_bytes atIndex:(NSUInteger)tg_mem_slot];
        }
        for (size_t i = 0; i < retained_use_count; i++) {
            [enc useResource:(id<MTLResource>)use_res[i] usage:(MTLResourceUsage)use_usages[i]];
        }
        [enc dispatchThreads:MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, (NSUInteger)gz)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)tx, (NSUInteger)ty, (NSUInteger)tz)];
        [enc endEncoding];
        ended = true;

        [cb commit];
        committed = true;
        [cb waitUntilCompleted];
        completed = true;
        g_last_gpu_ns = bm_cb_gpu_ns(cb);
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            bm_set_nserror("compute command buffer failed", cb.error);
            goto done;
        }
        ret = 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        if (enc != nil && !ended) {
            @try {
                [enc endEncoding];
            } @catch (id ignored) {
                (void)ignored;
            }
        }
        if (committed && !completed && cb != nil) {
            @try {
                [cb waitUntilCompleted];
                completed = true;
            } @catch (id ignored) {
                (void)ignored;
            }
        }
        bool can_release_inflight = (!committed || completed);
        bm_release_inflight_nothrow(can_release_inflight, cb);
        for (size_t i = 0; i < retained_use_count; i++) {
            if (use_res[i] != nil) {
                bm_release_inflight_nothrow(can_release_inflight, use_res[i]);
            }
        }
        for (size_t s = 0; s < 128; s++) {
            if (bound_texs[s] != nil) {
                bm_release_inflight_nothrow(can_release_inflight, bound_texs[s]);
            }
        }
        for (size_t s = 0; s < 31; s++) {
            if (bound_bufs[s] != nil) {
                bm_release_inflight_nothrow(can_release_inflight, bound_bufs[s]);
            }
        }
        bm_release_inflight_nothrow(can_release_inflight, pipeline);
        bm_release_inflight_nothrow(can_release_inflight, q);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_dispatch_compute_grid(
    uint64_t queue,
    uint64_t pso,
    const uint64_t *bufs,
    size_t nbufs,
    const uint64_t *slots,
    size_t nslots,
    const uint64_t *texs,
    size_t ntexs,
    const uint64_t *tslots,
    size_t ntslots,
    uint64_t tg_mem_bytes,
    uint64_t tg_mem_slot,
    uint64_t gx,
    uint64_t gy,
    uint64_t gz,
    uint64_t tx,
    uint64_t ty,
    uint64_t tz
) {
    return bm_dispatch_compute_grid_ex(
        queue, pso, bufs, nbufs, slots, nslots, texs, ntexs, tslots, ntslots,
        tg_mem_bytes, tg_mem_slot, gx, gy, gz, tx, ty, tz, NULL, 0, NULL, 0
    );
}

int32_t bm_render_clear_draw(
    uint64_t queue,
    uint64_t pso,
    uint64_t color_tex,
    uint64_t vert_count,
    float r,
    float g,
    float b,
    float a
) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLCommandQueue> q = nil;
    id<MTLTexture> tex = nil;
    id<MTLRenderPipelineState> rp = nil;
    id<MTLCommandBuffer> cb = nil;
    id<MTLRenderCommandEncoder> enc = nil;
    bool ended = false;
    bool committed = false;
    bool completed = false;
    @try {
        bm_clear_err();
        g_last_gpu_ns = 0;
        q = bm_get_handle(queue, BM_KIND_QUEUE, NULL, NULL);
        if (q == nil) {
            goto done;
        }
        id<MTLDevice> dev = q.device;
        if (dev == nil) {
            bm_set_err("command queue has no associated Metal device");
            goto done;
        }
        tex = bm_get_handle(color_tex, BM_KIND_TEXTURE, NULL, NULL);
        if (tex == nil) {
            goto done;
        }
        if (tex.device != dev) {
            bm_set_err("color texture belongs to a different Metal device");
            goto done;
        }
        if (tex.storageMode == MTLStorageModeMemoryless) {
            bm_set_err("memoryless color texture cannot be used with storeAction=Store");
            goto done;
        }
        if (tex.textureType != MTLTextureType2D) {
            bm_set_err("render_clear_draw requires a 2D texture (got textureType=%lu)", (unsigned long)tex.textureType);
            goto done;
        }
        if (tex.sampleCount != 1) {
            bm_set_err("render_clear_draw requires a single-sample texture (got sampleCount=%lu)", (unsigned long)tex.sampleCount);
            goto done;
        }
        if (bm_is_depth_stencil_format((uint64_t)tex.pixelFormat)) {
            bm_set_err("render_clear_draw does not accept depth/stencil texture format %lu", (unsigned long)tex.pixelFormat);
            goto done;
        }
        if ((tex.usage & MTLTextureUsageRenderTarget) == 0) {
            bm_set_err("color texture does not have MTLTextureUsageRenderTarget set");
            goto done;
        }
        if (pso == 0 && vert_count > 0) {
            bm_set_err("render_clear_draw requires a valid RenderPipeline when vert_count > 0");
            goto done;
        }
        if (vert_count > (uint64_t)UINT32_MAX) {
            bm_set_err("render vertex count (%llu) exceeds UINT32_MAX", (unsigned long long)vert_count);
            goto done;
        }
        if (pso != 0) {
            uint8_t raster_enabled = 0;
            uint8_t incompatible_mrt = 0;
            uint64_t color0_fmt = 0;
            rp = bm_get_handle_ex(pso, BM_KIND_RENDER_PSO, &raster_enabled, NULL, &incompatible_mrt, &color0_fmt);
            if (rp == nil) {
                goto done;
            }
            if (rp.device != dev) {
                bm_set_err("render pipeline belongs to a different Metal device");
                goto done;
            }
            if (raster_enabled == 0) {
                bm_set_err("render pipeline has rasterization disabled (no fragment function)");
                goto done;
            }
            if (incompatible_mrt != 0) {
                bm_set_err("render_clear_draw requires a single-color, non-depth, sampleCount=1 render pipeline");
                goto done;
            }
            if (color0_fmt != (uint64_t)tex.pixelFormat) {
                bm_set_err(
                    "render pipeline color0 format (%llu) does not match color texture format (%lu)",
                    (unsigned long long)color0_fmt,
                    (unsigned long)tex.pixelFormat
                );
                goto done;
            }
        }

        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        if (rpd == nil) {
            bm_set_err("renderPassDescriptor returned nil");
            goto done;
        }
        rpd.colorAttachments[0].texture = tex;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        rpd.colorAttachments[0].clearColor = MTLClearColorMake((double)r, (double)g, (double)b, (double)a);

        id<MTLCommandBuffer> cb_raw = [q commandBuffer];
        if (cb_raw == nil) {
            bm_set_err("commandBuffer returned nil");
            goto done;
        }
        cb = [cb_raw retain];
        enc = [cb renderCommandEncoderWithDescriptor:rpd];
        if (enc == nil) {
            bm_set_err("renderCommandEncoderWithDescriptor returned nil");
            goto done;
        }
        if (rp != nil && vert_count > 0) {
            [enc setRenderPipelineState:rp];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:(NSUInteger)vert_count];
        }
        [enc endEncoding];
        ended = true;

        [cb commit];
        committed = true;
        [cb waitUntilCompleted];
        completed = true;
        g_last_gpu_ns = bm_cb_gpu_ns(cb);
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            bm_set_nserror("render command buffer failed", cb.error);
            goto done;
        }
        ret = 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        if (enc != nil && !ended) {
            @try {
                [enc endEncoding];
            } @catch (id ignored) {
                (void)ignored;
            }
        }
        if (committed && !completed && cb != nil) {
            @try {
                [cb waitUntilCompleted];
                completed = true;
            } @catch (id ignored) {
                (void)ignored;
            }
        }
        bool can_release_inflight = (!committed || completed);
        bm_release_inflight_nothrow(can_release_inflight, cb);
        bm_release_inflight_nothrow(can_release_inflight, rp);
        bm_release_inflight_nothrow(can_release_inflight, tex);
        bm_release_inflight_nothrow(can_release_inflight, q);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

// --- Tensor & Metal 4 helpers ---

static uint64_t bm_tensor_dtype_bits(uint64_t raw) {
    switch (raw) {
        case 149: // UInt2
        case 150: // Int2
            return 2;
        case 143: // Int4
        case 144: // UInt4
        case 148: // MetalFloat4E2M1
            return 4;
        case 45:  // Int8
        case 49:  // UInt8
        case 141: // MetalFloat8E5M2
        case 142: // MetalFloat8E4M3
        case 145: // MetalFloat8UE8M0
            return 8;
        case 16:  // Float16
        case 37:  // Int16
        case 41:  // UInt16
        case 121: // BFloat16
            return 16;
        case 3:   // Float32
        case 29:  // Int32
        case 33:  // UInt32
            return 32;
        default:
            return 0;
    }
}

static bool bm_tensor_dtype_is_format(uint64_t raw) {
    switch (raw) {
        case 141:
        case 142:
        case 143:
        case 144:
        case 145:
        case 148:
        case 149:
        case 150:
            return true;
        default:
            return false;
    }
}

static bool bm_validate_primary_tensor_dtype(uint64_t raw) {
    if (raw == 145) {
        bm_set_err("MTLTensorDataTypeMetalFloat8UE8M0 (145) is not valid as a primary tensor data plane");
        return false;
    }
    switch (raw) {
        case 3:
        case 16:
        case 29:
        case 33:
        case 37:
        case 41:
        case 45:
        case 49:
        case 121:
            return true;
        case 143:
        case 144:
            if (@available(macOS 26.4, *)) {
                return true;
            }
            bm_set_err("tensor data type %llu requires macOS 26.4 or later", (unsigned long long)raw);
            return false;
        case 141:
        case 142:
        case 148:
        case 149:
        case 150:
            if (@available(macOS 27.0, *)) {
                return true;
            }
            bm_set_err("tensor data type %llu requires macOS 27.0 or later", (unsigned long long)raw);
            return false;
        default:
            bm_set_err("unsupported or invalid tensor data type %llu", (unsigned long long)raw);
            return false;
    }
}

static bool bm_validate_extents_u64(
    const uint64_t *vals,
    uint64_t rank,
    bool require_nonzero,
    const char *label
) {
    if (rank == 0 || rank > 16) {
        bm_set_err("%s rank %llu out of valid range (1..=16)", label, (unsigned long long)rank);
        return false;
    }
    if (vals == NULL) {
        bm_set_err("%s pointer is NULL", label);
        return false;
    }
    for (uint64_t i = 0; i < rank; i++) {
        if (require_nonzero && vals[i] == 0) {
            bm_set_err("%s[%llu] must be greater than zero", label, (unsigned long long)i);
            return false;
        }
        if (vals[i] > (uint64_t)NSIntegerMax) {
            bm_set_err(
                "%s[%llu] (%llu) exceeds NSIntegerMax",
                label,
                (unsigned long long)i,
                (unsigned long long)vals[i]
            );
            return false;
        }
    }
    return true;
}

static bool bm_validate_strides_and_min_bytes(
    const uint64_t *dims,
    const uint64_t *strides,
    uint64_t rank,
    uint64_t bits,
    bool require_stride0_one,
    uint64_t *out_bytes
) {
    if (dims == NULL || strides == NULL || out_bytes == NULL) {
        bm_set_err("tensor dimensions/strides pointer is NULL");
        return false;
    }
    if (!bm_validate_extents_u64(dims, rank, true, "tensor dimensions") ||
        !bm_validate_extents_u64(strides, rank, true, "tensor strides")) {
        return false;
    }
    if (bits != 2 && bits != 4 && bits != 8 && bits != 16 && bits != 32) {
        bm_set_err("invalid tensor element bit width %llu", (unsigned long long)bits);
        return false;
    }
    if (require_stride0_one && strides[0] != 1) {
        if (bits < 8) {
            bm_set_err("sub-byte tensor strides[0] must be 1 (got %llu)", (unsigned long long)strides[0]);
        } else {
            bm_set_err("tensor strides[0] must be 1 (got %llu)", (unsigned long long)strides[0]);
        }
        return false;
    }
    uint64_t epb = (bits < 8) ? (8 / bits) : 1;
    uint64_t bpe = (bits >= 8) ? (bits / 8) : 0;
    if (bpe >= 1) {
        for (uint64_t i = 0; i < rank; i++) {
            if (strides[i] > UINT64_MAX / bpe) {
                bm_set_err(
                    "tensor strides[%llu] (%llu) overflows byte stride for %llu-byte elements",
                    (unsigned long long)i,
                    (unsigned long long)strides[i],
                    (unsigned long long)bpe
                );
                return false;
            }
        }
    }
    for (uint64_t i = 1; i < rank; i++) {
        if (strides[i - 1] > UINT64_MAX / dims[i - 1]) {
            bm_set_err("tensor stride monotonicity check overflow at axis %llu", (unsigned long long)i);
            return false;
        }
        uint64_t min_stride = strides[i - 1] * dims[i - 1];
        if (strides[i] < min_stride) {
            bm_set_err(
                "tensor strides[%llu] (%llu) must be >= strides[%llu]*dims[%llu] (%llu)",
                (unsigned long long)i,
                (unsigned long long)strides[i],
                (unsigned long long)(i - 1),
                (unsigned long long)(i - 1),
                (unsigned long long)min_stride
            );
            return false;
        }
        if (epb > 1 && (strides[i] % epb) != 0) {
            bm_set_err(
                "sub-byte tensor strides[%llu] (%llu) must be a multiple of %llu elements (byte-aligned)",
                (unsigned long long)i,
                (unsigned long long)strides[i],
                (unsigned long long)epb
            );
            return false;
        }
    }
    uint64_t max_idx = 0;
    for (uint64_t i = 0; i < rank; i++) {
        uint64_t span = dims[i] - 1;
        if (span > 0 && strides[i] > UINT64_MAX / span) {
            bm_set_err("tensor byte length overflow at axis %llu", (unsigned long long)i);
            return false;
        }
        uint64_t term = span * strides[i];
        if (term > UINT64_MAX - max_idx) {
            bm_set_err("tensor max element index overflow at axis %llu", (unsigned long long)i);
            return false;
        }
        max_idx += term;
    }
    if (max_idx == UINT64_MAX) {
        bm_set_err("tensor element count overflow");
        return false;
    }
    uint64_t elem_count = max_idx + 1;
    uint64_t min_bytes = 0;
    if (bits < 8) {
        min_bytes = (elem_count - 1) / epb + 1;
    } else {
        if (elem_count > UINT64_MAX / bpe) {
            bm_set_err("tensor byte length overflow");
            return false;
        }
        min_bytes = elem_count * bpe;
    }
    *out_bytes = min_bytes;
    return true;
}

static MTLTensorExtents *bm_make_tensor_extents(
    const uint64_t *vals,
    uint64_t rank,
    const char *label
) API_AVAILABLE(macos(26.0)) NS_RETURNS_RETAINED;
static MTLTensorExtents *bm_make_tensor_extents(
    const uint64_t *vals,
    uint64_t rank,
    const char *label
) {
    if (!bm_validate_extents_u64(vals, rank, false, label)) {
        return nil;
    }
    NSInteger tmp[MTL_TENSOR_MAX_RANK];
    for (uint64_t i = 0; i < rank; i++) {
        tmp[i] = (NSInteger)vals[i];
    }
    MTLTensorExtents *ext = [[MTLTensorExtents alloc] initWithRank:(NSUInteger)rank values:tmp];
    if (ext == nil) {
        bm_set_err("MTLTensorExtents initWithRank failed for %s", label);
    }
    return ext;
}

static bool bm_tensor_has_scales_plane(id<MTLTensor> t) API_AVAILABLE(macos(26.0)) {
    if (@available(macOS 27.0, *)) {
        NSArray<id<MTLTensorAuxiliaryPlane>> *planes = t.auxiliaryPlanes;
        for (id<MTLTensorAuxiliaryPlane> p in planes) {
            if (p.planeType == MTLTensorPlaneTypeScales) {
                return true;
            }
        }
    }
    return false;
}

static bool bm_attach_ue8m0_scales(MTLTensorDescriptor *td, uint64_t rank) API_AVAILABLE(macos(27.0)) {
    bool ok = false;
    MTLTensorAuxiliaryPlaneDescriptor *aux_desc = nil;
    MTLTensorExtents *bf_ext = nil;
    MTLTensorAuxiliaryPlaneDescriptorMap *aux_map = nil;
    @try {
        if (rank == 0 || rank > MTL_TENSOR_MAX_RANK) {
            bm_set_err("scale block factors rank %llu out of valid range (1..=16)", (unsigned long long)rank);
            goto done;
        }
        uint64_t bf_vals[MTL_TENSOR_MAX_RANK];
        for (uint64_t i = 0; i < rank; i++) {
            bf_vals[i] = (i == 0) ? 32 : 1;
        }
        bf_ext = bm_make_tensor_extents(bf_vals, rank, "scale block factors");
        if (bf_ext == nil) {
            goto done;
        }
        aux_desc = [[MTLTensorAuxiliaryPlaneDescriptor alloc] init];
        if (aux_desc == nil) {
            bm_set_err("MTLTensorAuxiliaryPlaneDescriptor alloc/init returned nil");
            goto done;
        }
        aux_desc.dataType = MTLTensorDataTypeMetalFloat8UE8M0;
        aux_desc.blockFactors = bf_ext;
        aux_map = [[MTLTensorAuxiliaryPlaneDescriptorMap alloc] init];
        if (aux_map == nil) {
            bm_set_err("MTLTensorAuxiliaryPlaneDescriptorMap alloc/init returned nil");
            goto done;
        }
        [aux_map setDescriptor:aux_desc forPlane:MTLTensorPlaneTypeScales];
        td.auxiliaryPlanes = aux_map;
        ok = true;
    done:;
    } @finally {
        bm_release_nothrow(aux_map);
        bm_release_nothrow(aux_desc);
        bm_release_nothrow(bf_ext);
    }
    return ok;
}

static bool bm_tensor_plane_info(
    id<MTLTensor> t,
    uint64_t plane,
    uint64_t out_dims[16],
    uint64_t *out_rank,
    uint64_t *out_bits
) API_AVAILABLE(macos(26.0)) {
    if (plane != 0 && plane != 1) {
        bm_set_err("invalid tensor plane %llu (expected 0=data or 1=scales)", (unsigned long long)plane);
        return false;
    }
    MTLTensorExtents *ext = t.dimensions;
    if (ext == nil) {
        bm_set_err("tensor dimensions are nil");
        return false;
    }
    uint64_t rank = (uint64_t)ext.rank;
    if (rank == 0 || rank > 16) {
        bm_set_err("tensor rank %llu out of valid range (1..=16)", (unsigned long long)rank);
        return false;
    }
    for (uint64_t i = 0; i < rank; i++) {
        NSInteger v = [ext extentAtDimensionIndex:(NSUInteger)i];
        if (v <= 0) {
            bm_set_err("tensor dimension[%llu] is invalid (%ld)", (unsigned long long)i, (long)v);
            return false;
        }
        out_dims[i] = (uint64_t)v;
    }
    if (plane == 0) {
        NSInteger dt = (NSInteger)t.dataType;
        uint64_t bits = (dt >= 0) ? bm_tensor_dtype_bits((uint64_t)dt) : 0;
        if (bits == 0) {
            bm_set_err("tensor has unsupported data type %ld", (long)dt);
            return false;
        }
        *out_rank = rank;
        *out_bits = bits;
        return true;
    }
    if (@available(macOS 27.0, *)) {
        id<MTLTensorAuxiliaryPlane> found = nil;
        NSArray<id<MTLTensorAuxiliaryPlane>> *planes = t.auxiliaryPlanes;
        for (id<MTLTensorAuxiliaryPlane> p in planes) {
            if (p.planeType == MTLTensorPlaneTypeScales) {
                found = p;
                break;
            }
        }
        if (found == nil) {
            bm_set_err("tensor has no auxiliary scales plane");
            return false;
        }
        MTLTensorExtents *bf = found.blockFactors;
        if (bf == nil || (uint64_t)bf.rank != rank) {
            bm_set_err("tensor scales plane blockFactors rank mismatch");
            return false;
        }
        for (uint64_t i = 0; i < rank; i++) {
            NSInteger f = [bf extentAtDimensionIndex:(NSUInteger)i];
            if (f <= 0 || (out_dims[i] % (uint64_t)f) != 0) {
                bm_set_err("tensor scales plane block factor %ld invalid at axis %llu", (long)f, (unsigned long long)i);
                return false;
            }
            out_dims[i] /= (uint64_t)f;
        }
        NSInteger sdt = (NSInteger)found.dataType;
        uint64_t sbits = (sdt >= 0) ? bm_tensor_dtype_bits((uint64_t)sdt) : 0;
        if (sbits == 0) {
            bm_set_err("tensor scales plane has unsupported data type %ld", (long)sdt);
            return false;
        }
        *out_rank = rank;
        *out_bits = sbits;
        return true;
    }
    bm_set_err("multi-plane tensor scales require macOS 27.0 or later");
    return false;
}

static bool bm_validate_tensor_slice(
    id<MTLTensor> t,
    uint64_t plane,
    const uint64_t *origin,
    const uint64_t *dims,
    const uint64_t *strides,
    uint64_t rank,
    uint64_t byte_len,
    const void *buf_ptr,
    const char *op_name
) API_AVAILABLE(macos(26.0)) {
    if (t.storageMode != MTLStorageModeShared) {
        bm_set_err("%s requires a shared-storage tensor (got storageMode=%lu)", op_name, (unsigned long)t.storageMode);
        return false;
    }
    uint64_t plane_dims[16] = { 0 };
    uint64_t t_rank = 0;
    uint64_t bits = 0;
    if (!bm_tensor_plane_info(t, plane, plane_dims, &t_rank, &bits)) {
        return false;
    }
    if (rank != t_rank) {
        bm_set_err(
            "%s rank mismatch: expected %llu, got %llu",
            op_name,
            (unsigned long long)t_rank,
            (unsigned long long)rank
        );
        return false;
    }
    if (!bm_validate_extents_u64(origin, rank, false, "slice origin")) {
        return false;
    }
    uint64_t min_bytes = 0;
    if (!bm_validate_strides_and_min_bytes(dims, strides, rank, bits, bits < 8, &min_bytes)) {
        return false;
    }
    if (bits < 8) {
        uint64_t epb = 8 / bits;
        if ((origin[0] % epb) != 0) {
            bm_set_err(
                "%s origin[0] (%llu) must be a multiple of %llu elements for %llu-bit tensor",
                op_name,
                (unsigned long long)origin[0],
                (unsigned long long)epb,
                (unsigned long long)bits
            );
            return false;
        }
        if ((dims[0] % epb) != 0) {
            bm_set_err(
                "%s dims[0] (%llu) must be a multiple of %llu elements for %llu-bit tensor",
                op_name,
                (unsigned long long)dims[0],
                (unsigned long long)epb,
                (unsigned long long)bits
            );
            return false;
        }
    }
    for (uint64_t i = 0; i < rank; i++) {
        if (origin[i] > plane_dims[i] || dims[i] > plane_dims[i] - origin[i]) {
            bm_set_err(
                "%s slice out of bounds at axis %llu: origin=%llu dim=%llu plane_dim=%llu",
                op_name,
                (unsigned long long)i,
                (unsigned long long)origin[i],
                (unsigned long long)dims[i],
                (unsigned long long)plane_dims[i]
            );
            return false;
        }
    }
    if (byte_len < min_bytes) {
        bm_set_err(
            "%s buffer too small: need at least %llu bytes, got %llu",
            op_name,
            (unsigned long long)min_bytes,
            (unsigned long long)byte_len
        );
        return false;
    }
    if (buf_ptr == NULL) {
        bm_set_err("%s byte pointer is NULL", op_name);
        return false;
    }
    return true;
}

// --- Exported C ABI: Metal 4 & MTLTensor ---

int32_t bm_device_supports_metal4(uint64_t dev_h) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = 0;
    id<MTLDevice> d = nil;
    @try {
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        if (@available(macOS 26.0, *)) {
            ret = [d supportsFamily:(MTLGPUFamily)5002] ? 1 : 0;
        } else {
            ret = 0;
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_device_supports_neural_accelerators(uint64_t dev_h) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = 0;
    id<MTLDevice> d = nil;
    @try {
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        ret = [d supportsFamily:(MTLGPUFamily)1010] ? 1 : 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_device_supports_native_fp8(uint64_t dev_h) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = 0;
    id<MTLDevice> d = nil;
    @try {
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        ret = [d supportsFamily:(MTLGPUFamily)1011] ? 1 : 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_device_new_tensor(
    uint64_t dev_h,
    const uint64_t *dims,
    uint64_t rank,
    uint64_t dtype_raw,
    uint64_t usage_raw,
    int32_t has_scales_ue8m0
) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id dim_ext = nil;
    id td = nil;
    id ten = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 26.0, *)) {
            d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
            if (d == nil) {
                goto done;
            }
            if (!bm_validate_extents_u64(dims, rank, true, "tensor dimensions")) {
                goto done;
            }
            if (!bm_validate_primary_tensor_dtype(dtype_raw)) {
                goto done;
            }
            uint64_t bits = bm_tensor_dtype_bits(dtype_raw);
            bool is_format = bm_tensor_dtype_is_format(dtype_raw);
            bool scaled = (has_scales_ue8m0 != 0);
            const uint64_t allowed_usage = (uint64_t)(
                MTLTensorUsageCompute | MTLTensorUsageRender | MTLTensorUsageMachineLearning
            );
            if (usage_raw == 0) {
                bm_set_err("tensor usage must be non-zero");
                goto done;
            }
            if ((usage_raw & ~allowed_usage) != 0) {
                bm_set_err("tensor usage 0x%llx contains unsupported bits", (unsigned long long)usage_raw);
                goto done;
            }
            uint64_t total_elems = 1;
            for (uint64_t i = 0; i < rank; i++) {
                if (total_elems > UINT64_MAX / dims[i]) {
                    bm_set_err("tensor element count overflow at axis %llu", (unsigned long long)i);
                    goto done;
                }
                total_elems *= dims[i];
            }
            if (bits >= 8 && total_elems > UINT64_MAX / (bits / 8)) {
                bm_set_err("tensor byte length overflow");
                goto done;
            }
            if (scaled) {
                if (bits > 8) {
                    bm_set_err("scaled tensor requires data type <= 8 bits (got %llu bits)", (unsigned long long)bits);
                    goto done;
                }
                if ((usage_raw & (uint64_t)MTLTensorUsageMachineLearning) != 0) {
                    bm_set_err("multi-plane scaled tensors do not support MTLTensorUsageMachineLearning");
                    goto done;
                }
            }
            if ((is_format || scaled) && (dims[0] % 32) != 0) {
                bm_set_err(
                    "tensor dims[0] (%llu) must be a multiple of 32 for format/scaled tensors",
                    (unsigned long long)dims[0]
                );
                goto done;
            }
            MTLTensorExtents *dim_ext_t = bm_make_tensor_extents(dims, rank, "tensor dimensions");
            dim_ext = dim_ext_t;
            if (dim_ext_t == nil) {
                goto done;
            }
            MTLTensorDescriptor *td_t = [[MTLTensorDescriptor alloc] init];
            td = td_t;
            if (td_t == nil) {
                bm_set_err("MTLTensorDescriptor alloc/init returned nil");
                goto done;
            }
            td_t.dimensions = dim_ext_t;
            td_t.dataType = (MTLTensorDataType)dtype_raw;
            td_t.usage = (MTLTensorUsage)usage_raw;
            td_t.storageMode = MTLStorageModeShared;
            if (scaled) {
                if (@available(macOS 27.0, *)) {
                    if (!bm_attach_ue8m0_scales(td_t, rank)) {
                        goto done;
                    }
                } else {
                    bm_set_err("multi-plane UE8M0 scaled tensors require macOS 27.0 or later");
                    goto done;
                }
            }
            NSError *err = nil;
            ten = [d newTensorWithDescriptor:td_t error:&err];
            if (ten == nil) {
                bm_set_nserror("newTensorWithDescriptor failed", err);
                goto done;
            }
            ret = bm_alloc_handle(ten, BM_KIND_TENSOR, 0, 0);
        } else {
            bm_set_err("MTLTensor requires macOS 26.0 or later");
            goto done;
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(ten);
        bm_release_nothrow(td);
        bm_release_nothrow(dim_ext);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_device_new_tensor_from_buffers(
    uint64_t dev_h,
    uint64_t data_buf_h,
    uint64_t data_offset,
    uint64_t scale_buf_h,
    uint64_t scale_offset,
    const uint64_t *dims,
    const uint64_t *strides,
    uint64_t rank,
    uint64_t dtype_raw,
    uint64_t usage_raw
) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id<MTLBuffer> data_buf = nil;
    id<MTLBuffer> scale_buf = nil;
    id dim_ext = nil;
    id stride_ext = nil;
    id td = nil;
    id att = nil;
    id ten = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 26.0, *)) {
            d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
            if (d == nil) {
                goto done;
            }
            uint8_t data_flags = 0;
            uint8_t scale_flags = 0;
            data_buf = bm_get_handle_ex(data_buf_h, BM_KIND_BUFFER, NULL, &data_flags, NULL, NULL);
            if (data_buf == nil) {
                goto done;
            }
            if (data_buf.device != d) {
                bm_set_err("tensor data buffer belongs to a different Metal device");
                goto done;
            }
            bool scaled = (scale_buf_h != 0);
            if (!scaled && scale_offset != 0) {
                bm_set_err("tensor scale_offset must be 0 when scale_buf is null (got %llu)", (unsigned long long)scale_offset);
                goto done;
            }
            if (scaled) {
                scale_buf = bm_get_handle_ex(scale_buf_h, BM_KIND_BUFFER, NULL, &scale_flags, NULL, NULL);
                if (scale_buf == nil) {
                    goto done;
                }
                if (scale_buf.device != d) {
                    bm_set_err("tensor scale buffer belongs to a different Metal device");
                    goto done;
                }
                if (scale_buf.storageMode != data_buf.storageMode) {
                    bm_set_err("tensor data and scale buffers must have matching storage modes");
                    goto done;
                }
            }
            if (!bm_validate_primary_tensor_dtype(dtype_raw)) {
                goto done;
            }
            uint64_t bits = bm_tensor_dtype_bits(dtype_raw);
            bool is_format = bm_tensor_dtype_is_format(dtype_raw);
            const uint64_t allowed_usage = (uint64_t)(
                MTLTensorUsageCompute | MTLTensorUsageRender | MTLTensorUsageMachineLearning
            );
            if (usage_raw == 0) {
                bm_set_err("tensor usage must be non-zero");
                goto done;
            }
            if ((usage_raw & ~allowed_usage) != 0) {
                bm_set_err("tensor usage 0x%llx contains unsupported bits", (unsigned long long)usage_raw);
                goto done;
            }
            if (scaled) {
                if (bits > 8) {
                    bm_set_err("scaled tensor requires data type <= 8 bits (got %llu bits)", (unsigned long long)bits);
                    goto done;
                }
                if ((usage_raw & (uint64_t)MTLTensorUsageMachineLearning) != 0) {
                    bm_set_err("multi-plane scaled tensors do not support MTLTensorUsageMachineLearning");
                    goto done;
                }
            }
            uint64_t data_min_bytes = 0;
            if (!bm_validate_strides_and_min_bytes(dims, strides, rank, bits, true, &data_min_bytes)) {
                goto done;
            }
            if ((is_format || scaled) && (dims[0] % 32) != 0) {
                bm_set_err(
                    "tensor dims[0] (%llu) must be a multiple of 32 for format/scaled tensors",
                    (unsigned long long)dims[0]
                );
                goto done;
            }
            if ((usage_raw & (uint64_t)MTLTensorUsageMachineLearning) != 0) {
                if (data_offset != 0) {
                    bm_set_err("tensor data_offset must be 0 when MTLTensorUsageMachineLearning is set");
                    goto done;
                }
                if (rank >= 2) {
                    uint64_t ml_stride_align = 512 / bits; // 64 bytes in elements
                    if ((strides[1] % ml_stride_align) != 0) {
                        bm_set_err(
                            "ML tensor strides[1] (%llu) must be a multiple of %llu elements (64 bytes)",
                            (unsigned long long)strides[1],
                            (unsigned long long)ml_stride_align
                        );
                        goto done;
                    }
                    for (uint64_t i = 2; i < rank; i++) {
                        uint64_t expected = strides[i - 1] * dims[i - 1];
                        if (strides[i] != expected) {
                            bm_set_err(
                                "ML tensor strides[%llu] (%llu) must equal strides[%llu]*dims[%llu] (%llu)",
                                (unsigned long long)i,
                                (unsigned long long)strides[i],
                                (unsigned long long)(i - 1),
                                (unsigned long long)(i - 1),
                                (unsigned long long)expected
                            );
                            goto done;
                        }
                    }
                }
            }
            uint64_t data_align = is_format ? 128 : (bits / 8);
            if ((data_offset % data_align) != 0) {
                bm_set_err(
                    "tensor data_offset %llu must be aligned to %llu bytes",
                    (unsigned long long)data_offset,
                    (unsigned long long)data_align
                );
                goto done;
            }
            if (is_format) {
                uint64_t stride_align_elems = 1024 / bits; // 128 bytes in elements
                for (uint64_t i = 1; i < rank; i++) {
                    if ((strides[i] % stride_align_elems) != 0) {
                        bm_set_err(
                            "format tensor strides[%llu] (%llu) must be a multiple of %llu elements (128 bytes)",
                            (unsigned long long)i,
                            (unsigned long long)strides[i],
                            (unsigned long long)stride_align_elems
                        );
                        goto done;
                    }
                }
            }
            uint64_t data_buflen = (uint64_t)data_buf.length;
            if (data_offset > data_buflen || data_min_bytes > data_buflen - data_offset) {
                bm_set_err(
                    "tensor data buffer too small: offset=%llu need=%llu buffer_len=%llu",
                    (unsigned long long)data_offset,
                    (unsigned long long)data_min_bytes,
                    (unsigned long long)data_buflen
                );
                goto done;
            }
            if (scaled) {
                if ((scale_offset % 128) != 0) {
                    bm_set_err("tensor scale_offset %llu must be aligned to 128 bytes", (unsigned long long)scale_offset);
                    goto done;
                }
                uint64_t s_dims[MTL_TENSOR_MAX_RANK] = { 0 };
                uint64_t s_strides[MTL_TENSOR_MAX_RANK] = { 0 };
                s_dims[0] = dims[0] / 32;
                s_strides[0] = 1;
                for (uint64_t i = 1; i < rank; i++) {
                    if ((strides[i] % 32) != 0) {
                        bm_set_err(
                            "scaled tensor strides[%llu] (%llu) must be a multiple of 32 elements",
                            (unsigned long long)i,
                            (unsigned long long)strides[i]
                        );
                        goto done;
                    }
                    s_dims[i] = dims[i];
                    s_strides[i] = strides[i] / 32;
                }
                uint64_t scale_min_bytes = 0;
                if (!bm_validate_strides_and_min_bytes(s_dims, s_strides, rank, 8, true, &scale_min_bytes)) {
                    goto done;
                }
                uint64_t scale_buflen = (uint64_t)scale_buf.length;
                if (scale_offset > scale_buflen || scale_min_bytes > scale_buflen - scale_offset) {
                    bm_set_err(
                        "tensor scale buffer too small: offset=%llu need_min=%llu buffer_len=%llu",
                        (unsigned long long)scale_offset,
                        (unsigned long long)scale_min_bytes,
                        (unsigned long long)scale_buflen
                    );
                    goto done;
                }
            }
            MTLTensorExtents *dim_ext_t = bm_make_tensor_extents(dims, rank, "tensor dimensions");
            dim_ext = dim_ext_t;
            if (dim_ext_t == nil) {
                goto done;
            }
            MTLTensorExtents *stride_ext_t = bm_make_tensor_extents(strides, rank, "tensor strides");
            stride_ext = stride_ext_t;
            if (stride_ext_t == nil) {
                goto done;
            }
            MTLTensorDescriptor *td_t = [[MTLTensorDescriptor alloc] init];
            td = td_t;
            if (td_t == nil) {
                bm_set_err("MTLTensorDescriptor alloc/init returned nil");
                goto done;
            }
            td_t.dimensions = dim_ext_t;
            td_t.strides = stride_ext_t;
            td_t.dataType = (MTLTensorDataType)dtype_raw;
            td_t.usage = (MTLTensorUsage)usage_raw;
            td_t.resourceOptions = data_buf.resourceOptions;

            MTLSizeAndAlign sa = [d tensorSizeAndAlignWithDescriptor:td_t];
            if ((uint64_t)sa.size > data_buflen - data_offset) {
                bm_set_err(
                    "tensor data buffer too small for device requirement: offset=%llu need=%lu buffer_len=%llu",
                    (unsigned long long)data_offset,
                    (unsigned long)sa.size,
                    (unsigned long long)data_buflen
                );
                goto done;
            }
            if (sa.align > 1 && (data_offset % (uint64_t)sa.align) != 0) {
                bm_set_err(
                    "tensor data_offset %llu not aligned to device requirement %lu",
                    (unsigned long long)data_offset,
                    (unsigned long)sa.align
                );
                goto done;
            }

            NSError *err = nil;
            if (!scaled) {
                ten = [data_buf newTensorWithDescriptor:td_t offset:(NSUInteger)data_offset error:&err];
                if (ten == nil) {
                    bm_set_nserror("MTLBuffer newTensorWithDescriptor failed", err);
                    goto done;
                }
            } else {
                if (@available(macOS 27.0, *)) {
                    if (!bm_attach_ue8m0_scales(td_t, rank)) {
                        goto done;
                    }
                    MTLTensorBufferAttachments *att_t = [[MTLTensorBufferAttachments alloc] init];
                    att = att_t;
                    if (att_t == nil) {
                        bm_set_err("MTLTensorBufferAttachments alloc/init returned nil");
                        goto done;
                    }
                    [att_t setBuffer:data_buf offset:(NSUInteger)data_offset forPlane:MTLTensorPlaneTypeData];
                    [att_t setBuffer:scale_buf offset:(NSUInteger)scale_offset forPlane:MTLTensorPlaneTypeScales];
                    ten = [d newTensorWithDescriptor:td_t attachments:att_t error:&err];
                    if (ten == nil) {
                        bm_set_nserror("newTensorWithDescriptor:attachments: failed", err);
                        goto done;
                    }
                } else {
                    bm_set_err("multi-plane buffer-backed tensors require macOS 27.0 or later");
                    goto done;
                }
            }
            ret = bm_alloc_handle_ex(
                ten,
                BM_KIND_TENSOR,
                0,
                (uint8_t)(data_flags & BM_BUF_FLAG_READONLY),
                (uint8_t)(scale_flags & BM_BUF_FLAG_READONLY),
                0
            );
        } else {
            bm_set_err("MTLTensor requires macOS 26.0 or later");
            goto done;
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(ten);
        bm_release_nothrow(att);
        bm_release_nothrow(td);
        bm_release_nothrow(stride_ext);
        bm_release_nothrow(dim_ext);
        bm_release_nothrow(scale_buf);
        bm_release_nothrow(data_buf);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_tensor_rank(uint64_t ten_h) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id t = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 26.0, *)) {
            t = bm_get_handle(ten_h, BM_KIND_TENSOR, NULL, NULL);
            if (t == nil) {
                goto done;
            }
            MTLTensorExtents *ext = ((id<MTLTensor>)t).dimensions;
            if (ext == nil) {
                bm_set_err("tensor dimensions are nil");
                goto done;
            }
            ret = (uint64_t)ext.rank;
        } else {
            bm_set_err("MTLTensor requires macOS 26.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(t);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_tensor_dim(uint64_t ten_h, uint64_t axis) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id t = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 26.0, *)) {
            t = bm_get_handle(ten_h, BM_KIND_TENSOR, NULL, NULL);
            if (t == nil) {
                goto done;
            }
            MTLTensorExtents *ext = ((id<MTLTensor>)t).dimensions;
            if (ext == nil) {
                bm_set_err("tensor dimensions are nil");
                goto done;
            }
            if (axis >= (uint64_t)ext.rank) {
                bm_set_err(
                    "tensor axis %llu out of range for rank %lu",
                    (unsigned long long)axis,
                    (unsigned long)ext.rank
                );
                goto done;
            }
            NSInteger v = [ext extentAtDimensionIndex:(NSUInteger)axis];
            if (v <= 0) {
                bm_set_err("tensor dimension[%llu] is invalid (%ld)", (unsigned long long)axis, (long)v);
                goto done;
            }
            ret = (uint64_t)v;
        } else {
            bm_set_err("MTLTensor requires macOS 26.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(t);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_tensor_dtype(uint64_t ten_h) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id t = nil;
    @try {
        if (@available(macOS 26.0, *)) {
            t = bm_get_handle(ten_h, BM_KIND_TENSOR, NULL, NULL);
            if (t == nil) {
                goto done;
            }
            NSInteger dt = (NSInteger)((id<MTLTensor>)t).dataType;
            if (dt >= 0) {
                ret = (uint64_t)dt;
            }
        } else {
            bm_set_err("MTLTensor requires macOS 26.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(t);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_tensor_has_scales(uint64_t ten_h) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = 0;
    id t = nil;
    @try {
        if (@available(macOS 26.0, *)) {
            t = bm_get_handle(ten_h, BM_KIND_TENSOR, NULL, NULL);
            if (t == nil) {
                goto done;
            }
            ret = bm_tensor_has_scales_plane((id<MTLTensor>)t) ? 1 : 0;
        } else {
            bm_set_err("MTLTensor requires macOS 26.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(t);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_tensor_write_plane(
    uint64_t ten_h,
    uint64_t plane,
    const uint64_t *origin,
    const uint64_t *dims,
    const uint64_t *strides,
    uint64_t rank,
    const uint8_t *bytes,
    uint64_t byte_len
) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id t = nil;
    id orig_ext = nil;
    id dim_ext = nil;
    id stride_ext = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 26.0, *)) {
            uint8_t data_flags = 0;
            uint8_t scale_flags = 0;
            t = bm_get_handle_ex(ten_h, BM_KIND_TENSOR, NULL, &data_flags, &scale_flags, NULL);
            if (t == nil) {
                goto done;
            }
            if ((plane == 0 && (data_flags & BM_BUF_FLAG_READONLY) != 0) ||
                (plane == 1 && (scale_flags & BM_BUF_FLAG_READONLY) != 0)) {
                bm_set_err("cannot write to read-only mmap-backed tensor %s plane", plane == 0 ? "data" : "scale");
                goto done;
            }
            id<MTLTensor> tt = (id<MTLTensor>)t;
            if (!bm_validate_tensor_slice(tt, plane, origin, dims, strides, rank, byte_len, bytes, "tensor_write_plane")) {
                goto done;
            }
            MTLTensorExtents *orig_t = bm_make_tensor_extents(origin, rank, "slice origin");
            orig_ext = orig_t;
            if (orig_t == nil) {
                goto done;
            }
            MTLTensorExtents *dim_t = bm_make_tensor_extents(dims, rank, "slice dimensions");
            dim_ext = dim_t;
            if (dim_t == nil) {
                goto done;
            }
            MTLTensorExtents *stride_t = bm_make_tensor_extents(strides, rank, "slice strides");
            stride_ext = stride_t;
            if (stride_t == nil) {
                goto done;
            }
            if (plane == 0) {
                [tt replaceSliceOrigin:orig_t sliceDimensions:dim_t withBytes:bytes strides:stride_t];
                ret = 0;
            } else {
                if (@available(macOS 27.0, *)) {
                    [tt replaceSliceOrigin:orig_t
                           sliceDimensions:dim_t
                                     plane:MTLTensorPlaneTypeScales
                                 withBytes:bytes
                                   strides:stride_t];
                    ret = 0;
                } else {
                    bm_set_err("multi-plane tensor write requires macOS 27.0 or later");
                }
            }
        } else {
            bm_set_err("MTLTensor requires macOS 26.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(stride_ext);
        bm_release_nothrow(dim_ext);
        bm_release_nothrow(orig_ext);
        bm_release_nothrow(t);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_tensor_read_plane(
    uint64_t ten_h,
    uint64_t plane,
    const uint64_t *origin,
    const uint64_t *dims,
    const uint64_t *strides,
    uint64_t rank,
    uint8_t *out_bytes,
    uint64_t byte_len
) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id t = nil;
    id orig_ext = nil;
    id dim_ext = nil;
    id stride_ext = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 26.0, *)) {
            t = bm_get_handle(ten_h, BM_KIND_TENSOR, NULL, NULL);
            if (t == nil) {
                goto done;
            }
            id<MTLTensor> tt = (id<MTLTensor>)t;
            if (!bm_validate_tensor_slice(tt, plane, origin, dims, strides, rank, byte_len, out_bytes, "tensor_read_plane")) {
                goto done;
            }
            MTLTensorExtents *orig_t = bm_make_tensor_extents(origin, rank, "slice origin");
            orig_ext = orig_t;
            if (orig_t == nil) {
                goto done;
            }
            MTLTensorExtents *dim_t = bm_make_tensor_extents(dims, rank, "slice dimensions");
            dim_ext = dim_t;
            if (dim_t == nil) {
                goto done;
            }
            MTLTensorExtents *stride_t = bm_make_tensor_extents(strides, rank, "slice strides");
            stride_ext = stride_t;
            if (stride_t == nil) {
                goto done;
            }
            if (plane == 0) {
                [tt getBytes:out_bytes strides:stride_t fromSliceOrigin:orig_t sliceDimensions:dim_t];
                ret = 0;
            } else {
                if (@available(macOS 27.0, *)) {
                    [tt getBytes:out_bytes
                         strides:stride_t
                 fromSliceOrigin:orig_t
                 sliceDimensions:dim_t
                           plane:MTLTensorPlaneTypeScales];
                    ret = 0;
                } else {
                    bm_set_err("multi-plane tensor read requires macOS 27.0 or later");
                }
            }
        } else {
            bm_set_err("MTLTensor requires macOS 26.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(stride_ext);
        bm_release_nothrow(dim_ext);
        bm_release_nothrow(orig_ext);
        bm_release_nothrow(t);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

// Wrapper pairing an `id<MTL4CommandQueue>` with a mutex so waitForEvent/commit/signalEvent
// sequences execute atomically. Lock ordering: g_tbl_mu < {g_rs_mu, ctx4->_mu} < q4->_mu < fb->_mu.
// Never hold q4->_mu while blocking on GPU completion or acquiring g_tbl_mu.
@interface BmQueue4 : NSObject {
    @public
    id _queue; // id<MTL4CommandQueue>
    pthread_mutex_t _mu;
    BOOL _muInit;
}
- (nullable instancetype)initWithQueue:(id)queue;
@end

@implementation BmQueue4

- (nullable instancetype)initWithQueue:(id)queue {
    self = [super init];
    if (self == nil) {
        return nil;
    }
    if (pthread_mutex_init(&_mu, NULL) != 0) {
        bm_set_err("failed to initialize Metal 4 command queue mutex");
        [self release];
        return nil;
    }
    _muInit = YES;
    @try {
        _queue = [queue retain];
    } @catch (id ex) {
        (void)ex;
        bm_release_nothrow(self);
        @throw;
    }
    return self;
}

- (void)dealloc {
    id q = _queue;
    _queue = nil;
    bm_release_nothrow(q);
    if (_muInit) {
        pthread_mutex_destroy(&_mu);
        _muInit = NO;
    }
    [super dealloc];
}

@end

static BmQueue4 *bm_get_queue4(uint64_t q4_h) NS_RETURNS_RETAINED;
static BmQueue4 *bm_get_queue4(uint64_t q4_h) {
    return (BmQueue4 *)bm_get_handle(q4_h, BM_KIND_QUEUE4, NULL, NULL);
}

uint64_t bm_device_new_queue4(uint64_t dev_h) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id raw_q4 = nil;
    BmQueue4 *q4 = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 26.0, *)) {
            d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
            if (d == nil) {
                goto done;
            }
            if (![d supportsFamily:(MTLGPUFamily)5002]) {
                bm_set_err("device does not support MTLGPUFamilyMetal4");
                goto done;
            }
            raw_q4 = [d newMTL4CommandQueue];
            if (raw_q4 == nil) {
                bm_set_err("newMTL4CommandQueue returned nil");
                goto done;
            }
            q4 = [[BmQueue4 alloc] initWithQueue:raw_q4];
            if (q4 == nil) {
                if (g_bm_err[0] == '\0') {
                    bm_set_err("out of memory allocating Metal 4 command queue wrapper");
                }
                goto done;
            }
            ret = bm_alloc_handle(q4, BM_KIND_QUEUE4, 0, 0);
        } else {
            bm_set_err("MTL4CommandQueue requires macOS 26.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(q4);
        bm_release_nothrow(raw_q4);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

// Thread-safe MRC synchronization box for `MTL4CommitOptions` feedback.
// Retained automatically by the copied ObjC feedback block until invocation or discard.
@interface BmCommitFeedback : NSObject {
    pthread_mutex_t _mu;
    pthread_cond_t _cv;
    NSError *_error;
    double _gpuDurationSec;
    BOOL _done;
    BOOL _syncInit;
}
- (void)completeWithError:(NSError *)err gpuDuration:(double)durationSec;
- (BOOL)isDone;
- (void)wait;
- (NSError *)copyError;
- (uint64_t)gpuDurationNs;
@end

@implementation BmCommitFeedback

- (instancetype)init {
    self = [super init];
    if (self != nil) {
        if (pthread_mutex_init(&_mu, NULL) != 0) {
            [self release];
            return nil;
        }
        if (pthread_cond_init(&_cv, NULL) != 0) {
            pthread_mutex_destroy(&_mu);
            [self release];
            return nil;
        }
        _syncInit = YES;
    }
    return self;
}

- (void)dealloc {
    [_error release];
    _error = nil;
    if (_syncInit) {
        pthread_cond_destroy(&_cv);
        pthread_mutex_destroy(&_mu);
        _syncInit = NO;
    }
    [super dealloc];
}

- (void)completeWithError:(NSError *)err gpuDuration:(double)durationSec {
    NSError *retained = nil;
    @try {
        if (err != nil) {
            retained = [err retain];
        }
    } @catch (id ignored) {
        (void)ignored;
    }
    pthread_mutex_lock(&_mu);
    if (!_done) {
        _error = retained;
        retained = nil;
        _gpuDurationSec = (isfinite(durationSec) && durationSec > 0.0) ? durationSec : 0.0;
        _done = YES;
        pthread_cond_broadcast(&_cv);
    }
    pthread_mutex_unlock(&_mu);
    bm_release_nothrow(retained);
}

- (BOOL)isDone {
    pthread_mutex_lock(&_mu);
    BOOL done = _done;
    pthread_mutex_unlock(&_mu);
    return done;
}

- (void)wait {
    pthread_mutex_lock(&_mu);
    while (!_done) {
        pthread_cond_wait(&_cv, &_mu);
    }
    pthread_mutex_unlock(&_mu);
}

- (NSError *)copyError {
    pthread_mutex_lock(&_mu);
    NSError *out = (_error != nil) ? [_error retain] : nil;
    pthread_mutex_unlock(&_mu);
    return out;
}

- (uint64_t)gpuDurationNs {
    pthread_mutex_lock(&_mu);
    double d = _gpuDurationSec;
    pthread_mutex_unlock(&_mu);
    return bm_seconds_to_ns(d);
}

@end

// Releases an owned object when GPU completion is confirmed (or never committed);
// otherwise intentionally retains it to prevent in-flight GPU UAF.
static void bm_release_inflight_nothrow(bool can_release, id NS_RELEASES_ARGUMENT obj) {
    if (obj == nil) {
        return;
    }
    if (can_release) {
        bm_release_nothrow(obj);
        return;
    }
#ifdef __clang_analyzer__
    [obj release];
#endif
}

int32_t bm_queue4_dispatch_grid(
    uint64_t q4_h,
    uint64_t pso_h,
    uint64_t gx,
    uint64_t gy,
    uint64_t gz,
    uint64_t tx,
    uint64_t ty,
    uint64_t tz,
    const uint64_t *buf_slots,
    const uint64_t *buf_handles,
    uint64_t buf_count,
    const uint64_t *tex_slots,
    const uint64_t *tex_handles,
    uint64_t tex_count,
    const uint64_t *ten_slots,
    const uint64_t *ten_handles,
    uint64_t ten_count
) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    BmQueue4 *q4 = nil;
    id<MTLComputePipelineState> pipeline = nil;
    id<MTLBuffer> bound_bufs[31] = { nil };
    id<MTLTexture> bound_texs[128] = { nil };
    id bound_tens[31] = { nil };
    id cmd_alloc = nil;
    id cb = nil;
    id atd = nil;
    id arg_table = nil;
    id rsd = nil;
    id rs = nil;
    id<MTLSharedEvent> ev = nil;
    id copts = nil;
    BmCommitFeedback *fb = nil;
    NSError *fb_err = nil;
    id enc = nil;
    bool enc_ended = false;
    bool cb_begun = false;
    bool cb_ended = false;
    bool committed = false;
    bool signaled = false;
    bool waited = false;
    bool fb_done = false;
    bool ev_done = false;
    bool gpu_done = false;
    @try {
        bm_clear_err();
        g_last_gpu_ns = 0;
        if (@available(macOS 26.0, *)) {
            q4 = bm_get_queue4(q4_h);
            if (q4 == nil) {
                goto done;
            }
            id<MTL4CommandQueue> q4_t = (id<MTL4CommandQueue>)q4->_queue;
            uint8_t pso_flags = 0;
            pipeline = bm_get_handle_ex(pso_h, BM_KIND_COMPUTE_PSO, NULL, &pso_flags, NULL, NULL);
            if (pipeline == nil) {
                goto done;
            }
            id<MTLDevice> dev = q4_t.device;
            if (dev == nil || pipeline.device != dev) {
                bm_set_err("compute pipeline belongs to a different Metal device");
                goto done;
            }
            if (gx == 0 || gy == 0 || gz == 0) {
                bm_set_err("threadgroup grid dimensions must all be greater than zero");
                goto done;
            }
            if (gx > (uint64_t)UINT32_MAX || gy > (uint64_t)UINT32_MAX || gz > (uint64_t)UINT32_MAX) {
                bm_set_err(
                    "threadgroup grid dimensions (%llu,%llu,%llu) exceed UINT32_MAX",
                    (unsigned long long)gx,
                    (unsigned long long)gy,
                    (unsigned long long)gz
                );
                goto done;
            }
            if (tx == 0 || ty == 0 || tz == 0) {
                bm_set_err("threadgroup dimensions must all be greater than zero");
                goto done;
            }
            if (gx > (uint64_t)UINT32_MAX / tx ||
                gy > (uint64_t)UINT32_MAX / ty ||
                gz > (uint64_t)UINT32_MAX / tz) {
                bm_set_err(
                    "total grid threads (%llu*%llu, %llu*%llu, %llu*%llu) exceed UINT32_MAX",
                    (unsigned long long)gx, (unsigned long long)tx,
                    (unsigned long long)gy, (unsigned long long)ty,
                    (unsigned long long)gz, (unsigned long long)tz
                );
                goto done;
            }
            if (gx > UINT64_MAX / gy || (gx * gy) > UINT64_MAX / gz) {
                bm_set_err(
                    "total threadgroup count (%llu*%llu*%llu) overflows uint64_t",
                    (unsigned long long)gx,
                    (unsigned long long)gy,
                    (unsigned long long)gz
                );
                goto done;
            }
            if (!bm_validate_compute_tg(
                    0,
                    pipeline,
                    pso_flags,
                    dev.maxThreadsPerThreadgroup,
                    (uint64_t)dev.maxThreadgroupMemoryLength,
                    0,
                    tx,
                    ty,
                    tz)) {
                goto done;
            }
            if (buf_count > 31) {
                bm_set_err("buffer binding count %llu exceeds Metal limit 31", (unsigned long long)buf_count);
                goto done;
            }
            if (tex_count > 128) {
                bm_set_err("texture binding count %llu exceeds Metal limit 128", (unsigned long long)tex_count);
                goto done;
            }
            if (ten_count > 31) {
                bm_set_err("tensor binding count %llu exceeds Metal limit 31", (unsigned long long)ten_count);
                goto done;
            }
            if (buf_count > 0 && (buf_slots == NULL || buf_handles == NULL)) {
                bm_set_err("buffer slot/handle pointer is NULL with non-zero count %llu", (unsigned long long)buf_count);
                goto done;
            }
            if (tex_count > 0 && (tex_slots == NULL || tex_handles == NULL)) {
                bm_set_err("texture slot/handle pointer is NULL with non-zero count %llu", (unsigned long long)tex_count);
                goto done;
            }
            if (ten_count > 0 && (ten_slots == NULL || ten_handles == NULL)) {
                bm_set_err("tensor slot/handle pointer is NULL with non-zero count %llu", (unsigned long long)ten_count);
                goto done;
            }

            bool has_buf_or_ten = false;
            size_t max_buf_slot = 0;
            bool has_tex = false;
            size_t max_tex_slot = 0;
            size_t total_allocs = 0;

            for (uint64_t i = 0; i < buf_count; i++) {
                uint64_t slot = buf_slots[i];
                if (slot >= 31) {
                    bm_set_err("buffer slot %llu at index %llu exceeds Metal limit (0..30)", (unsigned long long)slot, (unsigned long long)i);
                    goto done;
                }
                if (bound_bufs[slot] != nil) {
                    bm_set_err("duplicate buffer binding at slot %llu", (unsigned long long)slot);
                    goto done;
                }
                id<MTLBuffer> b = bm_get_handle(buf_handles[i], BM_KIND_BUFFER, NULL, NULL);
                if (b == nil) {
                    goto done;
                }
                bound_bufs[slot] = b;
                if (b.device != dev) {
                    bm_set_err("buffer at index %llu belongs to a different Metal device", (unsigned long long)i);
                    goto done;
                }
                has_buf_or_ten = true;
                if ((size_t)slot > max_buf_slot) {
                    max_buf_slot = (size_t)slot;
                }
                total_allocs += 1;
            }

            for (uint64_t i = 0; i < ten_count; i++) {
                uint64_t slot = ten_slots[i];
                if (slot >= 31) {
                    bm_set_err("tensor slot %llu at index %llu exceeds Metal limit (0..30)", (unsigned long long)slot, (unsigned long long)i);
                    goto done;
                }
                if (bound_bufs[slot] != nil) {
                    bm_set_err("buffer slot %llu is bound by both a buffer and a tensor", (unsigned long long)slot);
                    goto done;
                }
                if (bound_tens[slot] != nil) {
                    bm_set_err("duplicate tensor binding at slot %llu", (unsigned long long)slot);
                    goto done;
                }
                id tt_obj = bm_get_handle(ten_handles[i], BM_KIND_TENSOR, NULL, NULL);
                if (tt_obj == nil) {
                    goto done;
                }
                bound_tens[slot] = tt_obj;
                id<MTLTensor> tt = (id<MTLTensor>)tt_obj;
                if (tt.device != dev) {
                    bm_set_err("tensor at index %llu belongs to a different Metal device", (unsigned long long)i);
                    goto done;
                }
                if ((tt.usage & MTLTensorUsageCompute) == 0) {
                    bm_set_err("tensor at index %llu lacks MTLTensorUsageCompute usage", (unsigned long long)i);
                    goto done;
                }
                has_buf_or_ten = true;
                if ((size_t)slot > max_buf_slot) {
                    max_buf_slot = (size_t)slot;
                }
                total_allocs += 1;
                if (tt.buffer != nil) {
                    total_allocs += 1;
                }
                if (@available(macOS 27.0, *)) {
                    for (id<MTLTensorAuxiliaryPlane> ap in tt.auxiliaryPlanes) {
                        if (ap.buffer != nil) {
                            total_allocs += 1;
                        }
                    }
                }
            }

            for (uint64_t i = 0; i < tex_count; i++) {
                uint64_t slot = tex_slots[i];
                if (slot >= 128) {
                    bm_set_err("texture slot %llu at index %llu exceeds Metal limit (0..127)", (unsigned long long)slot, (unsigned long long)i);
                    goto done;
                }
                if (bound_texs[slot] != nil) {
                    bm_set_err("duplicate texture binding at slot %llu", (unsigned long long)slot);
                    goto done;
                }
                id<MTLTexture> t = bm_get_handle(tex_handles[i], BM_KIND_TEXTURE, NULL, NULL);
                if (t == nil) {
                    goto done;
                }
                bound_texs[slot] = t;
                if (t.device != dev) {
                    bm_set_err("texture at index %llu belongs to a different Metal device", (unsigned long long)i);
                    goto done;
                }
                if (t.storageMode == MTLStorageModeMemoryless) {
                    bm_set_err("compute texture at index %llu cannot use memoryless storage", (unsigned long long)i);
                    goto done;
                }
                MTLTextureUsage usage = t.usage;
                if (usage != MTLTextureUsageUnknown &&
                    (usage & (MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite)) == 0) {
                    bm_set_err("compute texture at index %llu lacks ShaderRead/ShaderWrite usage", (unsigned long long)i);
                    goto done;
                }
                has_tex = true;
                if ((size_t)slot > max_tex_slot) {
                    max_tex_slot = (size_t)slot;
                }
                total_allocs += 1;
            }

            id<MTL4CommandAllocator> alloc_t = [dev newCommandAllocator];
            cmd_alloc = alloc_t;
            if (alloc_t == nil) {
                bm_set_err("newCommandAllocator returned nil");
                goto done;
            }
            id<MTL4CommandBuffer> cb_t = [dev newCommandBuffer];
            cb = cb_t;
            if (cb_t == nil) {
                bm_set_err("MTLDevice newCommandBuffer returned nil");
                goto done;
            }
            if (has_buf_or_ten || has_tex) {
                MTL4ArgumentTableDescriptor *atd_t = [[MTL4ArgumentTableDescriptor alloc] init];
                atd = atd_t;
                if (atd_t == nil) {
                    bm_set_err("MTL4ArgumentTableDescriptor alloc/init returned nil");
                    goto done;
                }
                atd_t.maxBufferBindCount = has_buf_or_ten ? (NSUInteger)(max_buf_slot + 1) : 0;
                atd_t.maxTextureBindCount = has_tex ? (NSUInteger)(max_tex_slot + 1) : 0;
                atd_t.maxSamplerStateBindCount = 0;
                atd_t.initializeBindings = YES;
                NSError *at_err = nil;
                id<MTL4ArgumentTable> at_t = [dev newArgumentTableWithDescriptor:atd_t error:&at_err];
                arg_table = at_t;
                if (at_t == nil) {
                    bm_set_nserror("newArgumentTableWithDescriptor failed", at_err);
                    goto done;
                }
                for (size_t s = 0; s < 31; s++) {
                    if (bound_bufs[s] != nil) {
                        [at_t setAddress:bound_bufs[s].gpuAddress atIndex:(NSUInteger)s];
                    } else if (bound_tens[s] != nil) {
                        id<MTLTensor> tt = (id<MTLTensor>)bound_tens[s];
                        [at_t setResource:tt.gpuResourceID atBufferIndex:(NSUInteger)s];
                    }
                }
                for (size_t s = 0; s < 128; s++) {
                    if (bound_texs[s] != nil) {
                        [at_t setTexture:bound_texs[s].gpuResourceID atIndex:(NSUInteger)s];
                    }
                }
            }

            if (total_allocs > 0) {
                MTLResidencySetDescriptor *rsd_t = [[MTLResidencySetDescriptor alloc] init];
                rsd = rsd_t;
                if (rsd_t == nil) {
                    bm_set_err("MTLResidencySetDescriptor alloc/init returned nil");
                    goto done;
                }
                rsd_t.initialCapacity = (NSUInteger)total_allocs;
                NSError *rs_err = nil;
                id<MTLResidencySet> rs_t = [dev newResidencySetWithDescriptor:rsd_t error:&rs_err];
                rs = rs_t;
                if (rs_t == nil) {
                    bm_set_nserror("newResidencySetWithDescriptor failed", rs_err);
                    goto done;
                }
                for (size_t s = 0; s < 31; s++) {
                    if (bound_bufs[s] != nil) {
                        [rs_t addAllocation:bound_bufs[s]];
                    }
                    if (bound_tens[s] != nil) {
                        id<MTLTensor> tt = (id<MTLTensor>)bound_tens[s];
                        [rs_t addAllocation:tt];
                        id<MTLBuffer> tb = tt.buffer;
                        if (tb != nil) {
                            [rs_t addAllocation:tb];
                        }
                        if (@available(macOS 27.0, *)) {
                            for (id<MTLTensorAuxiliaryPlane> ap in tt.auxiliaryPlanes) {
                                id<MTLBuffer> ab = ap.buffer;
                                if (ab != nil) {
                                    [rs_t addAllocation:ab];
                                }
                            }
                        }
                    }
                }
                for (size_t s = 0; s < 128; s++) {
                    if (bound_texs[s] != nil) {
                        [rs_t addAllocation:bound_texs[s]];
                    }
                }
                [rs_t commit];
            }

            ev = [dev newSharedEvent];
            if (ev == nil) {
                bm_set_err("newSharedEvent returned nil");
                goto done;
            }
            fb = [[BmCommitFeedback alloc] init];
            if (fb == nil) {
                bm_set_err("BmCommitFeedback alloc/init returned nil");
                goto done;
            }
            MTL4CommitOptions *copts_t = [[MTL4CommitOptions alloc] init];
            copts = copts_t;
            if (copts_t == nil) {
                bm_set_err("MTL4CommitOptions alloc/init returned nil");
                goto done;
            }
            BmCommitFeedback *fb_ref = fb;
            [copts_t addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
                void *fb_pool = objc_autoreleasePoolPush();
                NSError *cb_err = nil;
                double dur = 0.0;
                @try {
                    if (feedback != nil) {
                        cb_err = feedback.error;
                        CFTimeInterval s = feedback.GPUStartTime;
                        CFTimeInterval e = feedback.GPUEndTime;
                        if (e > s) {
                            dur = e - s;
                        }
                    }
                } @catch (id ignored_ex) {
                    (void)ignored_ex;
                    @try {
                        cb_err = [NSError errorWithDomain:@"blood_metal_rt"
                                                     code:-1
                                                 userInfo:@{NSLocalizedDescriptionKey: @"exception in MTL4 commit feedback handler"}];
                    } @catch (id ignored2) {
                        (void)ignored2;
                    }
                } @finally {
                    [fb_ref completeWithError:cb_err gpuDuration:dur];
                    bm_pop_pool_nothrow(fb_pool);
                }
            }];

            [cb_t beginCommandBufferWithAllocator:alloc_t];
            cb_begun = true;
            if (rs != nil) {
                [cb_t useResidencySet:(id<MTLResidencySet>)rs];
            }
            id<MTL4ComputeCommandEncoder> enc_t = [cb_t computeCommandEncoder];
            enc = enc_t;
            if (enc_t == nil) {
                bm_set_err("MTL4CommandBuffer computeCommandEncoder returned nil");
                goto done;
            }
            [enc_t setComputePipelineState:pipeline];
            if (arg_table != nil) {
                [enc_t setArgumentTable:(id<MTL4ArgumentTable>)arg_table];
            }
            [enc_t dispatchThreadgroups:MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, (NSUInteger)gz)
                  threadsPerThreadgroup:MTLSizeMake((NSUInteger)tx, (NSUInteger)ty, (NSUInteger)tz)];
            [enc_t endEncoding];
            enc_ended = true;

            [cb_t endCommandBuffer];
            cb_ended = true;

            pthread_mutex_lock(&q4->_mu);
            @try {
                const id<MTL4CommandBuffer> cbs[1] = { cb_t };
                [q4_t commit:cbs count:1 options:copts_t];
                committed = true;
                [q4_t signalEvent:ev value:1];
                signaled = true;
            } @finally {
                pthread_mutex_unlock(&q4->_mu);
            }

            [fb wait];
            fb_done = true;
            fb_err = [fb copyError];
            g_last_gpu_ns = [fb gpuDurationNs];

            uint64_t ev_timeout = (fb_err != nil) ? 5000 : UINT64_MAX;
            BOOL ev_ok = [ev waitUntilSignaledValue:1 timeoutMS:ev_timeout];
            waited = true;
            if (ev_ok) {
                ev_done = true;
            }
            if (fb_done && ev_done) {
                gpu_done = true;
            }
            if (fb_err != nil) {
                bm_set_nserror("Metal 4 compute command buffer failed", fb_err);
                goto done;
            }
            if (!gpu_done) {
                bm_set_err("Metal 4 compute dispatch did not signal completion");
                goto done;
            }
            ret = 0;
        } else {
            bm_set_err("MTL4CommandQueue requires macOS 26.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        if (@available(macOS 26.0, *)) {
            if (enc != nil && !enc_ended) {
                @try {
                    [(id<MTL4ComputeCommandEncoder>)enc endEncoding];
                } @catch (id ignored) {
                    (void)ignored;
                }
            }
            if (cb != nil && cb_begun && !cb_ended) {
                @try {
                    [(id<MTL4CommandBuffer>)cb endCommandBuffer];
                } @catch (id ignored) {
                    (void)ignored;
                }
            }
            if (committed && !fb_done && fb != nil) {
                @try {
                    [fb wait];
                    fb_done = true;
                    if (fb_err == nil) {
                        fb_err = [fb copyError];
                    }
                } @catch (id ignored) {
                    (void)ignored;
                }
            }
            if (committed && !ev_done && !waited && q4 != nil && ev != nil) {
                @try {
                    if (!signaled) {
                        pthread_mutex_lock(&q4->_mu);
                        @try {
                            [(id<MTL4CommandQueue>)q4->_queue signalEvent:ev value:1];
                            signaled = true;
                        } @finally {
                            pthread_mutex_unlock(&q4->_mu);
                        }
                    }
                    uint64_t retry_timeout = (fb_err != nil) ? 5000 : UINT64_MAX;
                    BOOL ok = [ev waitUntilSignaledValue:1 timeoutMS:retry_timeout];
                    waited = true;
                    if (ok) {
                        ev_done = true;
                    }
                } @catch (id ignored) {
                    (void)ignored;
                }
            }
            if (fb_done && ev_done) {
                gpu_done = true;
            }
        }
        bool can_release_inflight = (!committed || gpu_done);
        bm_release_nothrow(fb_err);
        bm_release_nothrow(fb);
        bm_release_nothrow(copts);
        bm_release_nothrow(rsd);
        bm_release_nothrow(atd);
        bm_release_inflight_nothrow(can_release_inflight, ev);
        bm_release_inflight_nothrow(can_release_inflight, rs);
        bm_release_inflight_nothrow(can_release_inflight, arg_table);
        bm_release_inflight_nothrow(can_release_inflight, cb);
        bm_release_inflight_nothrow(can_release_inflight, cmd_alloc);
        for (size_t s = 0; s < 31; s++) {
            if (bound_tens[s] != nil) {
                bm_release_inflight_nothrow(can_release_inflight, bound_tens[s]);
            }
        }
        for (size_t s = 0; s < 128; s++) {
            if (bound_texs[s] != nil) {
                bm_release_inflight_nothrow(can_release_inflight, bound_texs[s]);
            }
        }
        for (size_t s = 0; s < 31; s++) {
            if (bound_bufs[s] != nil) {
                bm_release_inflight_nothrow(can_release_inflight, bound_bufs[s]);
            }
        }
        bm_release_inflight_nothrow(can_release_inflight, pipeline);
        bm_release_inflight_nothrow(can_release_inflight, q4);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}


// --- Exported C ABI: v0.3.0 Fast Rendering Primitives ---

uint64_t bm_last_gpu_time_ns(void) {
    return g_last_gpu_ns;
}

uint64_t bm_device_render_caps(uint64_t dev_h) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t caps = 0;
    id<MTLDevice> d = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        if (d.supportsRaytracing) caps |= (1ULL << 0);
        if (d.supportsRaytracingFromRender) caps |= (1ULL << 1);
        if (d.supportsShaderBarycentricCoordinates) caps |= (1ULL << 2);
        if (d.supportsPullModelInterpolation) caps |= (1ULL << 3);
        if (d.supports32BitMSAA) caps |= (1ULL << 4);
        if (d.supports32BitFloatFiltering) caps |= (1ULL << 5);
        if (d.supportsBCTextureCompression) caps |= (1ULL << 6);
        if (d.areRasterOrderGroupsSupported) caps |= (1ULL << 7);
        if (d.supportsFunctionPointersFromRender) caps |= (1ULL << 8);
        if ([d supportsRasterizationRateMapWithLayerCount:1]) caps |= (1ULL << 9);
        if ([d supportsVertexAmplificationCount:2]) caps |= (1ULL << 10);
        if ([d supportsTextureSampleCount:4]) caps |= (1ULL << 11);
        if ([d supportsTextureSampleCount:8]) caps |= (1ULL << 12);
        if ([d supportsFamily:MTLGPUFamilyApple9]) caps |= (1ULL << 13);
        if ([d supportsFamily:MTLGPUFamilyMetal3]) caps |= (1ULL << 14);
        if (@available(macOS 26.4, *)) {
            if (d.supportsPlacementSparse) caps |= (1ULL << 15);
        }
        if ([d supportsFamily:MTLGPUFamilyApple8]) caps |= (1ULL << 16);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        caps = 0;
    } @finally {
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return caps;
}

uint64_t bm_device_sparse_tile_bytes(uint64_t dev_h) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        ret = (uint64_t)d.sparseTileSizeInBytes;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_buffer_private(uint64_t dev_h, uint64_t len_bytes) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id<MTLBuffer> buf = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        if (len_bytes == 0) {
            bm_set_err("private buffer length must be greater than zero");
            goto done;
        }
        uint64_t max_len = (uint64_t)d.maxBufferLength;
        if (len_bytes > max_len) {
            bm_set_err(
                "private buffer length %llu exceeds device maxBufferLength %llu",
                (unsigned long long)len_bytes,
                (unsigned long long)max_len
            );
            goto done;
        }
        buf = [d newBufferWithLength:(NSUInteger)len_bytes options:MTLResourceStorageModePrivate];
        if (buf == nil) {
            bm_set_err("newBufferWithLength(%llu, Private) returned nil", (unsigned long long)len_bytes);
            goto done;
        }
        ret = bm_alloc_handle(buf, BM_KIND_BUFFER, 0, 0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(buf);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_buffer_gpu_address(uint64_t buf_h) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLBuffer> b = nil;
    @try {
        bm_clear_err();
        b = bm_get_handle(buf_h, BM_KIND_BUFFER, NULL, NULL);
        if (b == nil) {
            goto done;
        }
        ret = (uint64_t)b.gpuAddress;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(b);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_texture_2d_ex(
    uint64_t dev_h,
    uint64_t w,
    uint64_t h,
    uint64_t mip_levels,
    uint64_t sample_count,
    uint64_t pixel_format_raw,
    uint64_t storage_mode_raw,
    uint64_t usage_raw,
    uint64_t compression_type_raw
) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    MTLTextureDescriptor *desc = nil;
    id<MTLTexture> tex = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) {
            goto done;
        }
        if (w == 0 || h == 0 || w > 16384 || h > 16384) {
            bm_set_err(
                "texture dimensions %llux%llu out of valid range (1..=16384)",
                (unsigned long long)w,
                (unsigned long long)h
            );
            goto done;
        }
        if (!bm_is_valid_sample_count(d, sample_count)) {
            goto done;
        }
        uint64_t max_dim = (w > h) ? w : h;
        uint64_t max_mips = 1;
        while (max_dim > 1) {
            max_dim >>= 1;
            max_mips += 1;
        }
        if (mip_levels == 0 || mip_levels > max_mips) {
            bm_set_err(
                "texture mip_levels %llu out of valid range (1..=%llu)",
                (unsigned long long)mip_levels,
                (unsigned long long)max_mips
            );
            goto done;
        }
        if (sample_count > 1 && mip_levels != 1) {
            bm_set_err("multisample texture (sample_count=%llu) requires mip_levels=1", (unsigned long long)sample_count);
            goto done;
        }
        bool is_color = bm_is_valid_color_format(pixel_format_raw);
        bool is_ds = bm_is_depth_stencil_format(pixel_format_raw);
        if (!is_color && !is_ds) {
            bm_set_err("unsupported or invalid texture pixel format %llu", (unsigned long long)pixel_format_raw);
            goto done;
        }
        if (storage_mode_raw != MTLStorageModeShared &&
            storage_mode_raw != MTLStorageModePrivate &&
            storage_mode_raw != MTLStorageModeMemoryless) {
            bm_set_err("invalid texture storage_mode %llu (expected 0=Shared, 2=Private, 3=Memoryless)", (unsigned long long)storage_mode_raw);
            goto done;
        }
        if (compression_type_raw != 0 && compression_type_raw != 1) {
            bm_set_err("invalid texture compression_type %llu (expected 0=Lossless, 1=Lossy)", (unsigned long long)compression_type_raw);
            goto done;
        }
        if (usage_raw == 0 || (usage_raw & ~0x37ULL) != 0) {
            bm_set_err("texture usage 0x%llx must be non-zero and use only valid MTLTextureUsage bits (0x37)", (unsigned long long)usage_raw);
            goto done;
        }
        if ((usage_raw & (uint64_t)MTLTextureUsageShaderAtomic) != 0) {
            if (pixel_format_raw != MTLPixelFormatR32Uint && pixel_format_raw != MTLPixelFormatR32Sint) {
                bm_set_err("ShaderAtomic texture usage is only supported for R32Uint (53) and R32Sint (54)");
                goto done;
            }
        }
        if (sample_count > 1) {
            if (storage_mode_raw == MTLStorageModeShared) {
                bm_set_err("multisample texture (sample_count=%llu) cannot use Shared storage (use Private or Memoryless)", (unsigned long long)sample_count);
                goto done;
            }
            const uint64_t msaa_forbidden = (uint64_t)(MTLTextureUsageShaderWrite | MTLTextureUsageShaderAtomic);
            if ((usage_raw & msaa_forbidden) != 0) {
                bm_set_err("multisample texture does not support ShaderWrite or ShaderAtomic usage");
                goto done;
            }
            if (bm_is_32bit_channel_format(pixel_format_raw) && !d.supports32BitMSAA) {
                bm_set_err("device does not support 32-bit-per-channel MSAA for pixel format %llu", (unsigned long long)pixel_format_raw);
                goto done;
            }
        }
        if (is_ds) {
            if (storage_mode_raw == MTLStorageModeShared) {
                bm_set_err("depth/stencil pixel format %llu cannot use Shared storage (use Private or Memoryless)", (unsigned long long)pixel_format_raw);
                goto done;
            }
            const uint64_t ds_forbidden = (uint64_t)(MTLTextureUsageShaderWrite | MTLTextureUsageShaderAtomic);
            if ((usage_raw & ds_forbidden) != 0) {
                bm_set_err("depth/stencil texture does not support ShaderWrite or ShaderAtomic usage");
                goto done;
            }
        }
        if (storage_mode_raw == MTLStorageModeMemoryless) {
            if (usage_raw != (uint64_t)MTLTextureUsageRenderTarget) {
                bm_set_err("memoryless texture requires usage == MTLTextureUsageRenderTarget (0x4)");
                goto done;
            }
            if (compression_type_raw != 0) {
                bm_set_err("memoryless texture does not support lossy compression");
                goto done;
            }
            if (mip_levels != 1) {
                bm_set_err("memoryless texture requires mip_levels == 1");
                goto done;
            }
        }
        if (compression_type_raw == 1) {
            if (storage_mode_raw != MTLStorageModePrivate) {
                bm_set_err("lossy texture compression requires Private storage mode");
                goto done;
            }
            if (sample_count != 1) {
                bm_set_err("lossy texture compression requires sample_count == 1");
                goto done;
            }
            const uint64_t lossy_forbidden = (uint64_t)(
                MTLTextureUsageShaderWrite |
                MTLTextureUsageShaderAtomic |
                MTLTextureUsagePixelFormatView
            );
            if ((usage_raw & lossy_forbidden) != 0) {
                bm_set_err("lossy texture compression cannot be combined with ShaderWrite, ShaderAtomic, or PixelFormatView");
                goto done;
            }
            if (!bm_is_lossy_supported_format(pixel_format_raw)) {
                bm_set_err("pixel format %llu does not support lossy texture compression", (unsigned long long)pixel_format_raw);
                goto done;
            }
            if (![d supportsFamily:MTLGPUFamilyApple8]) {
                bm_set_err("device does not support lossy texture compression (requires Apple8 GPU family)");
                goto done;
            }
        }

        desc = [[MTLTextureDescriptor alloc] init];
        if (desc == nil) {
            bm_set_err("MTLTextureDescriptor alloc/init returned nil");
            goto done;
        }
        desc.textureType = (sample_count > 1) ? MTLTextureType2DMultisample : MTLTextureType2D;
        desc.pixelFormat = (MTLPixelFormat)pixel_format_raw;
        desc.width = (NSUInteger)w;
        desc.height = (NSUInteger)h;
        desc.depth = 1;
        desc.arrayLength = 1;
        desc.mipmapLevelCount = (NSUInteger)mip_levels;
        desc.sampleCount = (NSUInteger)sample_count;
        desc.storageMode = (MTLStorageMode)storage_mode_raw;
        desc.usage = (MTLTextureUsage)usage_raw;
        if (compression_type_raw == 1) {
            desc.allowGPUOptimizedContents = YES;
            desc.compressionType = MTLTextureCompressionTypeLossy;
        } else {
            desc.compressionType = MTLTextureCompressionTypeLossless;
        }

        tex = [d newTextureWithDescriptor:desc];
        if (tex == nil) {
            bm_set_err("newTextureWithDescriptor returned nil");
            goto done;
        }
        ret = bm_alloc_handle(tex, BM_KIND_TEXTURE, 0, 0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(tex);
        bm_release_nothrow(desc);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_texture_read_bytes(
    uint64_t tex_h,
    uint64_t x,
    uint64_t y,
    uint64_t w,
    uint64_t h,
    uint64_t bpp,
    uint8_t *out,
    size_t cap
) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLTexture> t = nil;
    @try {
        bm_clear_err();
        t = bm_get_handle(tex_h, BM_KIND_TEXTURE, NULL, NULL);
        if (t == nil) {
            goto done;
        }
        if (t.storageMode != MTLStorageModeShared) {
            bm_set_err("texture_read_bytes requires Shared storage (got storageMode=%lu)", (unsigned long)t.storageMode);
            goto done;
        }
        if (t.textureType != MTLTextureType2D || t.sampleCount != 1) {
            bm_set_err("texture_read_bytes requires a single-sample 2D texture");
            goto done;
        }
        uint64_t fmt = (uint64_t)t.pixelFormat;
        if (bm_is_depth_stencil_format(fmt)) {
            bm_set_err("texture_read_bytes does not support depth/stencil format %llu", (unsigned long long)fmt);
            goto done;
        }
        if (bpp != 1 && bpp != 2 && bpp != 4 && bpp != 8 && bpp != 16) {
            bm_set_err("texture_read_bytes bpp %llu must be one of {1, 2, 4, 8, 16}", (unsigned long long)bpp);
            goto done;
        }
        uint64_t expected_bpp = bm_pixel_format_bpp(fmt);
        if (expected_bpp == 0 || expected_bpp != bpp) {
            bm_set_err(
                "texture_read_bytes bpp %llu does not match pixel format %llu (expected %llu)",
                (unsigned long long)bpp,
                (unsigned long long)fmt,
                (unsigned long long)expected_bpp
            );
            goto done;
        }
        if (w == 0 || h == 0) {
            bm_set_err("texture_read_bytes requires non-empty region (got %llux%llu)", (unsigned long long)w, (unsigned long long)h);
            goto done;
        }
        uint64_t tw = (uint64_t)t.width;
        uint64_t th = (uint64_t)t.height;
        if (x > tw || w > tw - x || y > th || h > th - y) {
            bm_set_err(
                "texture_read_bytes region (%llu,%llu %llux%llu) out of bounds for %llux%llu",
                (unsigned long long)x,
                (unsigned long long)y,
                (unsigned long long)w,
                (unsigned long long)h,
                (unsigned long long)tw,
                (unsigned long long)th
            );
            goto done;
        }
        if (w > UINT64_MAX / bpp) {
            bm_set_err("texture_read_bytes row byte size overflow");
            goto done;
        }
        uint64_t row_bytes = w * bpp;
        if (h > UINT64_MAX / row_bytes) {
            bm_set_err("texture_read_bytes total byte size overflow");
            goto done;
        }
        uint64_t total_bytes = row_bytes * h;
        if (total_bytes > (uint64_t)cap) {
            bm_set_err("texture_read_bytes output buffer too small: need=%llu cap=%zu", (unsigned long long)total_bytes, cap);
            goto done;
        }
        if (out == NULL) {
            bm_set_err("texture_read_bytes output pointer is NULL");
            goto done;
        }
        MTLRegion region = MTLRegionMake2D((NSUInteger)x, (NSUInteger)y, (NSUInteger)w, (NSUInteger)h);
        [t getBytes:out bytesPerRow:(NSUInteger)row_bytes fromRegion:region mipmapLevel:0];
        ret = 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(t);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_blit_copy_buffer(
    uint64_t q_h,
    uint64_t src_h,
    uint64_t src_off,
    uint64_t dst_h,
    uint64_t dst_off,
    uint64_t len
) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLCommandQueue> q = nil;
    id<MTLBuffer> src = nil;
    id<MTLBuffer> dst = nil;
    id<MTLBlitCommandEncoder> enc = nil;
    bool ended = false;
    @try {
        bm_clear_err();
        g_last_gpu_ns = 0;
        q = bm_get_handle(q_h, BM_KIND_QUEUE, NULL, NULL);
        if (q == nil) goto done;
        id<MTLDevice> dev = q.device;
        src = bm_get_handle(src_h, BM_KIND_BUFFER, NULL, NULL);
        if (src == nil) goto done;
        uint8_t dst_flags = 0;
        dst = bm_get_handle_ex(dst_h, BM_KIND_BUFFER, NULL, &dst_flags, NULL, NULL);
        if (dst == nil) goto done;
        if ((dst_flags & BM_BUF_FLAG_READONLY) != 0) {
            bm_set_err("blit_copy_buffer cannot write to read-only mmap buffer");
            goto done;
        }
        if (dev == nil || src.device != dev || dst.device != dev) {
            bm_set_err("blit_copy_buffer queue and buffers must belong to the same Metal device");
            goto done;
        }
        if (src.storageMode == MTLStorageModeMemoryless || dst.storageMode == MTLStorageModeMemoryless) {
            bm_set_err("blit_copy_buffer does not support memoryless buffers");
            goto done;
        }
        if (len == 0) {
            bm_set_err("blit_copy_buffer length must be greater than zero");
            goto done;
        }
        uint64_t src_len = (uint64_t)src.length;
        uint64_t dst_len = (uint64_t)dst.length;
        if (src_off > src_len || len > src_len - src_off) {
            bm_set_err("blit_copy_buffer source range out of bounds");
            goto done;
        }
        if (dst_off > dst_len || len > dst_len - dst_off) {
            bm_set_err("blit_copy_buffer destination range out of bounds");
            goto done;
        }
        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (cb == nil) {
            bm_set_err("commandBuffer returned nil");
            goto done;
        }
        enc = [cb blitCommandEncoder];
        if (enc == nil) {
            bm_set_err("blitCommandEncoder returned nil");
            goto done;
        }
        [enc copyFromBuffer:src sourceOffset:(NSUInteger)src_off toBuffer:dst destinationOffset:(NSUInteger)dst_off size:(NSUInteger)len];
        [enc endEncoding];
        ended = true;
        [cb commit];
        [cb waitUntilCompleted];
        g_last_gpu_ns = bm_cb_gpu_ns(cb);
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            bm_set_nserror("blit_copy_buffer command buffer failed", cb.error);
            goto done;
        }
        ret = 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        if (enc != nil && !ended) {
            @try { [enc endEncoding]; } @catch (id ignored) { (void)ignored; }
        }
        bm_release_nothrow(dst);
        bm_release_nothrow(src);
        bm_release_nothrow(q);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_blit_copy_texture_to_buffer(
    uint64_t q_h,
    uint64_t tex_h,
    uint64_t mip,
    uint64_t dst_buf_h,
    uint64_t dst_off,
    uint64_t bytes_per_row
) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLCommandQueue> q = nil;
    id<MTLTexture> tex = nil;
    id<MTLBuffer> dst = nil;
    id<MTLBlitCommandEncoder> enc = nil;
    bool ended = false;
    @try {
        bm_clear_err();
        g_last_gpu_ns = 0;
        q = bm_get_handle(q_h, BM_KIND_QUEUE, NULL, NULL);
        if (q == nil) goto done;
        id<MTLDevice> dev = q.device;
        tex = bm_get_handle(tex_h, BM_KIND_TEXTURE, NULL, NULL);
        if (tex == nil) goto done;
        uint8_t dst_flags = 0;
        dst = bm_get_handle_ex(dst_buf_h, BM_KIND_BUFFER, NULL, &dst_flags, NULL, NULL);
        if (dst == nil) goto done;
        if ((dst_flags & BM_BUF_FLAG_READONLY) != 0) {
            bm_set_err("blit_copy_texture_to_buffer cannot write to read-only mmap buffer");
            goto done;
        }
        if (dev == nil || tex.device != dev || dst.device != dev) {
            bm_set_err("blit_copy_texture_to_buffer resources must belong to the same Metal device");
            goto done;
        }
        if (tex.storageMode == MTLStorageModeMemoryless) {
            bm_set_err("blit_copy_texture_to_buffer does not support memoryless textures");
            goto done;
        }
        if (dst.storageMode == MTLStorageModeMemoryless) {
            bm_set_err("blit_copy_texture_to_buffer does not support memoryless buffers");
            goto done;
        }
        if (tex.textureType != MTLTextureType2D || tex.sampleCount != 1) {
            bm_set_err("blit_copy_texture_to_buffer requires a single-sample 2D texture");
            goto done;
        }
        uint64_t mip_count = (uint64_t)tex.mipmapLevelCount;
        if (mip >= mip_count || mip >= 64) {
            bm_set_err("blit_copy_texture_to_buffer mip %llu out of range (mipmapLevelCount=%llu)", (unsigned long long)mip, (unsigned long long)mip_count);
            goto done;
        }
        uint64_t fmt = (uint64_t)tex.pixelFormat;
        uint64_t bpp = bm_pixel_format_bpp(fmt);
        if (bpp == 0) {
            bm_set_err("blit_copy_texture_to_buffer unsupported pixel format %llu", (unsigned long long)fmt);
            goto done;
        }
        uint64_t mip_w = (uint64_t)tex.width >> mip;
        uint64_t mip_h = (uint64_t)tex.height >> mip;
        if (mip_w == 0) mip_w = 1;
        if (mip_h == 0) mip_h = 1;
        if (mip_w > UINT64_MAX / bpp) {
            bm_set_err("blit_copy_texture_to_buffer row byte size overflow");
            goto done;
        }
        uint64_t min_row = mip_w * bpp;
        uint64_t row_align = bpp;
        uint64_t max_row = 32767ULL * bpp;
        if (bytes_per_row > max_row) {
            bm_set_err(
                "blit_copy_texture_to_buffer bytes_per_row %llu exceeds maximum %llu",
                (unsigned long long)bytes_per_row,
                (unsigned long long)max_row
            );
            goto done;
        }
        if (bytes_per_row < min_row || (bytes_per_row % row_align) != 0) {
            bm_set_err(
                "blit_copy_texture_to_buffer bytes_per_row %llu must be >= %llu and a multiple of %llu",
                (unsigned long long)bytes_per_row,
                (unsigned long long)min_row,
                (unsigned long long)row_align
            );
            goto done;
        }
        if (bytes_per_row > UINT64_MAX / mip_h) {
            bm_set_err("blit_copy_texture_to_buffer total byte size overflow");
            goto done;
        }
        uint64_t total = bytes_per_row * mip_h;
        uint64_t off_align = (bm_is_depth_stencil_format(fmt) && bpp < 4) ? 4 : bpp;
        if ((dst_off % off_align) != 0) {
            bm_set_err("blit_copy_texture_to_buffer dst_off %llu must be aligned to %llu bytes", (unsigned long long)dst_off, (unsigned long long)off_align);
            goto done;
        }
        uint64_t dst_len = (uint64_t)dst.length;
        if (dst_off > dst_len || total > dst_len - dst_off) {
            bm_set_err(
                "blit_copy_texture_to_buffer destination buffer too small: off=%llu need=%llu len=%llu",
                (unsigned long long)dst_off,
                (unsigned long long)total,
                (unsigned long long)dst_len
            );
            goto done;
        }
        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (cb == nil) {
            bm_set_err("commandBuffer returned nil");
            goto done;
        }
        enc = [cb blitCommandEncoder];
        if (enc == nil) {
            bm_set_err("blitCommandEncoder returned nil");
            goto done;
        }
        [enc copyFromTexture:tex
                 sourceSlice:0
                 sourceLevel:(NSUInteger)mip
                sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake((NSUInteger)mip_w, (NSUInteger)mip_h, 1)
                    toBuffer:dst
           destinationOffset:(NSUInteger)dst_off
      destinationBytesPerRow:(NSUInteger)bytes_per_row
    destinationBytesPerImage:(NSUInteger)total];
        [enc endEncoding];
        ended = true;
        [cb commit];
        [cb waitUntilCompleted];
        g_last_gpu_ns = bm_cb_gpu_ns(cb);
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            bm_set_nserror("blit_copy_texture_to_buffer command buffer failed", cb.error);
            goto done;
        }
        ret = 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        if (enc != nil && !ended) {
            @try { [enc endEncoding]; } @catch (id ignored) { (void)ignored; }
        }
        bm_release_nothrow(dst);
        bm_release_nothrow(tex);
        bm_release_nothrow(q);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_render_pipeline_mrt(
    uint64_t dev_h,
    uint64_t vert_fn_h,
    uint64_t frag_fn_h,
    const uint64_t *color_fmts,
    size_t color_count,
    uint64_t depth_fmt_raw,
    uint64_t sample_count,
    uint64_t blend_mode,
    uint64_t support_icb
) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id<MTLFunction> vf = nil;
    id<MTLFunction> ff = nil;
    MTLRenderPipelineDescriptor *desc = nil;
    id<MTLRenderPipelineState> pso = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) goto done;
        if (color_count > 8) {
            bm_set_err("render pipeline color_count %zu exceeds limit 8", color_count);
            goto done;
        }
        if (color_count > 0 && color_fmts == NULL) {
            bm_set_err("render pipeline color_fmts pointer is NULL with non-zero count %zu", color_count);
            goto done;
        }
        if (depth_fmt_raw != 0 && !bm_is_depth_format(depth_fmt_raw)) {
            bm_set_err("invalid depth pixel format %llu (expected 0, 250, 252, or 260)", (unsigned long long)depth_fmt_raw);
            goto done;
        }
        if (!bm_is_valid_sample_count(d, sample_count)) goto done;
        if (blend_mode > 3) {
            bm_set_err("invalid blend_mode %llu (expected 0..=3)", (unsigned long long)blend_mode);
            goto done;
        }
        vf = bm_get_handle(vert_fn_h, BM_KIND_FUNCTION, NULL, NULL);
        if (vf == nil) goto done;
        if (vf.device != d) {
            bm_set_err("vertex function belongs to a different Metal device");
            goto done;
        }
        if (vf.functionType != MTLFunctionTypeVertex) {
            bm_set_err("render pipeline requires a vertex function (got functionType=%lu)", (unsigned long)vf.functionType);
            goto done;
        }
        if (frag_fn_h != 0) {
            ff = bm_get_handle(frag_fn_h, BM_KIND_FUNCTION, NULL, NULL);
            if (ff == nil) goto done;
            if (ff.device != d) {
                bm_set_err("fragment function belongs to a different Metal device");
                goto done;
            }
            if (ff.functionType != MTLFunctionTypeFragment) {
                bm_set_err("render pipeline fragment argument is not a fragment function (got functionType=%lu)", (unsigned long)ff.functionType);
                goto done;
            }
        }
        for (size_t i = 0; i < color_count; i++) {
            uint64_t cf = color_fmts[i];
            if (cf != 0 && !bm_is_valid_color_format(cf)) {
                bm_set_err("invalid color attachment[%zu] pixel format %llu", i, (unsigned long long)cf);
                goto done;
            }
            if (cf != 0 && blend_mode != 0 && bm_is_integer_color_format(cf)) {
                bm_set_err("blending is not supported on integer color format %llu at slot %zu", (unsigned long long)cf, i);
                goto done;
            }
            if (cf != 0 && blend_mode != 0 && bm_is_32bit_float_format(cf)) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                bool supports_f32_blend = [d supportsFamily:MTLGPUFamilyMac2];
#pragma clang diagnostic pop
                if (!supports_f32_blend) {
                    bm_set_err("blending on 32-bit float format %llu at slot %zu requires MTLGPUFamilyMac2", (unsigned long long)cf, i);
                    goto done;
                }
            }
            if (cf == MTLPixelFormatRGB9E5Float && blend_mode != 0 && ![d supportsFamily:MTLGPUFamilyApple7]) {
                bm_set_err("blending on RGB9E5Float at slot %zu requires Apple Silicon GPU family", i);
                goto done;
            }
        }

        desc = [[MTLRenderPipelineDescriptor alloc] init];
        if (desc == nil) {
            bm_set_err("MTLRenderPipelineDescriptor alloc/init returned nil");
            goto done;
        }
        desc.vertexFunction = vf;
        desc.fragmentFunction = ff;
        bool raster = (ff != nil || depth_fmt_raw != 0);
        desc.rasterizationEnabled = raster ? YES : NO;
        desc.rasterSampleCount = (NSUInteger)sample_count;
        desc.supportIndirectCommandBuffers = (support_icb != 0) ? YES : NO;
        for (size_t i = 0; i < color_count; i++) {
            uint64_t cf = color_fmts[i];
            if (cf != 0) {
                MTLRenderPipelineColorAttachmentDescriptor *ca = desc.colorAttachments[i];
                ca.pixelFormat = (MTLPixelFormat)cf;
                bm_apply_blend_mode(ca, blend_mode);
            }
        }
        if (depth_fmt_raw != 0) {
            desc.depthAttachmentPixelFormat = (MTLPixelFormat)depth_fmt_raw;
        }
        NSError *err = nil;
        pso = [d newRenderPipelineStateWithDescriptor:desc error:&err];
        if (pso == nil) {
            bm_set_nserror("newRenderPipelineStateWithDescriptor failed", err);
            goto done;
        }
        uint64_t c0 = (color_count > 0) ? color_fmts[0] : 0;
        uint8_t incompatible_clear_draw = (color_count != 1 || depth_fmt_raw != 0 || sample_count != 1) ? 1u : 0u;
        ret = bm_alloc_handle_ex(pso, BM_KIND_RENDER_PSO, (ff != nil) ? 1u : 0u, 0u, incompatible_clear_draw, c0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(pso);
        bm_release_nothrow(desc);
        bm_release_nothrow(ff);
        bm_release_nothrow(vf);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_mesh_pipeline_mrt(
    uint64_t dev_h,
    uint64_t obj_fn_h,
    uint64_t mesh_fn_h,
    uint64_t frag_fn_h,
    const uint64_t *color_fmts,
    size_t color_count,
    uint64_t depth_fmt_raw,
    uint64_t sample_count,
    uint64_t payload_len,
    uint64_t support_icb
) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id<MTLFunction> of = nil;
    id<MTLFunction> mf = nil;
    id<MTLFunction> ff = nil;
    MTLMeshRenderPipelineDescriptor *desc = nil;
    id<MTLRenderPipelineState> pso = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) goto done;
        if (![d supportsFamily:MTLGPUFamilyMetal3]) {
            bm_set_err("device does not support MTLGPUFamilyMetal3 required for mesh pipelines");
            goto done;
        }
        if (color_count > 8) {
            bm_set_err("mesh pipeline color_count %zu exceeds limit 8", color_count);
            goto done;
        }
        if (color_count > 0 && color_fmts == NULL) {
            bm_set_err("mesh pipeline color_fmts pointer is NULL with non-zero count %zu", color_count);
            goto done;
        }
        if (depth_fmt_raw != 0 && !bm_is_depth_format(depth_fmt_raw)) {
            bm_set_err("invalid depth pixel format %llu (expected 0, 250, 252, or 260)", (unsigned long long)depth_fmt_raw);
            goto done;
        }
        if (!bm_is_valid_sample_count(d, sample_count)) goto done;
        if (payload_len > 16384) {
            bm_set_err("mesh pipeline payload_len %llu exceeds maximum 16384", (unsigned long long)payload_len);
            goto done;
        }
        if (obj_fn_h != 0) {
            of = bm_get_handle(obj_fn_h, BM_KIND_FUNCTION, NULL, NULL);
            if (of == nil) goto done;
            if (of.device != d) {
                bm_set_err("object function belongs to a different Metal device");
                goto done;
            }
            if (of.functionType != MTLFunctionTypeObject) {
                bm_set_err("mesh pipeline object argument is not an object function (got functionType=%lu)", (unsigned long)of.functionType);
                goto done;
            }
        } else if (payload_len != 0) {
            bm_set_err("mesh pipeline payload_len must be 0 when obj_fn is null");
            goto done;
        }
        mf = bm_get_handle(mesh_fn_h, BM_KIND_FUNCTION, NULL, NULL);
        if (mf == nil) goto done;
        if (mf.device != d) {
            bm_set_err("mesh function belongs to a different Metal device");
            goto done;
        }
        if (mf.functionType != MTLFunctionTypeMesh) {
            bm_set_err("mesh pipeline requires a mesh function (got functionType=%lu)", (unsigned long)mf.functionType);
            goto done;
        }
        if (frag_fn_h != 0) {
            ff = bm_get_handle(frag_fn_h, BM_KIND_FUNCTION, NULL, NULL);
            if (ff == nil) goto done;
            if (ff.device != d) {
                bm_set_err("fragment function belongs to a different Metal device");
                goto done;
            }
            if (ff.functionType != MTLFunctionTypeFragment) {
                bm_set_err("mesh pipeline fragment argument is not a fragment function (got functionType=%lu)", (unsigned long)ff.functionType);
                goto done;
            }
        }
        for (size_t i = 0; i < color_count; i++) {
            uint64_t cf = color_fmts[i];
            if (cf != 0 && !bm_is_valid_color_format(cf)) {
                bm_set_err("invalid mesh pipeline color attachment[%zu] pixel format %llu", i, (unsigned long long)cf);
                goto done;
            }
        }

        desc = [[MTLMeshRenderPipelineDescriptor alloc] init];
        if (desc == nil) {
            bm_set_err("MTLMeshRenderPipelineDescriptor alloc/init returned nil");
            goto done;
        }
        if (of != nil) desc.objectFunction = of;
        desc.meshFunction = mf;
        desc.fragmentFunction = ff;
        bool raster = (ff != nil || depth_fmt_raw != 0);
        desc.rasterizationEnabled = raster ? YES : NO;
        desc.rasterSampleCount = (NSUInteger)sample_count;
        desc.supportIndirectCommandBuffers = (support_icb != 0) ? YES : NO;
        if (payload_len > 0) desc.payloadMemoryLength = (NSUInteger)payload_len;
        for (size_t i = 0; i < color_count; i++) {
            if (color_fmts[i] != 0) {
                desc.colorAttachments[i].pixelFormat = (MTLPixelFormat)color_fmts[i];
            }
        }
        if (depth_fmt_raw != 0) {
            desc.depthAttachmentPixelFormat = (MTLPixelFormat)depth_fmt_raw;
        }
        NSError *err = nil;
        pso = [d newRenderPipelineStateWithMeshDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
        if (pso == nil) {
            bm_set_nserror("newRenderPipelineStateWithMeshDescriptor failed", err);
            goto done;
        }
        uint64_t c0 = (color_count > 0) ? color_fmts[0] : 0;
        ret = bm_alloc_handle_ex(pso, BM_KIND_MESH_PSO, (ff != nil) ? 1u : 0u, (of != nil) ? 1u : 0u, 0u, c0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(pso);
        bm_release_nothrow(desc);
        bm_release_nothrow(ff);
        bm_release_nothrow(mf);
        bm_release_nothrow(of);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_tile_pipeline(
    uint64_t dev_h,
    uint64_t tile_fn_h,
    const uint64_t *color_fmts,
    size_t color_count,
    uint64_t sample_count,
    uint64_t tg_matches_tile
) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id<MTLFunction> tf = nil;
    MTLTileRenderPipelineDescriptor *desc = nil;
    id<MTLRenderPipelineState> pso = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) goto done;
        if (color_count > 8) {
            bm_set_err("tile pipeline color_count %zu exceeds limit 8", color_count);
            goto done;
        }
        if (color_count > 0 && color_fmts == NULL) {
            bm_set_err("tile pipeline color_fmts pointer is NULL with non-zero count %zu", color_count);
            goto done;
        }
        if (!bm_is_valid_sample_count(d, sample_count)) goto done;
        tf = bm_get_handle(tile_fn_h, BM_KIND_FUNCTION, NULL, NULL);
        if (tf == nil) goto done;
        if (tf.device != d) {
            bm_set_err("tile function belongs to a different Metal device");
            goto done;
        }
        if (tf.functionType != MTLFunctionTypeKernel && tf.functionType != MTLFunctionTypeFragment) {
            bm_set_err("tile pipeline requires a kernel or fragment function (got functionType=%lu)", (unsigned long)tf.functionType);
            goto done;
        }
        for (size_t i = 0; i < color_count; i++) {
            uint64_t cf = color_fmts[i];
            if (cf != 0 && !bm_is_valid_color_format(cf)) {
                bm_set_err("invalid tile pipeline color attachment[%zu] pixel format %llu", i, (unsigned long long)cf);
                goto done;
            }
        }
        desc = [[MTLTileRenderPipelineDescriptor alloc] init];
        if (desc == nil) {
            bm_set_err("MTLTileRenderPipelineDescriptor alloc/init returned nil");
            goto done;
        }
        desc.tileFunction = tf;
        desc.rasterSampleCount = (NSUInteger)sample_count;
        desc.threadgroupSizeMatchesTileSize = (tg_matches_tile != 0) ? YES : NO;
        for (size_t i = 0; i < color_count; i++) {
            if (color_fmts[i] != 0) {
                desc.colorAttachments[i].pixelFormat = (MTLPixelFormat)color_fmts[i];
            }
        }
        NSError *err = nil;
        pso = [d newRenderPipelineStateWithTileDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
        if (pso == nil) {
            bm_set_nserror("newRenderPipelineStateWithTileDescriptor failed", err);
            goto done;
        }
        uint64_t c0 = (color_count > 0) ? color_fmts[0] : 0;
        ret = bm_alloc_handle(pso, BM_KIND_TILE_PSO, 1u, c0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(pso);
        bm_release_nothrow(desc);
        bm_release_nothrow(tf);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_render_pso_imageblock_sample_len(uint64_t pso_h) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id p = nil;
    @try {
        bm_clear_err();
        p = bm_get_render_pso_handle(pso_h, NULL, NULL);
        if (p == nil) goto done;
        ret = (uint64_t)((id<MTLRenderPipelineState>)p).imageblockSampleLength;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(p);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_depth_stencil_state(uint64_t dev_h, uint64_t compare_fn_raw, uint64_t depth_write) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    MTLDepthStencilDescriptor *desc = nil;
    id<MTLDepthStencilState> dss = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) goto done;
        if (compare_fn_raw > 7) {
            bm_set_err("invalid depth compare function %llu (expected 0..=7)", (unsigned long long)compare_fn_raw);
            goto done;
        }
        desc = [[MTLDepthStencilDescriptor alloc] init];
        if (desc == nil) {
            bm_set_err("MTLDepthStencilDescriptor alloc/init returned nil");
            goto done;
        }
        desc.depthCompareFunction = (MTLCompareFunction)compare_fn_raw;
        desc.depthWriteEnabled = (depth_write != 0) ? YES : NO;
        dss = [d newDepthStencilStateWithDescriptor:desc];
        if (dss == nil) {
            bm_set_err("newDepthStencilStateWithDescriptor returned nil");
            goto done;
        }
        ret = bm_alloc_handle(dss, BM_KIND_DEPTH_STATE, 0, 0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(dss);
        bm_release_nothrow(desc);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_device_new_icb(
    uint64_t dev_h,
    uint64_t max_cmds,
    uint64_t cmd_types_raw,
    uint64_t inherit_pso,
    uint64_t inherit_bufs,
    uint64_t max_vbufs,
    uint64_t max_fbufs,
    uint64_t max_obufs,
    uint64_t max_mbufs
) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    MTLIndirectCommandBufferDescriptor *desc = nil;
    id<MTLIndirectCommandBuffer> icb = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) goto done;
        if (max_cmds == 0 || max_cmds > 1048576) {
            bm_set_err("ICB max_cmds %llu out of valid range (1..=1048576)", (unsigned long long)max_cmds);
            goto done;
        }
        const uint64_t render_mask = (uint64_t)(
            MTLIndirectCommandTypeDraw |
            MTLIndirectCommandTypeDrawIndexed |
            MTLIndirectCommandTypeDrawMeshThreadgroups |
            MTLIndirectCommandTypeDrawMeshThreads
        );
        const uint64_t compute_mask = (uint64_t)(
            MTLIndirectCommandTypeConcurrentDispatch |
            MTLIndirectCommandTypeConcurrentDispatchThreads
        );
        const uint64_t valid_mask = render_mask | compute_mask;
        if (cmd_types_raw == 0 || (cmd_types_raw & ~valid_mask) != 0) {
            bm_set_err("ICB cmd_types 0x%llx is invalid or empty", (unsigned long long)cmd_types_raw);
            goto done;
        }
        if ((cmd_types_raw & render_mask) != 0 && (cmd_types_raw & compute_mask) != 0) {
            bm_set_err("ICB cmd_types cannot mix render and compute command types");
            goto done;
        }
        const uint64_t mesh_mask = (uint64_t)(
            MTLIndirectCommandTypeDrawMeshThreadgroups |
            MTLIndirectCommandTypeDrawMeshThreads
        );
        if ((cmd_types_raw & mesh_mask) != 0 && ![d supportsFamily:MTLGPUFamilyMetal3]) {
            bm_set_err("ICB mesh command types require MTLGPUFamilyMetal3");
            goto done;
        }
        if (max_vbufs > 31 || max_fbufs > 31 || max_obufs > 31 || max_mbufs > 31) {
            bm_set_err("ICB max buffer bind counts must be <= 31");
            goto done;
        }
        if ((cmd_types_raw & compute_mask) != 0 && (max_vbufs | max_fbufs | max_obufs | max_mbufs) != 0) {
            bm_set_err("compute-only ICB must have zero render buffer bind counts");
            goto done;
        }
        if (inherit_bufs != 0 && (max_vbufs | max_fbufs | max_obufs | max_mbufs) != 0) {
            bm_set_err("ICB max buffer bind counts must be 0 when inherit_buffers is enabled");
            goto done;
        }
        desc = [[MTLIndirectCommandBufferDescriptor alloc] init];
        if (desc == nil) {
            bm_set_err("MTLIndirectCommandBufferDescriptor alloc/init returned nil");
            goto done;
        }
        desc.commandTypes = (MTLIndirectCommandType)cmd_types_raw;
        desc.inheritPipelineState = (inherit_pso != 0) ? YES : NO;
        desc.inheritBuffers = (inherit_bufs != 0) ? YES : NO;
        desc.maxVertexBufferBindCount = (NSUInteger)max_vbufs;
        desc.maxFragmentBufferBindCount = (NSUInteger)max_fbufs;
        desc.maxObjectBufferBindCount = (NSUInteger)max_obufs;
        desc.maxMeshBufferBindCount = (NSUInteger)max_mbufs;
        icb = [d newIndirectCommandBufferWithDescriptor:desc maxCommandCount:(NSUInteger)max_cmds options:MTLResourceStorageModeShared];
        if (icb == nil) {
            bm_set_err("newIndirectCommandBufferWithDescriptor returned nil");
            goto done;
        }
        ret = bm_alloc_handle_ex(icb, BM_KIND_ICB, (inherit_pso != 0) ? 1u : 0u, 0u, 0u, cmd_types_raw);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(icb);
        bm_release_nothrow(desc);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_icb_gpu_resource_id(uint64_t icb_h) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLIndirectCommandBuffer> icb = nil;
    @try {
        bm_clear_err();
        icb = bm_get_handle(icb_h, BM_KIND_ICB, NULL, NULL);
        if (icb == nil) goto done;
        ret = icb.gpuResourceID._impl;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(icb);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_icb_reset(uint64_t icb_h, uint64_t start, uint64_t count) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLIndirectCommandBuffer> icb = nil;
    @try {
        bm_clear_err();
        icb = bm_get_handle(icb_h, BM_KIND_ICB, NULL, NULL);
        if (icb == nil) goto done;
        if (icb.storageMode != MTLStorageModeShared) {
            bm_set_err("icb_reset requires a Shared indirect command buffer");
            goto done;
        }
        uint64_t sz = (uint64_t)icb.size;
        if (start > sz || count > sz - start) {
            bm_set_err("icb_reset range (%llu..+%llu) out of bounds for size %llu", (unsigned long long)start, (unsigned long long)count, (unsigned long long)sz);
            goto done;
        }
        if (count > 0) {
            [icb resetWithRange:NSMakeRange((NSUInteger)start, (NSUInteger)count)];
        }
        ret = 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(icb);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_queue_optimize_icb(uint64_t q_h, uint64_t icb_h, uint64_t start, uint64_t count) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLCommandQueue> q = nil;
    id<MTLIndirectCommandBuffer> icb = nil;
    id<MTLBlitCommandEncoder> enc = nil;
    bool ended = false;
    @try {
        bm_clear_err();
        g_last_gpu_ns = 0;
        q = bm_get_handle(q_h, BM_KIND_QUEUE, NULL, NULL);
        if (q == nil) goto done;
        id<MTLDevice> dev = q.device;
        icb = bm_get_handle(icb_h, BM_KIND_ICB, NULL, NULL);
        if (icb == nil) goto done;
        if (dev == nil || icb.device != dev) {
            bm_set_err("optimize_icb queue and ICB must belong to the same Metal device");
            goto done;
        }
        uint64_t sz = (uint64_t)icb.size;
        if (start > sz || count > sz - start) {
            bm_set_err("optimize_icb range (%llu..+%llu) out of bounds for size %llu", (unsigned long long)start, (unsigned long long)count, (unsigned long long)sz);
            goto done;
        }
        if (count == 0) {
            ret = 0;
            goto done;
        }
        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (cb == nil) {
            bm_set_err("commandBuffer returned nil");
            goto done;
        }
        enc = [cb blitCommandEncoder];
        if (enc == nil) {
            bm_set_err("blitCommandEncoder returned nil");
            goto done;
        }
        [enc optimizeIndirectCommandBuffer:icb withRange:NSMakeRange((NSUInteger)start, (NSUInteger)count)];
        [enc endEncoding];
        ended = true;
        [cb commit];
        [cb waitUntilCompleted];
        g_last_gpu_ns = bm_cb_gpu_ns(cb);
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            bm_set_nserror("optimize_icb command buffer failed", cb.error);
            goto done;
        }
        ret = 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        if (enc != nil && !ended) {
            @try { [enc endEncoding]; } @catch (id ignored) { (void)ignored; }
        }
        bm_release_nothrow(icb);
        bm_release_nothrow(q);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

static size_t bm_count_allocations(id obj, BmKind kind) {
    if (obj == nil) return 0;
    id<MTLDevice> rdev = nil;
    bool memless = false;
    if (!bm_resource_device_and_memoryless(obj, kind, &rdev, &memless) || memless) {
        return 0;
    }
    (void)rdev;
    size_t n = 1;
    if (kind == BM_KIND_TENSOR) {
        if (@available(macOS 26.0, *)) {
            id<MTLTensor> tt = (id<MTLTensor>)obj;
            if (tt.buffer != nil && tt.buffer.storageMode != MTLStorageModeMemoryless) {
                n += 1;
            }
            if (@available(macOS 27.0, *)) {
                for (id<MTLTensorAuxiliaryPlane> ap in tt.auxiliaryPlanes) {
                    if (ap.buffer != nil && ap.buffer.storageMode != MTLStorageModeMemoryless) {
                        n += 1;
                    }
                }
            }
        }
    }
    return n;
}

static void bm_rs_add_resource(id<MTLResidencySet> rs, id obj, BmKind kind) API_AVAILABLE(macos(15.0)) {
    if (rs == nil || obj == nil) return;
    id<MTLDevice> rdev = nil;
    bool memless = false;
    if (!bm_resource_device_and_memoryless(obj, kind, &rdev, &memless) || memless) {
        return;
    }
    (void)rdev;
    [rs addAllocation:(id<MTLAllocation>)obj];
    if (kind == BM_KIND_TENSOR) {
        if (@available(macOS 26.0, *)) {
            id<MTLTensor> tt = (id<MTLTensor>)obj;
            id<MTLBuffer> tb = tt.buffer;
            if (tb != nil && tb.storageMode != MTLStorageModeMemoryless) {
                [rs addAllocation:tb];
            }
            if (@available(macOS 27.0, *)) {
                for (id<MTLTensorAuxiliaryPlane> ap in tt.auxiliaryPlanes) {
                    id<MTLBuffer> ab = ap.buffer;
                    if (ab != nil && ab.storageMode != MTLStorageModeMemoryless) {
                        [rs addAllocation:ab];
                    }
                }
            }
        }
    }
}

// Dedicated lock serializing MTLResidencySet mutations (never held while acquiring g_tbl_mu).
static pthread_mutex_t g_rs_mu = PTHREAD_MUTEX_INITIALIZER;

uint64_t bm_device_new_residency_set(uint64_t dev_h, uint64_t initial_cap) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id rsd = nil;
    id rs = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 15.0, *)) {
            d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
            if (d == nil) goto done;
            if (initial_cap > 1048576) {
                bm_set_err("residency set initial_cap %llu exceeds limit 1048576", (unsigned long long)initial_cap);
                goto done;
            }
            MTLResidencySetDescriptor *rsd_t = [[MTLResidencySetDescriptor alloc] init];
            rsd = rsd_t;
            if (rsd_t == nil) {
                bm_set_err("MTLResidencySetDescriptor alloc/init returned nil");
                goto done;
            }
            rsd_t.initialCapacity = (NSUInteger)initial_cap;
            NSError *err = nil;
            rs = [d newResidencySetWithDescriptor:rsd_t error:&err];
            if (rs == nil) {
                bm_set_nserror("newResidencySetWithDescriptor failed", err);
                goto done;
            }
            ret = bm_alloc_handle(rs, BM_KIND_RESIDENCY_SET, 0, 0);
        } else {
            bm_set_err("MTLResidencySet requires macOS 15.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(rs);
        bm_release_nothrow(rsd);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_residency_set_add(uint64_t rs_h, uint64_t alloc_h) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id rs = nil;
    id obj = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 15.0, *)) {
            rs = bm_get_handle(rs_h, BM_KIND_RESIDENCY_SET, NULL, NULL);
            if (rs == nil) goto done;
            id<MTLResidencySet> rs_t = (id<MTLResidencySet>)rs;
            uint8_t raw_kind = (uint8_t)(alloc_h >> 56);
            if (raw_kind == BM_KIND_COMPUTE_PSO) {
                obj = bm_get_handle(alloc_h, BM_KIND_COMPUTE_PSO, NULL, NULL);
                if (obj == nil) goto done;
                id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)obj;
                if (pso.device != rs_t.device) {
                    bm_set_err("residency set and allocation must belong to the same Metal device");
                    goto done;
                }
                pthread_mutex_lock(&g_rs_mu);
                @try {
                    [rs_t addAllocation:(id<MTLAllocation>)pso];
                } @finally {
                    pthread_mutex_unlock(&g_rs_mu);
                }
                ret = 0;
            } else {
                BmKind rkind = BM_KIND_NONE;
                obj = bm_get_resource_handle(alloc_h, &rkind);
                if (obj == nil) goto done;
                id<MTLDevice> rdev = nil;
                bool memless = false;
                if (!bm_resource_device_and_memoryless(obj, rkind, &rdev, &memless)) goto done;
                if (rdev != rs_t.device) {
                    bm_set_err("residency set and allocation must belong to the same Metal device");
                    goto done;
                }
                if (memless) {
                    bm_set_err("residency sets do not support memoryless resources");
                    goto done;
                }
                pthread_mutex_lock(&g_rs_mu);
                @try {
                    bm_rs_add_resource(rs_t, obj, rkind);
                } @finally {
                    pthread_mutex_unlock(&g_rs_mu);
                }
                ret = 0;
            }
        } else {
            bm_set_err("MTLResidencySet requires macOS 15.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(obj);
        bm_release_nothrow(rs);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_residency_set_commit(uint64_t rs_h) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id rs = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 15.0, *)) {
            rs = bm_get_handle(rs_h, BM_KIND_RESIDENCY_SET, NULL, NULL);
            if (rs == nil) goto done;
            pthread_mutex_lock(&g_rs_mu);
            @try {
                [(id<MTLResidencySet>)rs commit];
            } @finally {
                pthread_mutex_unlock(&g_rs_mu);
            }
            ret = 0;
        } else {
            bm_set_err("MTLResidencySet requires macOS 15.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(rs);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

// --- Atomic Batched TBDR Render Pass (Classic & Metal 4) ---

#define BM_ROP_STRIDE 10u
#define BM_ROP_MAX_OPS 65536u

typedef struct {
    id *items;
    size_t len;
    size_t cap;
} BmObjPool;

static id bm_obj_pool_adopt(BmObjPool *p, id NS_RELEASES_ARGUMENT obj) NS_RETURNS_NOT_RETAINED;
static id bm_obj_pool_adopt(BmObjPool *p, id NS_RELEASES_ARGUMENT obj) {
    if (obj == nil) {
        return nil;
    }
    if (p->len == p->cap) {
        size_t new_cap = (p->cap == 0) ? 32u : (p->cap * 2u);
        if (new_cap < p->cap || new_cap > SIZE_MAX / sizeof(id)) {
            bm_release_nothrow(obj);
            bm_set_err("out of memory growing render pass retained object pool");
            return nil;
        }
        id *arr = (id *)calloc(new_cap, sizeof(id));
        if (arr == NULL) {
            bm_release_nothrow(obj);
            bm_set_err("out of memory growing render pass retained object pool");
            return nil;
        }
        if (p->items != NULL && p->len > 0) {
            memcpy(arr, p->items, p->len * sizeof(id));
        }
        free(p->items);
        p->items = arr;
        p->cap = new_cap;
    }
    p->items[p->len] = obj;
    p->len += 1;
    return p->items[p->len - 1];
}

static id bm_pool_get_handle_fmt(BmObjPool *p, uint64_t h, BmKind expected_kind, uint8_t *out_raster, uint64_t *out_fmt) NS_RETURNS_NOT_RETAINED;
static id bm_pool_get_handle_fmt(BmObjPool *p, uint64_t h, BmKind expected_kind, uint8_t *out_raster, uint64_t *out_fmt) {
    return bm_obj_pool_adopt(p, bm_get_handle(h, expected_kind, out_raster, out_fmt));
}

static id bm_pool_get_handle(BmObjPool *p, uint64_t h, BmKind expected_kind, uint8_t *out_raster) NS_RETURNS_NOT_RETAINED;
static id bm_pool_get_handle(BmObjPool *p, uint64_t h, BmKind expected_kind, uint8_t *out_raster) {
    return bm_pool_get_handle_fmt(p, h, expected_kind, out_raster, NULL);
}

static id bm_pool_get_resource_ex(
    BmObjPool *p,
    uint64_t h,
    BmKind *out_kind,
    uint8_t *out_flags,
    uint8_t *out_flags2
) NS_RETURNS_NOT_RETAINED;
static id bm_pool_get_resource_ex(
    BmObjPool *p,
    uint64_t h,
    BmKind *out_kind,
    uint8_t *out_flags,
    uint8_t *out_flags2
) {
    return bm_obj_pool_adopt(p, bm_get_resource_handle_ex(h, out_kind, out_flags, out_flags2));
}

static id bm_pool_get_render_pso(BmObjPool *p, uint64_t h, BmKind *out_kind, uint8_t *out_flags) NS_RETURNS_NOT_RETAINED;
static id bm_pool_get_render_pso(BmObjPool *p, uint64_t h, BmKind *out_kind, uint8_t *out_flags) {
    return bm_obj_pool_adopt(p, bm_get_render_pso_handle(h, out_kind, out_flags));
}

static void bm_obj_pool_drain(BmObjPool *p, bool can_release) {
    if (p->items != NULL) {
        for (size_t i = 0; i < p->len; i++) {
            id obj = p->items[i];
            p->items[i] = nil;
            bm_release_inflight_nothrow(can_release, obj);
        }
        free(p->items);
        p->items = NULL;
    }
    p->len = 0;
    p->cap = 0;
}

typedef struct {
    uint64_t opcode;
    uint64_t a[9];
    int64_t base_vertex;
    id obj; // non-owning; owned by BmRenderPassPlan.retained
    BmKind obj_kind;
} BmDecodedOp;

typedef struct {
    BmObjPool retained;
    id<MTLTexture> color_tex[8];
    id<MTLTexture> color_resolve[8];
    uint64_t color_load[8];
    uint64_t color_store[8];
    double color_clear[8][4];
    size_t color_count;
    id<MTLTexture> depth_tex;
    uint64_t depth_load;
    uint64_t depth_store;
    double depth_clear;
    uint64_t imageblock_sample_len;
    uint64_t tg_mem_len;
    uint64_t tile_w;
    uint64_t tile_h;
    uint64_t default_sample_count;
    uint64_t rt_w;
    uint64_t rt_h;
    BmDecodedOp *dops;
    size_t op_count;
    size_t total_allocs;
} BmRenderPassPlan;

static void bm_free_render_pass(BmRenderPassPlan *plan, bool can_release) {
    free(plan->dops);
    plan->dops = NULL;
    plan->op_count = 0;
    bm_obj_pool_drain(&plan->retained, can_release);
}

static bool bm_add_alloc_count(size_t *total, size_t delta) {
    if (delta > SIZE_MAX - *total) {
        bm_set_err("render pass allocation count overflow");
        return false;
    }
    *total += delta;
    return true;
}

static bool bm_prepare_render_pass(
    id<MTLDevice> dev,
    const uint64_t *color_cfg,
    size_t color_cfg_len,
    const float *color_clear,
    size_t color_clear_len,
    const uint64_t *depth_cfg,
    size_t depth_cfg_len,
    double depth_clear,
    const uint64_t *pass_cfg,
    size_t pass_cfg_len,
    const uint64_t *ops,
    size_t ops_len,
    BmRenderPassPlan *plan
) {
    if ((color_cfg_len % 4u) != 0 || color_clear_len != color_cfg_len) {
        bm_set_err("render pass color_cfg/color_clear lengths invalid (%zu, %zu)", color_cfg_len, color_clear_len);
        return false;
    }
    size_t color_count = color_cfg_len / 4u;
    if (color_count > 8u) {
        bm_set_err("render pass color_count %zu exceeds limit 8", color_count);
        return false;
    }
    if (color_cfg_len > 0 && (color_cfg == NULL || color_clear == NULL)) {
        bm_set_err("render pass color_cfg/color_clear pointer is NULL");
        return false;
    }
    if (depth_cfg_len != 3u || depth_cfg == NULL) {
        bm_set_err("render pass depth_cfg must have length 3");
        return false;
    }
    if (pass_cfg_len != 7u || pass_cfg == NULL) {
        bm_set_err("render pass pass_cfg must have length 7");
        return false;
    }
    if ((ops_len % BM_ROP_STRIDE) != 0) {
        bm_set_err("render pass ops length %zu is not a multiple of %u", ops_len, BM_ROP_STRIDE);
        return false;
    }
    size_t op_count = ops_len / BM_ROP_STRIDE;
    if (op_count > BM_ROP_MAX_OPS) {
        bm_set_err("render pass op_count %zu exceeds limit %u", op_count, BM_ROP_MAX_OPS);
        return false;
    }
    if (op_count > 0 && ops == NULL) {
        bm_set_err("render pass ops pointer is NULL with non-zero op_count %zu", op_count);
        return false;
    }

    plan->color_count = color_count;
    bool has_any_att = false;
    uint64_t common_samples = 0;
    uint64_t min_w = UINT64_MAX;
    uint64_t min_h = UINT64_MAX;

    for (size_t i = 0; i < color_count; i++) {
        uint64_t tex_h = color_cfg[i * 4u + 0u];
        uint64_t res_h = color_cfg[i * 4u + 1u];
        uint64_t load = color_cfg[i * 4u + 2u];
        uint64_t store = color_cfg[i * 4u + 3u];
        if (tex_h == 0) {
            if (res_h != 0) {
                bm_set_err("color attachment[%zu] has resolve texture without color texture", i);
                return false;
            }
            continue;
        }
        if (load > 2u) {
            bm_set_err("color attachment[%zu] invalid load_action %llu", i, (unsigned long long)load);
            return false;
        }
        if (store > 3u) {
            bm_set_err("color attachment[%zu] invalid store_action %llu", i, (unsigned long long)store);
            return false;
        }
        id<MTLTexture> tex = bm_pool_get_handle(&plan->retained, tex_h, BM_KIND_TEXTURE, NULL);
        if (tex == nil) return false;
        if (tex.device != dev) {
            bm_set_err("color attachment[%zu] texture belongs to a different Metal device", i);
            return false;
        }
        if ((tex.usage & MTLTextureUsageRenderTarget) == 0) {
            bm_set_err("color attachment[%zu] texture lacks MTLTextureUsageRenderTarget", i);
            return false;
        }
        if (bm_is_depth_stencil_format((uint64_t)tex.pixelFormat)) {
            bm_set_err("color attachment[%zu] cannot use depth/stencil pixel format", i);
            return false;
        }
        if (tex.storageMode == MTLStorageModeMemoryless) {
            if (load == MTLLoadActionLoad) {
                bm_set_err("memoryless color attachment[%zu] cannot use LoadAction::Load", i);
                return false;
            }
            if (store == MTLStoreActionStore || store == MTLStoreActionStoreAndMultisampleResolve) {
                bm_set_err("memoryless color attachment[%zu] cannot use Store or StoreAndMultisampleResolve", i);
                return false;
            }
        }
        uint64_t sc = (uint64_t)tex.sampleCount;
        if (!has_any_att) {
            common_samples = sc;
        } else if (sc != common_samples) {
            bm_set_err("color attachment[%zu] sampleCount %llu does not match prior attachments (%llu)", i, (unsigned long long)sc, (unsigned long long)common_samples);
            return false;
        }
        has_any_att = true;
        if ((uint64_t)tex.width < min_w) min_w = (uint64_t)tex.width;
        if ((uint64_t)tex.height < min_h) min_h = (uint64_t)tex.height;
        if (!bm_add_alloc_count(&plan->total_allocs, bm_count_allocations(tex, BM_KIND_TEXTURE))) return false;

        id<MTLTexture> rtex = nil;
        if (res_h != 0) {
            if (sc <= 1) {
                bm_set_err("color attachment[%zu] resolve texture requires multisample color texture", i);
                return false;
            }
            if (store != MTLStoreActionMultisampleResolve && store != MTLStoreActionStoreAndMultisampleResolve) {
                bm_set_err("color attachment[%zu] resolve texture requires MultisampleResolve store action", i);
                return false;
            }
            rtex = bm_pool_get_handle(&plan->retained, res_h, BM_KIND_TEXTURE, NULL);
            if (rtex == nil) return false;
            if (rtex.device != dev) {
                bm_set_err("color attachment[%zu] resolve texture belongs to a different Metal device", i);
                return false;
            }
            if (rtex.sampleCount != 1) {
                bm_set_err("color attachment[%zu] resolve texture must have sampleCount == 1", i);
                return false;
            }
            if (rtex.storageMode == MTLStorageModeMemoryless) {
                bm_set_err("color attachment[%zu] resolve texture cannot be memoryless", i);
                return false;
            }
            if (rtex.width != tex.width || rtex.height != tex.height || rtex.pixelFormat != tex.pixelFormat) {
                bm_set_err("color attachment[%zu] resolve texture dimensions or pixel format mismatch", i);
                return false;
            }
            if (!bm_add_alloc_count(&plan->total_allocs, bm_count_allocations(rtex, BM_KIND_TEXTURE))) return false;
        } else if (store == MTLStoreActionMultisampleResolve || store == MTLStoreActionStoreAndMultisampleResolve) {
            bm_set_err("color attachment[%zu] MultisampleResolve requires a resolve texture", i);
            return false;
        }

        plan->color_tex[i] = tex;
        plan->color_resolve[i] = rtex;
        plan->color_load[i] = load;
        plan->color_store[i] = store;
        plan->color_clear[i][0] = (double)color_clear[i * 4u + 0u];
        plan->color_clear[i][1] = (double)color_clear[i * 4u + 1u];
        plan->color_clear[i][2] = (double)color_clear[i * 4u + 2u];
        plan->color_clear[i][3] = (double)color_clear[i * 4u + 3u];
    }

    uint64_t dtex_h = depth_cfg[0];
    uint64_t dload = depth_cfg[1];
    uint64_t dstore = depth_cfg[2];
    if (dtex_h != 0) {
        if (dload > 2u) {
            bm_set_err("depth attachment invalid load_action %llu", (unsigned long long)dload);
            return false;
        }
        if (dstore > 1u) {
            bm_set_err("depth attachment invalid store_action %llu (expected 0=DontCare or 1=Store)", (unsigned long long)dstore);
            return false;
        }
        id<MTLTexture> dtex = bm_pool_get_handle(&plan->retained, dtex_h, BM_KIND_TEXTURE, NULL);
        if (dtex == nil) return false;
        if (dtex.device != dev) {
            bm_set_err("depth attachment texture belongs to a different Metal device");
            return false;
        }
        if ((dtex.usage & MTLTextureUsageRenderTarget) == 0) {
            bm_set_err("depth attachment texture lacks MTLTextureUsageRenderTarget");
            return false;
        }
        if (!bm_is_depth_format((uint64_t)dtex.pixelFormat)) {
            bm_set_err("depth attachment requires a depth pixel format (250, 252, or 260)");
            return false;
        }
        if (dtex.storageMode == MTLStorageModeMemoryless) {
            if (dload == MTLLoadActionLoad) {
                bm_set_err("memoryless depth attachment cannot use LoadAction::Load");
                return false;
            }
            if (dstore == MTLStoreActionStore) {
                bm_set_err("memoryless depth attachment cannot use StoreAction::Store");
                return false;
            }
        }
        uint64_t sc = (uint64_t)dtex.sampleCount;
        if (has_any_att && sc != common_samples) {
            bm_set_err("depth attachment sampleCount %llu does not match color attachments (%llu)", (unsigned long long)sc, (unsigned long long)common_samples);
            return false;
        }
        has_any_att = true;
        if ((uint64_t)dtex.width < min_w) min_w = (uint64_t)dtex.width;
        if ((uint64_t)dtex.height < min_h) min_h = (uint64_t)dtex.height;
        if (!bm_add_alloc_count(&plan->total_allocs, bm_count_allocations(dtex, BM_KIND_TEXTURE))) return false;
        plan->depth_tex = dtex;
        plan->depth_load = dload;
        plan->depth_store = dstore;
        plan->depth_clear = depth_clear;
    }

    plan->imageblock_sample_len = pass_cfg[0];
    plan->tg_mem_len = pass_cfg[1];
    plan->tile_w = pass_cfg[2];
    plan->tile_h = pass_cfg[3];
    plan->default_sample_count = pass_cfg[4];
    plan->rt_w = pass_cfg[5];
    plan->rt_h = pass_cfg[6];

    if ((plan->tile_w == 0) != (plan->tile_h == 0)) {
        bm_set_err("render pass tile_w and tile_h must both be zero or both be non-zero");
        return false;
    }
    if (plan->tile_w > 1024 || plan->tile_h > 1024) {
        bm_set_err("render pass tile size %llux%llu exceeds limit 1024", (unsigned long long)plan->tile_w, (unsigned long long)plan->tile_h);
        return false;
    }
    uint64_t max_tg = (uint64_t)dev.maxThreadgroupMemoryLength;
    if ((plan->tg_mem_len % 16u) != 0 || plan->tg_mem_len > max_tg) {
        bm_set_err("render pass tg_mem_len %llu must be a multiple of 16 and <= %llu", (unsigned long long)plan->tg_mem_len, (unsigned long long)max_tg);
        return false;
    }
    if (plan->imageblock_sample_len > 65536u) {
        bm_set_err("render pass imageblock_sample_len %llu exceeds limit 65536", (unsigned long long)plan->imageblock_sample_len);
        return false;
    }
    if (plan->rt_w > 16384u || plan->rt_h > 16384u) {
        bm_set_err("render pass renderTargetWidth/Height exceeds limit 16384");
        return false;
    }
    if (!has_any_att) {
        if (plan->rt_w == 0 || plan->rt_h == 0 || plan->default_sample_count == 0) {
            bm_set_err("attachmentless render pass requires rt_w > 0, rt_h > 0, and default_sample_count > 0");
            return false;
        }
        if (!bm_is_valid_sample_count(dev, plan->default_sample_count)) return false;
    } else {
        if (plan->default_sample_count != 0 && !bm_is_valid_sample_count(dev, plan->default_sample_count)) return false;
        if (plan->rt_w > 0 && plan->rt_w > min_w) {
            bm_set_err("render pass rt_w %llu exceeds minimum attachment width %llu", (unsigned long long)plan->rt_w, (unsigned long long)min_w);
            return false;
        }
        if (plan->rt_h > 0 && plan->rt_h > min_h) {
            bm_set_err("render pass rt_h %llu exceeds minimum attachment height %llu", (unsigned long long)plan->rt_h, (unsigned long long)min_h);
            return false;
        }
    }

    if (op_count > 0) {
        plan->dops = (BmDecodedOp *)calloc(op_count, sizeof(BmDecodedOp));
        if (plan->dops == NULL) {
            bm_set_err("out of memory allocating decoded render ops");
            return false;
        }
        plan->op_count = op_count;
    }

    id<MTLRenderPipelineState> cur_pso = nil;
    BmKind cur_pso_kind = BM_KIND_NONE;
    uint8_t cur_pso_flags = 0;
    uint64_t required_tile_tg = 0;
    MTLSize max_tg_dims = dev.maxThreadsPerThreadgroup;

    for (size_t i = 0; i < op_count; i++) {
        const uint64_t *raw = ops + (i * BM_ROP_STRIDE);
        uint64_t opcode = raw[0];
        BmDecodedOp *dop = &plan->dops[i];
        dop->opcode = opcode;
        for (size_t k = 0; k < 9u; k++) {
            dop->a[k] = raw[k + 1u];
        }
        switch (opcode) {
            case 1: { // SetPipeline(pso_h)
                BmKind pkind = BM_KIND_NONE;
                uint8_t pflags = 0;
                id p = bm_pool_get_render_pso(&plan->retained, dop->a[0], &pkind, &pflags);
                if (p == nil) return false;
                if (((id<MTLRenderPipelineState>)p).device != dev) {
                    bm_set_err("render op[%zu] SetPipeline pipeline belongs to a different Metal device", i);
                    return false;
                }
                dop->obj = p;
                dop->obj_kind = pkind;
                cur_pso = (id<MTLRenderPipelineState>)p;
                cur_pso_kind = pkind;
                cur_pso_flags = pflags;
                break;
            }
            case 2: { // SetDepthStencil(dss_h)
                id<MTLDepthStencilState> dss = bm_pool_get_handle(&plan->retained, dop->a[0], BM_KIND_DEPTH_STATE, NULL);
                if (dss == nil) return false;
                if (dss.device != dev) {
                    bm_set_err("render op[%zu] SetDepthStencil state belongs to a different Metal device", i);
                    return false;
                }
                dop->obj = dss;
                dop->obj_kind = BM_KIND_DEPTH_STATE;
                break;
            }
            case 3: { // SetCullWinding(cull_mode, winding)
                if (dop->a[0] > 2u || dop->a[1] > 1u) {
                    bm_set_err("render op[%zu] SetCullWinding invalid cull=%llu winding=%llu", i, (unsigned long long)dop->a[0], (unsigned long long)dop->a[1]);
                    return false;
                }
                break;
            }
            case 4: { // SetBuffer(stage_mask, slot, buf_h, offset)
                uint64_t sm = dop->a[0];
                uint64_t slot = dop->a[1];
                uint64_t off = dop->a[3];
                if (sm == 0 || (sm & ~0x1FULL) != 0) {
                    bm_set_err("render op[%zu] SetBuffer invalid stage_mask 0x%llx", i, (unsigned long long)sm);
                    return false;
                }
                if (slot >= 31u) {
                    bm_set_err("render op[%zu] SetBuffer slot %llu exceeds limit (0..30)", i, (unsigned long long)slot);
                    return false;
                }
                id<MTLBuffer> b = bm_pool_get_handle(&plan->retained, dop->a[2], BM_KIND_BUFFER, NULL);
                if (b == nil) return false;
                if (b.device != dev) {
                    bm_set_err("render op[%zu] SetBuffer buffer belongs to a different Metal device", i);
                    return false;
                }
                if (b.storageMode == MTLStorageModeMemoryless) {
                    bm_set_err("render op[%zu] SetBuffer cannot bind memoryless buffer", i);
                    return false;
                }
                if (off >= (uint64_t)b.length) {
                    bm_set_err("render op[%zu] SetBuffer offset %llu out of bounds for buffer length %lu", i, (unsigned long long)off, (unsigned long)b.length);
                    return false;
                }
                if (off > UINT64_MAX - (uint64_t)b.gpuAddress) {
                    bm_set_err("render op[%zu] SetBuffer gpuAddress + offset overflow", i);
                    return false;
                }
                dop->obj = b;
                dop->obj_kind = BM_KIND_BUFFER;
                if (!bm_add_alloc_count(&plan->total_allocs, bm_count_allocations(b, BM_KIND_BUFFER))) return false;
                break;
            }
            case 5: { // SetTexture(stage_mask, slot, tex_h)
                uint64_t sm = dop->a[0];
                uint64_t slot = dop->a[1];
                if (sm == 0 || (sm & ~0x1FULL) != 0) {
                    bm_set_err("render op[%zu] SetTexture invalid stage_mask 0x%llx", i, (unsigned long long)sm);
                    return false;
                }
                if (slot >= 128u) {
                    bm_set_err("render op[%zu] SetTexture slot %llu exceeds limit (0..127)", i, (unsigned long long)slot);
                    return false;
                }
                id<MTLTexture> t = bm_pool_get_handle(&plan->retained, dop->a[2], BM_KIND_TEXTURE, NULL);
                if (t == nil) return false;
                if (t.device != dev) {
                    bm_set_err("render op[%zu] SetTexture texture belongs to a different Metal device", i);
                    return false;
                }
                if (t.storageMode == MTLStorageModeMemoryless) {
                    bm_set_err("render op[%zu] SetTexture cannot bind memoryless texture", i);
                    return false;
                }
                MTLTextureUsage u = t.usage;
                if (u != MTLTextureUsageUnknown &&
                    (u & (MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageShaderAtomic)) == 0) {
                    bm_set_err("render op[%zu] SetTexture texture lacks shader access usage", i);
                    return false;
                }
                dop->obj = t;
                dop->obj_kind = BM_KIND_TEXTURE;
                if (!bm_add_alloc_count(&plan->total_allocs, bm_count_allocations(t, BM_KIND_TEXTURE))) return false;
                break;
            }
            case 6: { // Draw(prim_type, vstart, vcount, inst_count, base_inst)
                if (cur_pso_kind != BM_KIND_RENDER_PSO) {
                    bm_set_err("render op[%zu] Draw requires an active vertex/fragment RenderPipeline", i);
                    return false;
                }
                if (dop->a[0] > 4u) {
                    bm_set_err("render op[%zu] Draw invalid primitive_type %llu", i, (unsigned long long)dop->a[0]);
                    return false;
                }
                if (dop->a[1] > (uint64_t)UINT32_MAX ||
                    dop->a[2] == 0 || dop->a[2] > (uint64_t)UINT32_MAX ||
                    dop->a[3] == 0 || dop->a[3] > (uint64_t)UINT32_MAX ||
                    dop->a[4] > (uint64_t)UINT32_MAX) {
                    bm_set_err("render op[%zu] Draw vertex/instance counts out of range", i);
                    return false;
                }
                break;
            }
            case 7: { // DrawIndexed(prim_type, icount, idx_type, idx_buf_h, idx_off, inst_count, base_vert_i64, base_inst)
                if (cur_pso_kind != BM_KIND_RENDER_PSO) {
                    bm_set_err("render op[%zu] DrawIndexed requires an active vertex/fragment RenderPipeline", i);
                    return false;
                }
                if (dop->a[0] > 4u) {
                    bm_set_err("render op[%zu] DrawIndexed invalid primitive_type %llu", i, (unsigned long long)dop->a[0]);
                    return false;
                }
                uint64_t icount = dop->a[1];
                uint64_t idx_type = dop->a[2];
                uint64_t idx_off = dop->a[4];
                if (icount == 0 || icount > (uint64_t)UINT32_MAX) {
                    bm_set_err("render op[%zu] DrawIndexed index_count %llu out of range", i, (unsigned long long)icount);
                    return false;
                }
                if (idx_type > 1u) {
                    bm_set_err("render op[%zu] DrawIndexed invalid index_type %llu", i, (unsigned long long)idx_type);
                    return false;
                }
                uint64_t idx_bytes = (idx_type == 0) ? 2u : 4u;
                id<MTLBuffer> ib = bm_pool_get_handle(&plan->retained, dop->a[3], BM_KIND_BUFFER, NULL);
                if (ib == nil) return false;
                if (ib.device != dev) {
                    bm_set_err("render op[%zu] DrawIndexed index buffer belongs to a different Metal device", i);
                    return false;
                }
                if (ib.storageMode == MTLStorageModeMemoryless) {
                    bm_set_err("render op[%zu] DrawIndexed cannot use memoryless index buffer", i);
                    return false;
                }
                if ((idx_off % idx_bytes) != 0) {
                    bm_set_err("render op[%zu] DrawIndexed index_offset %llu must be aligned to %llu bytes", i, (unsigned long long)idx_off, (unsigned long long)idx_bytes);
                    return false;
                }
                uint64_t ib_len = (uint64_t)ib.length;
                if (idx_off > ib_len || icount > (ib_len - idx_off) / idx_bytes) {
                    bm_set_err(
                        "render op[%zu] DrawIndexed out of bounds: off=%llu icount=%llu idx_bytes=%llu buf_len=%llu",
                        i,
                        (unsigned long long)idx_off,
                        (unsigned long long)icount,
                        (unsigned long long)idx_bytes,
                        (unsigned long long)ib_len
                    );
                    return false;
                }
                if (idx_off > UINT64_MAX - (uint64_t)ib.gpuAddress) {
                    bm_set_err("render op[%zu] DrawIndexed index buffer gpuAddress + offset overflow", i);
                    return false;
                }
                if (dop->a[5] == 0 || dop->a[5] > (uint64_t)UINT32_MAX || dop->a[7] > (uint64_t)UINT32_MAX) {
                    bm_set_err("render op[%zu] DrawIndexed instance_count/base_instance out of range", i);
                    return false;
                }
                int64_t bv = 0;
                memcpy(&bv, &dop->a[6], sizeof(bv));
                if (bv < (int64_t)INT32_MIN || bv > (int64_t)INT32_MAX) {
                    bm_set_err("render op[%zu] DrawIndexed base_vertex %lld out of int32 range", i, (long long)bv);
                    return false;
                }
                dop->base_vertex = bv;
                dop->obj = ib;
                dop->obj_kind = BM_KIND_BUFFER;
                if (!bm_add_alloc_count(&plan->total_allocs, bm_count_allocations(ib, BM_KIND_BUFFER))) return false;
                break;
            }
            case 8: { // DrawMesh(gx, gy, gz, ox, oy, oz, mx, my, mz)
                if (cur_pso_kind != BM_KIND_MESH_PSO || cur_pso == nil) {
                    bm_set_err("render op[%zu] DrawMesh requires an active MeshPipeline", i);
                    return false;
                }
                for (size_t k = 0; k < 9u; k++) {
                    if (dop->a[k] > (uint64_t)UINT32_MAX) {
                        bm_set_err("render op[%zu] DrawMesh dimension exceeds UINT32_MAX", i);
                        return false;
                    }
                }
                uint64_t gx = dop->a[0], gy = dop->a[1], gz = dop->a[2];
                uint64_t ox = dop->a[3], oy = dop->a[4], oz = dop->a[5];
                uint64_t mx = dop->a[6], my = dop->a[7], mz = dop->a[8];
                if (gx == 0 || gy == 0 || gz == 0) {
                    bm_set_err("render op[%zu] DrawMesh grid dimensions must be > 0", i);
                    return false;
                }
                uint64_t max_mesh_grid = (uint64_t)cur_pso.maxTotalThreadgroupsPerMeshGrid;
                if (max_mesh_grid > 0 && (gx > max_mesh_grid || gy > max_mesh_grid / gx || gz > max_mesh_grid / (gx * gy))) {
                    bm_set_err("render op[%zu] DrawMesh grid (%llu,%llu,%llu) exceeds maxTotalThreadgroupsPerMeshGrid (%llu)", i, (unsigned long long)gx, (unsigned long long)gy, (unsigned long long)gz, (unsigned long long)max_mesh_grid);
                    return false;
                }
                if (cur_pso_flags != 0) {
                    if (ox == 0 || oy == 0 || oz == 0) {
                        bm_set_err("render op[%zu] DrawMesh object threadgroup dimensions must be > 0", i);
                        return false;
                    }
                    if (ox > (uint64_t)max_tg_dims.width || oy > (uint64_t)max_tg_dims.height || oz > (uint64_t)max_tg_dims.depth) {
                        bm_set_err("render op[%zu] DrawMesh object threadgroup (%llu,%llu,%llu) exceeds device maxThreadsPerThreadgroup", i, (unsigned long long)ox, (unsigned long long)oy, (unsigned long long)oz);
                        return false;
                    }
                    uint64_t max_obj = (uint64_t)cur_pso.maxTotalThreadsPerObjectThreadgroup;
                    if (max_obj > 0 && (ox > max_obj || oy > max_obj / ox || oz > max_obj / (ox * oy))) {
                        bm_set_err("render op[%zu] DrawMesh object threadgroup (%llu,%llu,%llu) exceeds maxTotalThreadsPerObjectThreadgroup (%llu)", i, (unsigned long long)ox, (unsigned long long)oy, (unsigned long long)oz, (unsigned long long)max_obj);
                        return false;
                    }
                }
                if (mx == 0 || my == 0 || mz == 0) {
                    bm_set_err("render op[%zu] DrawMesh mesh threadgroup dimensions must be > 0", i);
                    return false;
                }
                if (mx > (uint64_t)max_tg_dims.width || my > (uint64_t)max_tg_dims.height || mz > (uint64_t)max_tg_dims.depth) {
                    bm_set_err("render op[%zu] DrawMesh mesh threadgroup (%llu,%llu,%llu) exceeds device maxThreadsPerThreadgroup", i, (unsigned long long)mx, (unsigned long long)my, (unsigned long long)mz);
                    return false;
                }
                uint64_t max_mesh = (uint64_t)cur_pso.maxTotalThreadsPerMeshThreadgroup;
                if (max_mesh > 0 && (mx > max_mesh || my > max_mesh / mx || mz > max_mesh / (mx * my))) {
                    bm_set_err("render op[%zu] DrawMesh mesh threadgroup (%llu,%llu,%llu) exceeds maxTotalThreadsPerMeshThreadgroup (%llu)", i, (unsigned long long)mx, (unsigned long long)my, (unsigned long long)mz, (unsigned long long)max_mesh);
                    return false;
                }
                break;
            }
            case 9: { // DispatchTile(tw, th)
                if (cur_pso_kind != BM_KIND_TILE_PSO || cur_pso == nil) {
                    bm_set_err("render op[%zu] DispatchTile requires an active TilePipeline", i);
                    return false;
                }
                uint64_t tw = dop->a[0], th = dop->a[1];
                if (tw == 0 || th == 0 || tw > 1024u || th > 1024u) {
                    bm_set_err("render op[%zu] DispatchTile size (%llu,%llu) out of valid range (1..=1024)", i, (unsigned long long)tw, (unsigned long long)th);
                    return false;
                }
                uint64_t max_tile = (uint64_t)cur_pso.maxTotalThreadsPerThreadgroup;
                if (max_tile > 0 && tw * th > max_tile) {
                    bm_set_err("render op[%zu] DispatchTile size (%llu*%llu) exceeds maxTotalThreadsPerThreadgroup (%llu)", i, (unsigned long long)tw, (unsigned long long)th, (unsigned long long)max_tile);
                    return false;
                }
                break;
            }
            case 10: { // ExecuteIcb(icb_h, start, count)
                uint8_t inherit_pso = 0;
                uint64_t icb_cmd_types = 0;
                id<MTLIndirectCommandBuffer> icb = bm_pool_get_handle_fmt(&plan->retained, dop->a[0], BM_KIND_ICB, &inherit_pso, &icb_cmd_types);
                if (icb == nil) return false;
                if (icb.device != dev) {
                    bm_set_err("render op[%zu] ExecuteIcb ICB belongs to a different Metal device", i);
                    return false;
                }
                const uint64_t compute_mask = (uint64_t)(
                    MTLIndirectCommandTypeConcurrentDispatch |
                    MTLIndirectCommandTypeConcurrentDispatchThreads
                );
                if ((icb_cmd_types & compute_mask) != 0) {
                    bm_set_err("render op[%zu] ExecuteIcb cannot execute a compute indirect command buffer", i);
                    return false;
                }
                if (inherit_pso != 0) {
                    if (cur_pso_kind == BM_KIND_NONE || cur_pso == nil) {
                        bm_set_err("render op[%zu] ExecuteIcb with inherit_pipeline_state requires an active pipeline", i);
                        return false;
                    }
                    if (cur_pso_kind == BM_KIND_TILE_PSO) {
                        bm_set_err("render op[%zu] ExecuteIcb cannot inherit a tile pipeline", i);
                        return false;
                    }
                    if (!cur_pso.supportIndirectCommandBuffers) {
                        bm_set_err("render op[%zu] ExecuteIcb active pipeline does not enable supportIndirectCommandBuffers", i);
                        return false;
                    }
                    const uint64_t draw_mask = (uint64_t)(MTLIndirectCommandTypeDraw | MTLIndirectCommandTypeDrawIndexed);
                    const uint64_t mesh_mask = (uint64_t)(MTLIndirectCommandTypeDrawMeshThreadgroups | MTLIndirectCommandTypeDrawMeshThreads);
                    if ((icb_cmd_types & draw_mask) != 0 && cur_pso_kind != BM_KIND_RENDER_PSO) {
                        bm_set_err("render op[%zu] ExecuteIcb draw command types require an active RenderPipeline", i);
                        return false;
                    }
                    if ((icb_cmd_types & mesh_mask) != 0 && cur_pso_kind != BM_KIND_MESH_PSO) {
                        bm_set_err("render op[%zu] ExecuteIcb mesh command types require an active MeshPipeline", i);
                        return false;
                    }
                }
                uint64_t sz = (uint64_t)icb.size;
                if (dop->a[1] > sz || dop->a[2] > sz - dop->a[1]) {
                    bm_set_err(
                        "render op[%zu] ExecuteIcb range (%llu..+%llu) out of bounds for size %llu",
                        i,
                        (unsigned long long)dop->a[1],
                        (unsigned long long)dop->a[2],
                        (unsigned long long)sz
                    );
                    return false;
                }
                dop->obj = icb;
                dop->obj_kind = BM_KIND_ICB;
                if (!bm_add_alloc_count(&plan->total_allocs, bm_count_allocations(icb, BM_KIND_ICB))) return false;
                break;
            }
            case 11: { // UseResource(h, usage, stage_mask)
                uint64_t u = dop->a[1];
                uint64_t sm = dop->a[2];
                if (u == 0 || (u & ~3ULL) != 0) {
                    bm_set_err("render op[%zu] UseResource invalid usage 0x%llx", i, (unsigned long long)u);
                    return false;
                }
                if (sm == 0 || (sm & ~0x1FULL) != 0) {
                    bm_set_err("render op[%zu] UseResource invalid stage_mask 0x%llx", i, (unsigned long long)sm);
                    return false;
                }
                BmKind rkind = BM_KIND_NONE;
                uint8_t rflags = 0;
                uint8_t rflags2 = 0;
                id r = bm_pool_get_resource_ex(&plan->retained, dop->a[0], &rkind, &rflags, &rflags2);
                if (r == nil) return false;
                if ((u & (uint64_t)MTLResourceUsageWrite) != 0 && bm_resource_is_readonly(rkind, rflags, rflags2)) {
                    bm_set_err("render op[%zu] UseResource cannot request write usage on a read-only %s", i, bm_kind_name((uint8_t)rkind));
                    return false;
                }
                id<MTLDevice> rdev = nil;
                bool rmemless = false;
                if (!bm_resource_device_and_memoryless(r, rkind, &rdev, &rmemless)) return false;
                if (rdev != dev) {
                    bm_set_err("render op[%zu] UseResource handle belongs to a different Metal device", i);
                    return false;
                }
                if (rmemless) {
                    bm_set_err("render op[%zu] UseResource cannot reference a memoryless resource", i);
                    return false;
                }
                dop->obj = r;
                dop->obj_kind = rkind;
                if (!bm_add_alloc_count(&plan->total_allocs, bm_count_allocations(r, rkind))) return false;
                break;
            }
            case 12: { // SetTileTgMem(length, offset, slot)
                uint64_t length = dop->a[0];
                uint64_t offset = dop->a[1];
                uint64_t slot = dop->a[2];
                if (slot >= 31u) {
                    bm_set_err("render op[%zu] SetTileTgMem slot %llu exceeds limit (0..30)", i, (unsigned long long)slot);
                    return false;
                }
                if ((length % 16u) != 0 || (offset % 16u) != 0) {
                    bm_set_err("render op[%zu] SetTileTgMem length and offset must be multiples of 16", i);
                    return false;
                }
                if (offset > UINT64_MAX - length || offset + length > max_tg) {
                    bm_set_err("render op[%zu] SetTileTgMem offset+length exceeds device maxThreadgroupMemoryLength", i);
                    return false;
                }
                uint64_t end = offset + length;
                if (plan->tg_mem_len > 0 && end > plan->tg_mem_len) {
                    bm_set_err("render op[%zu] SetTileTgMem offset+length (%llu) exceeds pass tg_mem_len (%llu)", i, (unsigned long long)end, (unsigned long long)plan->tg_mem_len);
                    return false;
                }
                if (end > required_tile_tg) {
                    required_tile_tg = end;
                }
                break;
            }
            default:
                bm_set_err("render op[%zu] unknown opcode %llu", i, (unsigned long long)opcode);
                return false;
        }
    }

    if (plan->tg_mem_len == 0 && required_tile_tg > 0) {
        plan->tg_mem_len = required_tile_tg;
    }
    return true;
}

int32_t bm_queue_submit_render_pass(
    uint64_t q_h,
    const uint64_t *color_cfg,
    size_t color_cfg_len,
    const float *color_clear,
    size_t color_clear_len,
    const uint64_t *depth_cfg,
    size_t depth_cfg_len,
    double depth_clear,
    const uint64_t *pass_cfg,
    size_t pass_cfg_len,
    const uint64_t *ops,
    size_t ops_len,
    uint64_t *out_gpu_ns,
    size_t out_gpu_ns_len
) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLCommandQueue> q = nil;
    MTLRenderPassDescriptor *rpd = nil;
    id<MTLCommandBuffer> cb = nil;
    id<MTLRenderCommandEncoder> enc = nil;
    bool ended = false;
    bool committed = false;
    bool completed = false;
    BmRenderPassPlan plan;
    memset(&plan, 0, sizeof(plan));
    if (out_gpu_ns != NULL && out_gpu_ns_len >= 1u) {
        *out_gpu_ns = 0;
    }
    @try {
        bm_clear_err();
        g_last_gpu_ns = 0;
        q = bm_get_handle(q_h, BM_KIND_QUEUE, NULL, NULL);
        if (q == nil) goto done;
        id<MTLDevice> dev = q.device;
        if (dev == nil) {
            bm_set_err("command queue has no associated Metal device");
            goto done;
        }
        if (!bm_prepare_render_pass(
                dev, color_cfg, color_cfg_len, color_clear, color_clear_len,
                depth_cfg, depth_cfg_len, depth_clear, pass_cfg, pass_cfg_len,
                ops, ops_len, &plan)) {
            goto done;
        }
        rpd = [[MTLRenderPassDescriptor alloc] init];
        if (rpd == nil) {
            bm_set_err("MTLRenderPassDescriptor alloc/init returned nil");
            goto done;
        }
        for (size_t i = 0; i < plan.color_count; i++) {
            if (plan.color_tex[i] != nil) {
                MTLRenderPassColorAttachmentDescriptor *ca = rpd.colorAttachments[i];
                ca.texture = plan.color_tex[i];
                ca.resolveTexture = plan.color_resolve[i];
                ca.loadAction = (MTLLoadAction)plan.color_load[i];
                ca.storeAction = (MTLStoreAction)plan.color_store[i];
                ca.clearColor = MTLClearColorMake(
                    plan.color_clear[i][0], plan.color_clear[i][1],
                    plan.color_clear[i][2], plan.color_clear[i][3]
                );
            }
        }
        if (plan.depth_tex != nil) {
            rpd.depthAttachment.texture = plan.depth_tex;
            rpd.depthAttachment.loadAction = (MTLLoadAction)plan.depth_load;
            rpd.depthAttachment.storeAction = (MTLStoreAction)plan.depth_store;
            rpd.depthAttachment.clearDepth = plan.depth_clear;
        }
        if (plan.imageblock_sample_len > 0) rpd.imageblockSampleLength = (NSUInteger)plan.imageblock_sample_len;
        if (plan.tg_mem_len > 0) rpd.threadgroupMemoryLength = (NSUInteger)plan.tg_mem_len;
        if (plan.tile_w > 0) {
            rpd.tileWidth = (NSUInteger)plan.tile_w;
            rpd.tileHeight = (NSUInteger)plan.tile_h;
        }
        if (plan.default_sample_count > 0) rpd.defaultRasterSampleCount = (NSUInteger)plan.default_sample_count;
        if (plan.rt_w > 0) rpd.renderTargetWidth = (NSUInteger)plan.rt_w;
        if (plan.rt_h > 0) rpd.renderTargetHeight = (NSUInteger)plan.rt_h;

        id<MTLCommandBuffer> cb_raw = [q commandBuffer];
        if (cb_raw == nil) {
            bm_set_err("commandBuffer returned nil");
            goto done;
        }
        cb = [cb_raw retain];
        enc = [cb renderCommandEncoderWithDescriptor:rpd];
        if (enc == nil) {
            bm_set_err("renderCommandEncoderWithDescriptor returned nil");
            goto done;
        }
        for (size_t i = 0; i < plan.op_count; i++) {
            const BmDecodedOp *dop = &plan.dops[i];
            switch (dop->opcode) {
                case 1:
                    [enc setRenderPipelineState:(id<MTLRenderPipelineState>)dop->obj];
                    break;
                case 2:
                    [enc setDepthStencilState:(id<MTLDepthStencilState>)dop->obj];
                    break;
                case 3:
                    [enc setCullMode:(MTLCullMode)dop->a[0]];
                    [enc setFrontFacingWinding:(MTLWinding)dop->a[1]];
                    break;
                case 4: {
                    uint64_t sm = dop->a[0];
                    NSUInteger slot = (NSUInteger)dop->a[1];
                    NSUInteger off = (NSUInteger)dop->a[3];
                    id<MTLBuffer> b = (id<MTLBuffer>)dop->obj;
                    if (sm & 1ULL) [enc setVertexBuffer:b offset:off atIndex:slot];
                    if (sm & 2ULL) [enc setFragmentBuffer:b offset:off atIndex:slot];
                    if (sm & 4ULL) [enc setTileBuffer:b offset:off atIndex:slot];
                    if (sm & 8ULL) [enc setObjectBuffer:b offset:off atIndex:slot];
                    if (sm & 16ULL) [enc setMeshBuffer:b offset:off atIndex:slot];
                    break;
                }
                case 5: {
                    uint64_t sm = dop->a[0];
                    NSUInteger slot = (NSUInteger)dop->a[1];
                    id<MTLTexture> t = (id<MTLTexture>)dop->obj;
                    if (sm & 1ULL) [enc setVertexTexture:t atIndex:slot];
                    if (sm & 2ULL) [enc setFragmentTexture:t atIndex:slot];
                    if (sm & 4ULL) [enc setTileTexture:t atIndex:slot];
                    if (sm & 8ULL) [enc setObjectTexture:t atIndex:slot];
                    if (sm & 16ULL) [enc setMeshTexture:t atIndex:slot];
                    break;
                }
                case 6:
                    [enc drawPrimitives:(MTLPrimitiveType)dop->a[0]
                            vertexStart:(NSUInteger)dop->a[1]
                            vertexCount:(NSUInteger)dop->a[2]
                          instanceCount:(NSUInteger)dop->a[3]
                           baseInstance:(NSUInteger)dop->a[4]];
                    break;
                case 7:
                    [enc drawIndexedPrimitives:(MTLPrimitiveType)dop->a[0]
                                    indexCount:(NSUInteger)dop->a[1]
                                     indexType:(MTLIndexType)dop->a[2]
                                   indexBuffer:(id<MTLBuffer>)dop->obj
                             indexBufferOffset:(NSUInteger)dop->a[4]
                                 instanceCount:(NSUInteger)dop->a[5]
                                    baseVertex:(NSInteger)dop->base_vertex
                                  baseInstance:(NSUInteger)dop->a[7]];
                    break;
                case 8:
                    [enc drawMeshThreadgroups:MTLSizeMake((NSUInteger)dop->a[0], (NSUInteger)dop->a[1], (NSUInteger)dop->a[2])
                  threadsPerObjectThreadgroup:MTLSizeMake((NSUInteger)dop->a[3], (NSUInteger)dop->a[4], (NSUInteger)dop->a[5])
                    threadsPerMeshThreadgroup:MTLSizeMake((NSUInteger)dop->a[6], (NSUInteger)dop->a[7], (NSUInteger)dop->a[8])];
                    break;
                case 9: {
                    NSUInteger enc_tw = enc.tileWidth;
                    NSUInteger enc_th = enc.tileHeight;
                    if (enc_tw == 0 || enc_th == 0 || dop->a[0] > (uint64_t)enc_tw || dop->a[1] > (uint64_t)enc_th) {
                        bm_set_err(
                            "render op[%zu] DispatchTile size (%llu,%llu) exceeds encoder tile size (%lu,%lu)",
                            i, (unsigned long long)dop->a[0], (unsigned long long)dop->a[1],
                            (unsigned long)enc_tw, (unsigned long)enc_th
                        );
                        goto done;
                    }
                    [enc dispatchThreadsPerTile:MTLSizeMake((NSUInteger)dop->a[0], (NSUInteger)dop->a[1], 1)];
                    break;
                }
                case 10:
                    if (dop->a[2] > 0) {
                        [enc executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)dop->obj
                                           withRange:NSMakeRange((NSUInteger)dop->a[1], (NSUInteger)dop->a[2])];
                    }
                    break;
                case 11:
                    [enc useResource:(id<MTLResource>)dop->obj
                               usage:(MTLResourceUsage)dop->a[1]
                              stages:(MTLRenderStages)dop->a[2]];
                    break;
                case 12:
                    [enc setThreadgroupMemoryLength:(NSUInteger)dop->a[0]
                                             offset:(NSUInteger)dop->a[1]
                                            atIndex:(NSUInteger)dop->a[2]];
                    break;
                default:
                    break;
            }
        }
        [enc endEncoding];
        ended = true;

        [cb commit];
        committed = true;
        [cb waitUntilCompleted];
        completed = true;
        uint64_t gpu_ns = bm_cb_gpu_ns(cb);
        g_last_gpu_ns = gpu_ns;
        if (out_gpu_ns != NULL && out_gpu_ns_len >= 1u) {
            *out_gpu_ns = gpu_ns;
        }
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            bm_set_nserror("render pass command buffer failed", cb.error);
            goto done;
        }
        ret = 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        if (enc != nil && !ended) {
            @try { [enc endEncoding]; } @catch (id ignored) { (void)ignored; }
        }
        if (committed && !completed && cb != nil) {
            @try {
                [cb waitUntilCompleted];
                completed = true;
            } @catch (id ignored) {
                (void)ignored;
            }
        }
        bool can_release_inflight = (!committed || completed);
        bm_release_nothrow(rpd);
        bm_release_inflight_nothrow(can_release_inflight, cb);
        bm_free_render_pass(&plan, can_release_inflight);
        bm_release_inflight_nothrow(can_release_inflight, q);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

static void bm_m4_flush_arg_tables(
    id<MTL4RenderCommandEncoder> enc,
    id arg_tables[5],
    bool arg_dirty[5],
    uint32_t stage_mask
) API_AVAILABLE(macos(26.0)) {
    for (size_t s = 0; s < 5u; s++) {
        if (((stage_mask >> s) & 1u) != 0 && arg_dirty[s] && arg_tables[s] != nil) {
            [enc setArgumentTable:(id<MTL4ArgumentTable>)arg_tables[s]
                         atStages:(MTLRenderStages)(1UL << s)];
            arg_dirty[s] = false;
        }
    }
}

static id bm_m4_ensure_arg_table(
    id<MTLDevice> dev,
    id *atd_slot,
    id *table_slot
) API_AVAILABLE(macos(26.0)) {
    if (*table_slot != nil) {
        return *table_slot;
    }
    if (*atd_slot == nil) {
        MTL4ArgumentTableDescriptor *atd_t = [[MTL4ArgumentTableDescriptor alloc] init];
        if (atd_t == nil) {
            bm_set_err("MTL4ArgumentTableDescriptor alloc/init returned nil");
            return nil;
        }
        atd_t.maxBufferBindCount = 31;
        atd_t.maxTextureBindCount = 128;
        atd_t.maxSamplerStateBindCount = 0;
        atd_t.initializeBindings = YES;
        *atd_slot = atd_t;
    }
    NSError *err = nil;
    id<MTL4ArgumentTable> at_t = [dev newArgumentTableWithDescriptor:(MTL4ArgumentTableDescriptor *)(*atd_slot) error:&err];
    if (at_t == nil) {
        bm_set_nserror("newArgumentTableWithDescriptor failed", err);
        return nil;
    }
    *table_slot = at_t;
    return at_t;
}

int32_t bm_queue4_submit_render_pass(
    uint64_t q4_h,
    const uint64_t *color_cfg,
    size_t color_cfg_len,
    const float *color_clear,
    size_t color_clear_len,
    const uint64_t *depth_cfg,
    size_t depth_cfg_len,
    double depth_clear,
    const uint64_t *pass_cfg,
    size_t pass_cfg_len,
    const uint64_t *ops,
    size_t ops_len,
    uint64_t *out_gpu_ns,
    size_t out_gpu_ns_len
) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    BmQueue4 *q4 = nil;
    id rpd = nil;
    id cmd_alloc = nil;
    id cb = nil;
    id atd = nil;
    id arg_tables[5] = { nil, nil, nil, nil, nil };
    bool arg_dirty[5] = { false, false, false, false, false };
    id rsd = nil;
    id rs = nil;
    id<MTLSharedEvent> ev = nil;
    id copts = nil;
    BmCommitFeedback *fb = nil;
    NSError *fb_err = nil;
    id enc = nil;
    bool enc_ended = false;
    bool cb_begun = false;
    bool cb_ended = false;
    bool committed = false;
    bool signaled = false;
    bool waited = false;
    bool fb_done = false;
    bool ev_done = false;
    bool gpu_done = false;
    BmRenderPassPlan plan;
    memset(&plan, 0, sizeof(plan));
    if (out_gpu_ns != NULL && out_gpu_ns_len >= 1u) {
        *out_gpu_ns = 0;
    }
    @try {
        bm_clear_err();
        g_last_gpu_ns = 0;
        if (@available(macOS 26.0, *)) {
            q4 = bm_get_queue4(q4_h);
            if (q4 == nil) goto done;
            id<MTL4CommandQueue> q4_t = (id<MTL4CommandQueue>)q4->_queue;
            id<MTLDevice> dev = q4_t.device;
            if (dev == nil) {
                bm_set_err("Metal 4 command queue has no associated device");
                goto done;
            }
            if (!bm_prepare_render_pass(
                    dev, color_cfg, color_cfg_len, color_clear, color_clear_len,
                    depth_cfg, depth_cfg_len, depth_clear, pass_cfg, pass_cfg_len,
                    ops, ops_len, &plan)) {
                goto done;
            }

            MTL4RenderPassDescriptor *rpd_t = [[MTL4RenderPassDescriptor alloc] init];
            rpd = rpd_t;
            if (rpd_t == nil) {
                bm_set_err("MTL4RenderPassDescriptor alloc/init returned nil");
                goto done;
            }
            for (size_t i = 0; i < plan.color_count; i++) {
                if (plan.color_tex[i] != nil) {
                    MTLRenderPassColorAttachmentDescriptor *ca = rpd_t.colorAttachments[i];
                    ca.texture = plan.color_tex[i];
                    ca.resolveTexture = plan.color_resolve[i];
                    ca.loadAction = (MTLLoadAction)plan.color_load[i];
                    ca.storeAction = (MTLStoreAction)plan.color_store[i];
                    ca.clearColor = MTLClearColorMake(
                        plan.color_clear[i][0], plan.color_clear[i][1],
                        plan.color_clear[i][2], plan.color_clear[i][3]
                    );
                }
            }
            if (plan.depth_tex != nil) {
                rpd_t.depthAttachment.texture = plan.depth_tex;
                rpd_t.depthAttachment.loadAction = (MTLLoadAction)plan.depth_load;
                rpd_t.depthAttachment.storeAction = (MTLStoreAction)plan.depth_store;
                rpd_t.depthAttachment.clearDepth = plan.depth_clear;
            }
            if (plan.imageblock_sample_len > 0) rpd_t.imageblockSampleLength = (NSUInteger)plan.imageblock_sample_len;
            if (plan.tg_mem_len > 0) rpd_t.threadgroupMemoryLength = (NSUInteger)plan.tg_mem_len;
            if (plan.tile_w > 0) {
                rpd_t.tileWidth = (NSUInteger)plan.tile_w;
                rpd_t.tileHeight = (NSUInteger)plan.tile_h;
            }
            if (plan.default_sample_count > 0) rpd_t.defaultRasterSampleCount = (NSUInteger)plan.default_sample_count;
            if (plan.rt_w > 0) rpd_t.renderTargetWidth = (NSUInteger)plan.rt_w;
            if (plan.rt_h > 0) rpd_t.renderTargetHeight = (NSUInteger)plan.rt_h;

            id<MTL4CommandAllocator> alloc_t = [dev newCommandAllocator];
            cmd_alloc = alloc_t;
            if (alloc_t == nil) {
                bm_set_err("newCommandAllocator returned nil");
                goto done;
            }
            id<MTL4CommandBuffer> cb_t = [dev newCommandBuffer];
            cb = cb_t;
            if (cb_t == nil) {
                bm_set_err("MTLDevice newCommandBuffer returned nil");
                goto done;
            }

            if (plan.total_allocs > 0) {
                MTLResidencySetDescriptor *rsd_t = [[MTLResidencySetDescriptor alloc] init];
                rsd = rsd_t;
                if (rsd_t == nil) {
                    bm_set_err("MTLResidencySetDescriptor alloc/init returned nil");
                    goto done;
                }
                rsd_t.initialCapacity = (NSUInteger)plan.total_allocs;
                NSError *rs_err = nil;
                id<MTLResidencySet> rs_t = [dev newResidencySetWithDescriptor:rsd_t error:&rs_err];
                rs = rs_t;
                if (rs_t == nil) {
                    bm_set_nserror("newResidencySetWithDescriptor failed", rs_err);
                    goto done;
                }
                for (size_t i = 0; i < plan.color_count; i++) {
                    bm_rs_add_resource(rs_t, plan.color_tex[i], BM_KIND_TEXTURE);
                    bm_rs_add_resource(rs_t, plan.color_resolve[i], BM_KIND_TEXTURE);
                }
                bm_rs_add_resource(rs_t, plan.depth_tex, BM_KIND_TEXTURE);
                for (size_t i = 0; i < plan.op_count; i++) {
                    const BmDecodedOp *dop = &plan.dops[i];
                    if (dop->opcode == 4 || dop->opcode == 5 || dop->opcode == 7 || dop->opcode == 10 || dop->opcode == 11) {
                        bm_rs_add_resource(rs_t, dop->obj, dop->obj_kind);
                    }
                }
                [rs_t commit];
            }

            ev = [dev newSharedEvent];
            if (ev == nil) {
                bm_set_err("newSharedEvent returned nil");
                goto done;
            }
            fb = [[BmCommitFeedback alloc] init];
            if (fb == nil) {
                bm_set_err("BmCommitFeedback alloc/init returned nil");
                goto done;
            }
            MTL4CommitOptions *copts_t = [[MTL4CommitOptions alloc] init];
            copts = copts_t;
            if (copts_t == nil) {
                bm_set_err("MTL4CommitOptions alloc/init returned nil");
                goto done;
            }
            BmCommitFeedback *fb_ref = fb;
            [copts_t addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
                void *fb_pool = objc_autoreleasePoolPush();
                NSError *cb_err = nil;
                double dur = 0.0;
                @try {
                    if (feedback != nil) {
                        cb_err = feedback.error;
                        CFTimeInterval s = feedback.GPUStartTime;
                        CFTimeInterval e = feedback.GPUEndTime;
                        if (e > s) {
                            dur = e - s;
                        }
                    }
                } @catch (id ignored_ex) {
                    (void)ignored_ex;
                    @try {
                        cb_err = [NSError errorWithDomain:@"blood_metal_rt"
                                                     code:-1
                                                 userInfo:@{NSLocalizedDescriptionKey: @"exception in MTL4 commit feedback handler"}];
                    } @catch (id ignored2) {
                        (void)ignored2;
                    }
                } @finally {
                    [fb_ref completeWithError:cb_err gpuDuration:dur];
                    bm_pop_pool_nothrow(fb_pool);
                }
            }];

            [cb_t beginCommandBufferWithAllocator:alloc_t];
            cb_begun = true;
            if (rs != nil) {
                [cb_t useResidencySet:(id<MTLResidencySet>)rs];
            }
            id<MTL4RenderCommandEncoder> enc_t = [cb_t renderCommandEncoderWithDescriptor:rpd_t];
            enc = enc_t;
            if (enc_t == nil) {
                bm_set_err("MTL4CommandBuffer renderCommandEncoderWithDescriptor returned nil");
                goto done;
            }

            for (size_t i = 0; i < plan.op_count; i++) {
                const BmDecodedOp *dop = &plan.dops[i];
                switch (dop->opcode) {
                    case 1:
                        [enc_t setRenderPipelineState:(id<MTLRenderPipelineState>)dop->obj];
                        break;
                    case 2:
                        [enc_t setDepthStencilState:(id<MTLDepthStencilState>)dop->obj];
                        break;
                    case 3:
                        [enc_t setCullMode:(MTLCullMode)dop->a[0]];
                        [enc_t setFrontFacingWinding:(MTLWinding)dop->a[1]];
                        break;
                    case 4: {
                        uint64_t sm = dop->a[0];
                        NSUInteger slot = (NSUInteger)dop->a[1];
                        id<MTLBuffer> b = (id<MTLBuffer>)dop->obj;
                        MTLGPUAddress addr = (MTLGPUAddress)((uint64_t)b.gpuAddress + dop->a[3]);
                        for (size_t s = 0; s < 5u; s++) {
                            if (((sm >> s) & 1ULL) != 0) {
                                id<MTL4ArgumentTable> tbl = bm_m4_ensure_arg_table(dev, &atd, &arg_tables[s]);
                                if (tbl == nil) goto done;
                                [tbl setAddress:addr atIndex:slot];
                                arg_dirty[s] = true;
                            }
                        }
                        break;
                    }
                    case 5: {
                        uint64_t sm = dop->a[0];
                        NSUInteger slot = (NSUInteger)dop->a[1];
                        id<MTLTexture> t = (id<MTLTexture>)dop->obj;
                        MTLResourceID rid = t.gpuResourceID;
                        for (size_t s = 0; s < 5u; s++) {
                            if (((sm >> s) & 1ULL) != 0) {
                                id<MTL4ArgumentTable> tbl = bm_m4_ensure_arg_table(dev, &atd, &arg_tables[s]);
                                if (tbl == nil) goto done;
                                [tbl setTexture:rid atIndex:slot];
                                arg_dirty[s] = true;
                            }
                        }
                        break;
                    }
                    case 6:
                        bm_m4_flush_arg_tables(enc_t, arg_tables, arg_dirty, 0x3u);
                        [enc_t drawPrimitives:(MTLPrimitiveType)dop->a[0]
                                  vertexStart:(NSUInteger)dop->a[1]
                                  vertexCount:(NSUInteger)dop->a[2]
                                instanceCount:(NSUInteger)dop->a[3]
                                 baseInstance:(NSUInteger)dop->a[4]];
                        break;
                    case 7: {
                        bm_m4_flush_arg_tables(enc_t, arg_tables, arg_dirty, 0x3u);
                        id<MTLBuffer> ib = (id<MTLBuffer>)dop->obj;
                        uint64_t idx_bytes = (dop->a[2] == 0) ? 2u : 4u;
                        uint64_t idx_off = dop->a[4];
                        uint64_t idx_len = dop->a[1] * idx_bytes;
                        [enc_t drawIndexedPrimitives:(MTLPrimitiveType)dop->a[0]
                                          indexCount:(NSUInteger)dop->a[1]
                                           indexType:(MTLIndexType)dop->a[2]
                                         indexBuffer:(MTLGPUAddress)((uint64_t)ib.gpuAddress + idx_off)
                                   indexBufferLength:(NSUInteger)idx_len
                                       instanceCount:(NSUInteger)dop->a[5]
                                          baseVertex:(NSInteger)dop->base_vertex
                                        baseInstance:(NSUInteger)dop->a[7]];
                        break;
                    }
                    case 8:
                        bm_m4_flush_arg_tables(enc_t, arg_tables, arg_dirty, 0x1Au);
                        [enc_t drawMeshThreadgroups:MTLSizeMake((NSUInteger)dop->a[0], (NSUInteger)dop->a[1], (NSUInteger)dop->a[2])
                        threadsPerObjectThreadgroup:MTLSizeMake((NSUInteger)dop->a[3], (NSUInteger)dop->a[4], (NSUInteger)dop->a[5])
                          threadsPerMeshThreadgroup:MTLSizeMake((NSUInteger)dop->a[6], (NSUInteger)dop->a[7], (NSUInteger)dop->a[8])];
                        break;
                    case 9: {
                        NSUInteger enc_tw = enc_t.tileWidth;
                        NSUInteger enc_th = enc_t.tileHeight;
                        if (enc_tw == 0 || enc_th == 0 || dop->a[0] > (uint64_t)enc_tw || dop->a[1] > (uint64_t)enc_th) {
                            bm_set_err(
                                "render op[%zu] DispatchTile size (%llu,%llu) exceeds encoder tile size (%lu,%lu)",
                                i, (unsigned long long)dop->a[0], (unsigned long long)dop->a[1],
                                (unsigned long)enc_tw, (unsigned long)enc_th
                            );
                            goto done;
                        }
                        bm_m4_flush_arg_tables(enc_t, arg_tables, arg_dirty, 0x4u);
                        [enc_t dispatchThreadsPerTile:MTLSizeMake((NSUInteger)dop->a[0], (NSUInteger)dop->a[1], 1)];
                        break;
                    }
                    case 10:
                        bm_m4_flush_arg_tables(enc_t, arg_tables, arg_dirty, 0x1Fu);
                        if (dop->a[2] > 0) {
                            [enc_t executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)dop->obj
                                                 withRange:NSMakeRange((NSUInteger)dop->a[1], (NSUInteger)dop->a[2])];
                        }
                        break;
                    case 11:
                        // Residency is already registered in the command-buffer-scoped MTLResidencySet.
                        break;
                    case 12:
                        [enc_t setThreadgroupMemoryLength:(NSUInteger)dop->a[0]
                                                   offset:(NSUInteger)dop->a[1]
                                                  atIndex:(NSUInteger)dop->a[2]];
                        break;
                    default:
                        break;
                }
            }

            [enc_t endEncoding];
            enc_ended = true;
            [cb_t endCommandBuffer];
            cb_ended = true;

            pthread_mutex_lock(&q4->_mu);
            @try {
                const id<MTL4CommandBuffer> cbs[1] = { cb_t };
                [q4_t commit:cbs count:1 options:copts_t];
                committed = true;
                [q4_t signalEvent:ev value:1];
                signaled = true;
            } @finally {
                pthread_mutex_unlock(&q4->_mu);
            }

            [fb wait];
            fb_done = true;
            fb_err = [fb copyError];
            uint64_t gpu_ns = [fb gpuDurationNs];
            g_last_gpu_ns = gpu_ns;
            if (out_gpu_ns != NULL && out_gpu_ns_len >= 1u) {
                *out_gpu_ns = gpu_ns;
            }

            uint64_t ev_timeout = (fb_err != nil) ? 5000u : UINT64_MAX;
            BOOL ev_ok = [ev waitUntilSignaledValue:1 timeoutMS:ev_timeout];
            waited = true;
            if (ev_ok) {
                ev_done = true;
            }
            if (fb_done && ev_done) {
                gpu_done = true;
            }
            if (fb_err != nil) {
                bm_set_nserror("Metal 4 render pass command buffer failed", fb_err);
                goto done;
            }
            if (!gpu_done) {
                bm_set_err("Metal 4 render pass did not signal completion");
                goto done;
            }
            ret = 0;
        } else {
            bm_set_err("MTL4RenderCommandEncoder requires macOS 26.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        if (@available(macOS 26.0, *)) {
            if (enc != nil && !enc_ended) {
                @try { [(id<MTL4RenderCommandEncoder>)enc endEncoding]; } @catch (id ignored) { (void)ignored; }
            }
            if (cb != nil && cb_begun && !cb_ended) {
                @try { [(id<MTL4CommandBuffer>)cb endCommandBuffer]; } @catch (id ignored) { (void)ignored; }
            }
            if (committed && !fb_done && fb != nil) {
                @try {
                    [fb wait];
                    fb_done = true;
                    if (fb_err == nil) {
                        fb_err = [fb copyError];
                    }
                } @catch (id ignored) { (void)ignored; }
            }
            if (committed && !ev_done && !waited && q4 != nil && ev != nil) {
                @try {
                    if (!signaled) {
                        pthread_mutex_lock(&q4->_mu);
                        @try {
                            [(id<MTL4CommandQueue>)q4->_queue signalEvent:ev value:1];
                            signaled = true;
                        } @finally {
                            pthread_mutex_unlock(&q4->_mu);
                        }
                    }
                    uint64_t retry_timeout = (fb_err != nil) ? 5000u : UINT64_MAX;
                    BOOL ok = [ev waitUntilSignaledValue:1 timeoutMS:retry_timeout];
                    waited = true;
                    if (ok) {
                        ev_done = true;
                    }
                } @catch (id ignored) { (void)ignored; }
            }
            if (fb_done && ev_done) {
                gpu_done = true;
            }
        }
        bool can_release_inflight = (!committed || gpu_done);
        bm_release_nothrow(fb_err);
        bm_release_nothrow(fb);
        bm_release_nothrow(copts);
        bm_release_nothrow(rsd);
        bm_release_nothrow(atd);
        bm_release_nothrow(rpd);
        bm_release_inflight_nothrow(can_release_inflight, ev);
        bm_release_inflight_nothrow(can_release_inflight, rs);
        for (size_t s = 0; s < 5u; s++) {
            if (arg_tables[s] != nil) {
                bm_release_inflight_nothrow(can_release_inflight, arg_tables[s]);
            }
        }
        bm_release_inflight_nothrow(can_release_inflight, cb);
        bm_release_inflight_nothrow(can_release_inflight, cmd_alloc);
        bm_free_render_pass(&plan, can_release_inflight);
        bm_release_inflight_nothrow(can_release_inflight, q4);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}


// --- Exported C ABI: v0.4.0 Compute Runtime, mmap, Events, CounterHeaps & Caching ---

// Wrapper pairing an `id<MTLBinaryArchive>` with a per-archive mutex (never held while acquiring g_tbl_mu).
@interface BmBinaryArchive : NSObject {
    @public
    id<MTLBinaryArchive> _archive;
    pthread_mutex_t _mu;
    BOOL _muInit;
}
- (nullable instancetype)initWithArchive:(id<MTLBinaryArchive>)archive;
@end

@implementation BmBinaryArchive

- (nullable instancetype)initWithArchive:(id<MTLBinaryArchive>)archive {
    self = [super init];
    if (self == nil) {
        return nil;
    }
    if (pthread_mutex_init(&_mu, NULL) != 0) {
        bm_set_err("failed to initialize binary archive mutex");
        [self release];
        return nil;
    }
    _muInit = YES;
    @try {
        _archive = [archive retain];
    } @catch (id ex) {
        (void)ex;
        bm_release_nothrow(self);
        @throw;
    }
    return self;
}

- (void)dealloc {
    id<MTLBinaryArchive> a = _archive;
    _archive = nil;
    bm_release_nothrow(a);
    if (_muInit) {
        pthread_mutex_destroy(&_mu);
        _muInit = NO;
    }
    [super dealloc];
}

@end

static BmBinaryArchive *bm_get_binary_archive(uint64_t arch_h) NS_RETURNS_RETAINED;
static BmBinaryArchive *bm_get_binary_archive(uint64_t arch_h) {
    return (BmBinaryArchive *)bm_get_handle(arch_h, BM_KIND_BINARY_ARCHIVE, NULL, NULL);
}

static id bm_pool_get_handle_ex(
    BmObjPool *p,
    uint64_t h,
    BmKind expected_kind,
    uint8_t *out_raster,
    uint8_t *out_flags,
    uint64_t *out_fmt
) NS_RETURNS_NOT_RETAINED;
static id bm_pool_get_handle_ex(
    BmObjPool *p,
    uint64_t h,
    BmKind expected_kind,
    uint8_t *out_raster,
    uint8_t *out_flags,
    uint64_t *out_fmt
) {
    return bm_obj_pool_adopt(p, bm_get_handle_ex(h, expected_kind, out_raster, out_flags, NULL, out_fmt));
}

// 1. Zero-copy mmap read-only buffer & fast fill-zero

// Split a large checkpoint into disjoint page-aligned runs. Pread avoids
// per-thread file positions and writes directly to a shared Metal allocation.
// No extra full-weight CPU buffer, memory pinning or global cache setting.
static bool bm_fill_file_ro(int fd, void *dst, uint64_t length, uint64_t page_size) {
    const size_t requested = (size_t)((length - 1) / (32u << 20) + 1);
    const size_t parts = requested < 16 ? requested : 16;
    const uint64_t pages = (length - 1) / page_size + 1;
    int failures[16] = {0};
    int *errors = failures;
    dispatch_apply(parts, DISPATCH_APPLY_AUTO, ^(size_t i) {
        uint64_t at = (pages * i / parts) * page_size;
        uint64_t end = (pages * (i + 1) / parts) * page_size;
        if (end > length) end = length;
        while (at < end) {
            size_t chunk = (size_t)MIN(end - at, 16ull << 20);
            ssize_t n = pread(fd, (uint8_t *)dst + at, chunk, (off_t)at);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                errors[i] = n < 0 ? errno : EIO;
                break;
            }
            at += (uint64_t)n;
        }
    });
    for (size_t i = 0; i < parts; ++i) {
        if (failures[i]) {
            bm_set_err("short or failed checkpoint read (stripe %zu): %s", i, strerror(failures[i]));
            return false;
        }
    }
    return true;
}

static uint64_t bm_load_buffer_file_ro(
    bool eager,
    uint64_t dev_h,
    const uint8_t *path,
    size_t path_len,
    uint64_t *out_logical_len,
    size_t out_logical_len_len
) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id<MTLBuffer> buf = nil;
    char *cpath = NULL;
    int fd = -1;
    void *mapped = NULL;
    uint64_t map_len = 0;
    if (out_logical_len != NULL && out_logical_len_len >= 1u) {
        *out_logical_len = 0;
    }
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) goto done;
        if (path_len == 0) {
            bm_set_err("mmap buffer path is empty");
            goto done;
        }
        if (path == NULL) {
            bm_set_err("mmap buffer path pointer is NULL with non-zero length %zu", path_len);
            goto done;
        }
        if (memchr(path, '\0', path_len) != NULL) {
            bm_set_err("mmap buffer path contains embedded NUL byte");
            goto done;
        }
        if (path_len == SIZE_MAX) {
            bm_set_err("mmap buffer path length overflow");
            goto done;
        }
        cpath = (char *)malloc(path_len + 1u);
        if (cpath == NULL) {
            bm_set_err("out of memory copying mmap buffer path");
            goto done;
        }
        memcpy(cpath, path, path_len);
        cpath[path_len] = '\0';

        fd = open(cpath, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            int saved = errno;
            bm_set_err("open('%s', O_RDONLY) failed: %s", cpath, strerror(saved));
            goto done;
        }
        struct stat st;
        if (fstat(fd, &st) != 0) {
            int saved = errno;
            bm_set_err("fstat('%s') failed: %s", cpath, strerror(saved));
            goto done;
        }
        if (!S_ISREG(st.st_mode)) {
            bm_set_err("mmap buffer requires a regular file: %s", cpath);
            goto done;
        }
        if (st.st_size <= 0) {
            bm_set_err("mmap buffer file is empty: %s", cpath);
            goto done;
        }
        uint64_t logical_len = (uint64_t)st.st_size;
        long ps = sysconf(_SC_PAGESIZE);
        if (ps <= 0) {
            bm_set_err("sysconf(_SC_PAGESIZE) returned invalid page size");
            goto done;
        }
        uint64_t page_size = (uint64_t)ps;
        if (logical_len > UINT64_MAX - (page_size - 1u)) {
            bm_set_err("mmap buffer file size %llu overflows page alignment", (unsigned long long)logical_len);
            goto done;
        }
        map_len = ((logical_len + page_size - 1u) / page_size) * page_size;
        uint64_t max_len = (uint64_t)d.maxBufferLength;
        if (map_len > max_len) {
            bm_set_err(
                "mmap buffer aligned length %llu exceeds device maxBufferLength %llu",
                (unsigned long long)map_len,
                (unsigned long long)max_len
            );
            goto done;
        }

        if (eager) {
            uint64_t budget = (uint64_t)d.recommendedMaxWorkingSetSize;
            uint64_t used = (uint64_t)d.currentAllocatedSize;
            if (budget && (used >= budget || map_len > budget - used)) {
                bm_set_err("shared checkpoint exceeds the recommended Metal working set. Try memory mapping.");
                goto done;
            }
            buf = [d newBufferWithLength:(NSUInteger)map_len options:MTLResourceStorageModeShared];
            if (buf == nil || buf.contents == NULL) {
                bm_set_err("could not allocate shared read-only checkpoint (%llu bytes)", (unsigned long long)map_len);
                goto done;
            }
            if (!bm_fill_file_ro(fd, buf.contents, logical_len, page_size)) goto done;
            goto publish;
        }
        void *ptr = mmap(NULL, (size_t)map_len, PROT_READ, MAP_PRIVATE, fd, 0);
        int mmap_errno = errno;
        close(fd);
        fd = -1;
        if (ptr == MAP_FAILED) {
            bm_set_err("mmap('%s', %llu) failed: %s", cpath, (unsigned long long)map_len, strerror(mmap_errno));
            goto done;
        }
        mapped = ptr;

        buf = [d newBufferWithBytesNoCopy:mapped
                                   length:(NSUInteger)map_len
                                  options:MTLResourceStorageModeShared
                              deallocator:^(void *p, NSUInteger l) {
                                  if (p != NULL && l > 0) {
                                      (void)munmap(p, (size_t)l);
                                  }
                              }];
        if (buf == nil) {
            bm_set_err("newBufferWithBytesNoCopy(%llu) returned nil", (unsigned long long)map_len);
            goto done;
        }
        // Ownership of `mapped` transferred to `buf`'s deallocator block.
        mapped = NULL;
        map_len = 0;

    publish:
        ret = bm_alloc_handle_ex(buf, BM_KIND_BUFFER, 0, BM_BUF_FLAG_READONLY, 0, logical_len);
        if (ret != 0 && out_logical_len != NULL && out_logical_len_len >= 1u) {
            *out_logical_len = logical_len;
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        if (mapped != NULL && map_len > 0) {
            (void)munmap(mapped, (size_t)map_len);
        }
        if (fd >= 0) {
            (void)close(fd);
        }
        free(cpath);
        bm_release_nothrow(buf);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_buffer_mmap_ro(uint64_t dev, const uint8_t *p, size_t n,
                               uint64_t *out, size_t out_n) {
    return bm_load_buffer_file_ro(false, dev, p, n, out, out_n);
}

uint64_t bm_new_buffer_staged_ro(uint64_t dev, const uint8_t *p, size_t n,
                                 uint64_t *out, size_t out_n) {
    return bm_load_buffer_file_ro(true, dev, p, n, out, out_n);
}

int32_t bm_buffer_fill_zero(uint64_t buf_h, uint64_t offset, uint64_t len) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLBuffer> b = nil;
    @try {
        bm_clear_err();
        uint8_t bflags = 0;
        b = bm_get_handle_ex(buf_h, BM_KIND_BUFFER, NULL, &bflags, NULL, NULL);
        if (b == nil) goto done;
        if ((bflags & BM_BUF_FLAG_READONLY) != 0) {
            bm_set_err("cannot zero-fill read-only mmap buffer");
            goto done;
        }
        uint64_t buflen = (uint64_t)b.length;
        if (offset > buflen || len > buflen - offset) {
            bm_set_err(
                "buffer fill_zero out of bounds: offset=%llu len=%llu buffer_len=%llu",
                (unsigned long long)offset,
                (unsigned long long)len,
                (unsigned long long)buflen
            );
            goto done;
        }
        if (b.storageMode != MTLStorageModeShared) {
            bm_set_err("buffer storage mode %lu is not CPU-accessible", (unsigned long)b.storageMode);
            goto done;
        }
        if (len == 0) {
            ret = 0;
            goto done;
        }
        void *dst = b.contents;
        if (dst == NULL) {
            bm_set_err("buffer contents are not CPU-accessible");
            goto done;
        }
        memset((uint8_t *)dst + offset, 0, (size_t)len);
        ret = 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(b);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

// Read process information only at benchmark boundaries. A missing reading
// must stay distinguishable from nominal operation. No system policy changes.
uint64_t bm_system_conditions(void) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t flags = 0;
    @try {
        NSProcessInfo *process = NSProcessInfo.processInfo;
        switch (process.thermalState) {
            case NSProcessInfoThermalStateNominal:  flags = 1; break;
            case NSProcessInfoThermalStateFair:     flags = 2; break;
            case NSProcessInfoThermalStateSerious:  flags = 3; break;
            case NSProcessInfoThermalStateCritical: flags = 4; break;
            default: break;
        }
        if (@available(macOS 12.0, *)) {
            if (process.lowPowerModeEnabled) flags |= 8;
        }
    } @catch (id ex) {
        (void)ex;
        flags = 0;
    } @finally {
        bm_pop_pool_nothrow(pool);
    }
    return flags;
}

// 2. Device & PSO queries + concurrent compilation

uint64_t bm_device_recommended_max_working_set_size(uint64_t dev_h) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) goto done;
        ret = d.recommendedMaxWorkingSetSize;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_device_max_buffer_length(uint64_t dev_h) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) goto done;
        ret = (uint64_t)d.maxBufferLength;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_device_current_allocated_size(uint64_t dev_h) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) goto done;
        ret = (uint64_t)d.currentAllocatedSize;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_device_set_maximize_concurrent_compilation(uint64_t dev_h, int32_t enable) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLDevice> d = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) goto done;
        if (![d respondsToSelector:@selector(setShouldMaximizeConcurrentCompilation:)]) {
            bm_set_err("shouldMaximizeConcurrentCompilation is not supported on this device");
            goto done;
        }
        d.shouldMaximizeConcurrentCompilation = (enable != 0) ? YES : NO;
        ret = 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_device_timestamp_frequency(uint64_t dev_h) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) goto done;
        if (@available(macOS 26.0, *)) {
            if ([d respondsToSelector:@selector(queryTimestampFrequency)]) {
                ret = [d queryTimestampFrequency];
            }
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_compute_pipeline_thread_execution_width(uint64_t pso_h) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLComputePipelineState> p = nil;
    @try {
        bm_clear_err();
        p = bm_get_handle(pso_h, BM_KIND_COMPUTE_PSO, NULL, NULL);
        if (p == nil) goto done;
        ret = (uint64_t)p.threadExecutionWidth;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(p);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_compute_pipeline_recommended_persistent_tgs(
    uint64_t pso_h,
    uint64_t tx,
    uint64_t ty,
    uint64_t tz
) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLComputePipelineState> p = nil;
    @try {
        bm_clear_err();
        uint8_t pso_flags = 0;
        p = bm_get_handle_ex(pso_h, BM_KIND_COMPUTE_PSO, NULL, &pso_flags, NULL, NULL);
        if (p == nil) goto done;
        if ((pso_flags & BM_PSO_FLAG_PERSISTENT) == 0) {
            bm_set_err("compute pipeline was not created with optimize_for_persistent_kernel = true");
            goto done;
        }
        if (tx == 0 || ty == 0 || tz == 0) {
            bm_set_err("threadgroup dimensions must all be greater than zero");
            goto done;
        }
        id<MTLDevice> dev = p.device;
        if (dev != nil) {
            MTLSize max_dims = dev.maxThreadsPerThreadgroup;
            if (tx > (uint64_t)max_dims.width || ty > (uint64_t)max_dims.height || tz > (uint64_t)max_dims.depth) {
                bm_set_err("threadgroup dimensions exceed device maxThreadsPerThreadgroup");
                goto done;
            }
        }
        uint64_t max_t = (uint64_t)p.maxTotalThreadsPerThreadgroup;
        if (max_t > 0 && (tx > max_t || ty > max_t / tx || tz > max_t / (tx * ty))) {
            bm_set_err("threadgroup size (%llu,%llu,%llu) exceeds maxTotalThreadsPerThreadgroup (%llu)",
                (unsigned long long)tx, (unsigned long long)ty, (unsigned long long)tz, (unsigned long long)max_t);
            goto done;
        }
        if (@available(macOS 26.0, *)) {
            if ([p respondsToSelector:@selector(requiredThreadsPerThreadgroup)]) {
                MTLSize req = p.requiredThreadsPerThreadgroup;
                if ((req.width | req.height | req.depth) != 0) {
                    if (tx != (uint64_t)req.width || ty != (uint64_t)req.height || tz != (uint64_t)req.depth) {
                        bm_set_err(
                            "threadgroup size (%llu,%llu,%llu) must match requiredThreadsPerThreadgroup (%lu,%lu,%lu)",
                            (unsigned long long)tx, (unsigned long long)ty, (unsigned long long)tz,
                            (unsigned long)req.width, (unsigned long)req.height, (unsigned long)req.depth
                        );
                        goto done;
                    }
                }
            }
        }
        if (@available(macOS 27.0, *)) {
            if ([p respondsToSelector:@selector(recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:)]) {
                ret = (uint64_t)[p recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:
                    MTLSizeMake((NSUInteger)tx, (NSUInteger)ty, (NSUInteger)tz)];
            }
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(p);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_compute_pipeline_forward_progress_usage(uint64_t pso_h) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLComputePipelineState> p = nil;
    @try {
        bm_clear_err();
        p = bm_get_handle(pso_h, BM_KIND_COMPUTE_PSO, NULL, NULL);
        if (p == nil) goto done;
        if (@available(macOS 27.0, *)) {
            if ([p respondsToSelector:@selector(forwardProgressUsage)]) {
                NSInteger v = (NSInteger)p.forwardProgressUsage;
                ret = (v >= 0) ? (uint64_t)v : 0;
            }
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(p);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

// 3. Extended Library, Function Constants, Compute Pipeline Descriptor, BinaryArchive, Compute ICB

uint64_t bm_new_library_data(uint64_t dev_h, const uint8_t *data, size_t len) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    dispatch_data_t dd = NULL;
    id<MTLLibrary> lib = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) goto done;
        if (len == 0) {
            bm_set_err("library data slice is empty");
            goto done;
        }
        if (data == NULL) {
            bm_set_err("library data pointer is NULL with non-zero length %zu", len);
            goto done;
        }
        dd = dispatch_data_create(data, len, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        if (dd == NULL) {
            bm_set_err("dispatch_data_create(%zu) returned NULL", len);
            goto done;
        }
        NSError *err = nil;
        lib = [d newLibraryWithData:dd error:&err];
        if (lib == nil) {
            bm_set_nserror("newLibraryWithData failed", err);
            goto done;
        }
        ret = bm_alloc_handle(lib, BM_KIND_LIBRARY, 0, 0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(lib);
        if (dd != NULL) {
            dispatch_release(dd);
        }
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_function_with_constants(
    uint64_t lib_h,
    const uint8_t *name,
    size_t name_len,
    const uint64_t *indices,
    size_t indices_len,
    const uint64_t *types,
    size_t types_len,
    const uint64_t *values,
    size_t values_len
) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLLibrary> l = nil;
    MTLFunctionConstantValues *fcv = nil;
    id<MTLFunction> fn = nil;
    @try {
        bm_clear_err();
        l = bm_get_handle(lib_h, BM_KIND_LIBRARY, NULL, NULL);
        if (l == nil) goto done;
        if (name_len == 0) {
            bm_set_err("function name is empty");
            goto done;
        }
        NSString *ns_name = bm_nsstring_from_utf8(name, name_len, "function name", false);
        if (ns_name == nil) goto done;
        if (indices_len != types_len || types_len != values_len) {
            bm_set_err(
                "function constants slice lengths must match (indices=%zu, types=%zu, values=%zu)",
                indices_len, types_len, values_len
            );
            goto done;
        }
        if (indices_len > 65536u) {
            bm_set_err("function constants count %zu exceeds limit 65536", indices_len);
            goto done;
        }
        if (indices_len > 0 && (indices == NULL || types == NULL || values == NULL)) {
            bm_set_err("function constants pointer is NULL with non-zero length %zu", indices_len);
            goto done;
        }
        fcv = [[MTLFunctionConstantValues alloc] init];
        if (fcv == nil) {
            bm_set_err("MTLFunctionConstantValues alloc/init returned nil");
            goto done;
        }
        for (size_t i = 0; i < indices_len; i++) {
            uint64_t idx = indices[i];
            if (idx > 65535u) {
                bm_set_err("function constant index %llu exceeds Metal limit 65535", (unsigned long long)idx);
                goto done;
            }
            uint64_t ty = types[i];
            uint64_t val = values[i];
            switch (ty) {
                case 0: {
                    bool bv = (val != 0);
                    [fcv setConstantValue:&bv type:MTLDataTypeBool atIndex:(NSUInteger)idx];
                    break;
                }
                case 1: {
                    uint32_t uv = (uint32_t)(val & 0xFFFFFFFFu);
                    [fcv setConstantValue:&uv type:MTLDataTypeUInt atIndex:(NSUInteger)idx];
                    break;
                }
                case 2: {
                    uint32_t raw = (uint32_t)(val & 0xFFFFFFFFu);
                    int32_t iv = 0;
                    memcpy(&iv, &raw, sizeof(iv));
                    [fcv setConstantValue:&iv type:MTLDataTypeInt atIndex:(NSUInteger)idx];
                    break;
                }
                case 3: {
                    uint32_t raw = (uint32_t)(val & 0xFFFFFFFFu);
                    float fv = 0.0f;
                    memcpy(&fv, &raw, sizeof(fv));
                    [fcv setConstantValue:&fv type:MTLDataTypeFloat atIndex:(NSUInteger)idx];
                    break;
                }
                default:
                    bm_set_err(
                        "invalid function constant type %llu at index %zu (expected 0=bool, 1=u32, 2=i32, 3=f32)",
                        (unsigned long long)ty, i
                    );
                    goto done;
            }
        }
        NSError *err = nil;
        fn = [l newFunctionWithName:ns_name constantValues:fcv error:&err];
        if (fn == nil) {
            bm_set_nserror("newFunctionWithName:constantValues failed", err);
            goto done;
        }
        ret = bm_alloc_handle(fn, BM_KIND_FUNCTION, 0, 0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(fn);
        bm_release_nothrow(fcv);
        bm_release_nothrow(l);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

static MTLComputePipelineDescriptor *bm_build_compute_pso_desc(
    id<MTLDevice> dev,
    id<MTLFunction> f,
    int32_t tg_mult_of_simd,
    uint64_t max_threads_per_tg,
    uint64_t req_tx,
    uint64_t req_ty,
    uint64_t req_tz,
    int32_t optimize_persistent,
    int32_t support_icb,
    int32_t support_indirect,
    const uint8_t *label,
    size_t label_len,
    id<MTLBinaryArchive> archive
) NS_RETURNS_RETAINED;
static MTLComputePipelineDescriptor *bm_build_compute_pso_desc(
    id<MTLDevice> dev,
    id<MTLFunction> f,
    int32_t tg_mult_of_simd,
    uint64_t max_threads_per_tg,
    uint64_t req_tx,
    uint64_t req_ty,
    uint64_t req_tz,
    int32_t optimize_persistent,
    int32_t support_icb,
    int32_t support_indirect,
    const uint8_t *label,
    size_t label_len,
    id<MTLBinaryArchive> archive
) {
    if (f.device != dev) {
        bm_set_err("compute function belongs to a different Metal device");
        return nil;
    }
    if (f.functionType != MTLFunctionTypeKernel) {
        bm_set_err("compute pipeline requires a kernel function (got functionType=%lu)", (unsigned long)f.functionType);
        return nil;
    }
    MTLSize max_dims = dev.maxThreadsPerThreadgroup;
    uint64_t max_axis = (uint64_t)max_dims.width;
    if ((uint64_t)max_dims.height > max_axis) max_axis = (uint64_t)max_dims.height;
    if ((uint64_t)max_dims.depth > max_axis) max_axis = (uint64_t)max_dims.depth;
    if (max_threads_per_tg > 0 && max_threads_per_tg > max_axis) {
        bm_set_err(
            "max_threads_per_tg %llu exceeds device maximum %llu",
            (unsigned long long)max_threads_per_tg,
            (unsigned long long)max_axis
        );
        return nil;
    }
    bool has_req = (req_tx != 0 || req_ty != 0 || req_tz != 0);
    if (has_req) {
        if (req_tx == 0 || req_ty == 0 || req_tz == 0) {
            bm_set_err("required_threads_per_threadgroup must be all zero or all non-zero");
            return nil;
        }
        if (req_tx > (uint64_t)max_dims.width ||
            req_ty > (uint64_t)max_dims.height ||
            req_tz > (uint64_t)max_dims.depth) {
            bm_set_err(
                "required_threads_per_threadgroup (%llu,%llu,%llu) exceeds device maxThreadsPerThreadgroup (%lu,%lu,%lu)",
                (unsigned long long)req_tx, (unsigned long long)req_ty, (unsigned long long)req_tz,
                (unsigned long)max_dims.width, (unsigned long)max_dims.height, (unsigned long)max_dims.depth
            );
            return nil;
        }
        if (req_tx > max_axis || req_ty > max_axis / req_tx || req_tz > max_axis / (req_tx * req_ty)) {
            bm_set_err(
                "required_threads_per_threadgroup (%llu,%llu,%llu) total exceeds %llu",
                (unsigned long long)req_tx, (unsigned long long)req_ty, (unsigned long long)req_tz,
                (unsigned long long)max_axis
            );
            return nil;
        }
        uint64_t req_total = req_tx * req_ty * req_tz;
        if (max_threads_per_tg > 0 && req_total > max_threads_per_tg) {
            bm_set_err(
                "required_threads_per_threadgroup total %llu exceeds max_threads_per_tg %llu",
                (unsigned long long)req_total,
                (unsigned long long)max_threads_per_tg
            );
            return nil;
        }
    }
    NSString *ns_label = nil;
    if (label_len > 0) {
        ns_label = bm_nsstring_from_utf8(label, label_len, "compute pipeline label", false);
        if (ns_label == nil) {
            return nil;
        }
    }

    MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
    if (desc == nil) {
        bm_set_err("MTLComputePipelineDescriptor alloc/init returned nil");
        return nil;
    }
    @try {
        desc.computeFunction = f;
        desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = (tg_mult_of_simd != 0) ? YES : NO;
        if (max_threads_per_tg > 0) {
            desc.maxTotalThreadsPerThreadgroup = (NSUInteger)max_threads_per_tg;
        }
        // `MTLComputePipelineDescriptor` exposes a single indirect execution flag (`supportIndirectCommandBuffers`).
        desc.supportIndirectCommandBuffers = (support_icb != 0 || support_indirect != 0) ? YES : NO;
        if (ns_label != nil) {
            desc.label = ns_label;
        }
        if (has_req) {
            bool applied = false;
            if (@available(macOS 26.0, *)) {
                if ([desc respondsToSelector:@selector(setRequiredThreadsPerThreadgroup:)]) {
                    desc.requiredThreadsPerThreadgroup = MTLSizeMake((NSUInteger)req_tx, (NSUInteger)req_ty, (NSUInteger)req_tz);
                    applied = true;
                }
            }
            if (!applied) {
                bm_set_err("requiredThreadsPerThreadgroup requires macOS 26.0 or later");
                return nil;
            }
        }
        if (optimize_persistent != 0) {
            bool applied = false;
            if (@available(macOS 27.0, *)) {
                if ([desc respondsToSelector:@selector(setOptimizeForPersistentKernel:)]) {
                    desc.optimizeForPersistentKernel = YES;
                    applied = true;
                }
            }
            if (!applied) {
                bm_set_err("optimizeForPersistentKernel requires macOS 27.0 or later");
                return nil;
            }
        }
        if (archive != nil) {
            if (archive.device != dev) {
                bm_set_err("binary archive belongs to a different Metal device");
                return nil;
            }
            desc.binaryArchives = @[archive];
        }
        MTLComputePipelineDescriptor *out = desc;
        desc = nil;
        return out;
    } @finally {
        bm_release_nothrow(desc);
    }
}

uint64_t bm_new_compute_pipeline_cached(
    uint64_t dev_h,
    uint64_t func_h,
    int32_t tg_mult_of_simd,
    uint64_t max_threads_per_tg,
    uint64_t req_tx,
    uint64_t req_ty,
    uint64_t req_tz,
    int32_t optimize_persistent,
    int32_t support_icb,
    int32_t support_indirect,
    const uint8_t *label,
    size_t label_len,
    uint64_t archive_h
) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id<MTLFunction> f = nil;
    BmBinaryArchive *arch = nil;
    MTLComputePipelineDescriptor *desc = nil;
    id<MTLComputePipelineState> pso = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) goto done;
        f = bm_get_handle(func_h, BM_KIND_FUNCTION, NULL, NULL);
        if (f == nil) goto done;
        if (archive_h != 0) {
            arch = bm_get_binary_archive(archive_h);
            if (arch == nil) goto done;
        }
        desc = bm_build_compute_pso_desc(
            d, f, tg_mult_of_simd, max_threads_per_tg,
            req_tx, req_ty, req_tz, optimize_persistent,
            support_icb, support_indirect, label, label_len,
            (arch != nil) ? arch->_archive : nil
        );
        if (desc == nil) goto done;
        NSError *err = nil;
        if (arch != nil) {
            pthread_mutex_lock(&arch->_mu);
            @try {
                pso = [d newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
            } @finally {
                pthread_mutex_unlock(&arch->_mu);
            }
        } else {
            pso = [d newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
        }
        if (pso == nil) {
            bm_set_nserror("newComputePipelineStateWithDescriptor failed", err);
            goto done;
        }
        uint8_t pso_flags = 0;
        if (tg_mult_of_simd != 0) {
            pso_flags |= BM_PSO_FLAG_TG_MULT_SIMD;
        }
        if (optimize_persistent != 0) {
            pso_flags |= BM_PSO_FLAG_PERSISTENT;
        }
        ret = bm_alloc_handle_ex(pso, BM_KIND_COMPUTE_PSO, 0, pso_flags, 0, 0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(pso);
        bm_release_nothrow(desc);
        bm_release_nothrow(arch);
        bm_release_nothrow(f);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_new_compute_pipeline_ex(
    uint64_t dev_h,
    uint64_t func_h,
    int32_t tg_mult_of_simd,
    uint64_t max_threads_per_tg,
    uint64_t req_tx,
    uint64_t req_ty,
    uint64_t req_tz,
    int32_t optimize_persistent,
    int32_t support_icb,
    int32_t support_indirect,
    const uint8_t *label,
    size_t label_len
) {
    return bm_new_compute_pipeline_cached(
        dev_h, func_h, tg_mult_of_simd, max_threads_per_tg,
        req_tx, req_ty, req_tz, optimize_persistent,
        support_icb, support_indirect, label, label_len, 0
    );
}

uint64_t bm_new_binary_archive(uint64_t dev_h, const uint8_t *path, size_t path_len) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    MTLBinaryArchiveDescriptor *bad = nil;
    id<MTLBinaryArchive> raw_arch = nil;
    BmBinaryArchive *arch = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) goto done;
        bad = [[MTLBinaryArchiveDescriptor alloc] init];
        if (bad == nil) {
            bm_set_err("MTLBinaryArchiveDescriptor alloc/init returned nil");
            goto done;
        }
        if (path_len > 0) {
            NSString *ns_path = bm_nsstring_from_utf8(path, path_len, "binary archive path", false);
            if (ns_path == nil) goto done;
            NSURL *url = [NSURL fileURLWithPath:ns_path];
            if (url == nil) {
                bm_set_err("invalid binary archive file path");
                goto done;
            }
            bad.url = url;
        } else {
            bad.url = nil;
        }
        NSError *err = nil;
        raw_arch = [d newBinaryArchiveWithDescriptor:bad error:&err];
        if (raw_arch == nil) {
            bm_set_nserror("newBinaryArchiveWithDescriptor failed", err);
            goto done;
        }
        arch = [[BmBinaryArchive alloc] initWithArchive:raw_arch];
        if (arch == nil) {
            if (g_bm_err[0] == '\0') {
                bm_set_err("out of memory allocating binary archive wrapper");
            }
            goto done;
        }
        ret = bm_alloc_handle(arch, BM_KIND_BINARY_ARCHIVE, 0, 0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(arch);
        bm_release_nothrow(raw_arch);
        bm_release_nothrow(bad);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_binary_archive_add_compute_pso_ex(
    uint64_t arch_h,
    uint64_t func_h,
    int32_t tg_mult_of_simd,
    uint64_t max_threads_per_tg,
    uint64_t req_tx,
    uint64_t req_ty,
    uint64_t req_tz,
    int32_t optimize_persistent,
    int32_t support_icb,
    int32_t support_indirect,
    const uint8_t *label,
    size_t label_len
) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    BmBinaryArchive *arch = nil;
    id<MTLFunction> f = nil;
    MTLComputePipelineDescriptor *desc = nil;
    @try {
        bm_clear_err();
        arch = bm_get_binary_archive(arch_h);
        if (arch == nil) goto done;
        f = bm_get_handle(func_h, BM_KIND_FUNCTION, NULL, NULL);
        if (f == nil) goto done;
        id<MTLDevice> dev = arch->_archive.device;
        if (dev == nil) {
            bm_set_err("binary archive has no associated device");
            goto done;
        }
        desc = bm_build_compute_pso_desc(
            dev, f, tg_mult_of_simd, max_threads_per_tg,
            req_tx, req_ty, req_tz, optimize_persistent,
            support_icb, support_indirect, label, label_len, nil
        );
        if (desc == nil) goto done;
        NSError *err = nil;
        BOOL ok = NO;
        pthread_mutex_lock(&arch->_mu);
        @try {
            ok = [arch->_archive addComputePipelineFunctionsWithDescriptor:desc error:&err];
        } @finally {
            pthread_mutex_unlock(&arch->_mu);
        }
        if (!ok) {
            bm_set_nserror("addComputePipelineFunctionsWithDescriptor failed", err);
            goto done;
        }
        ret = 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(desc);
        bm_release_nothrow(f);
        bm_release_nothrow(arch);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_binary_archive_add_compute_pso(uint64_t arch_h, uint64_t func_h) {
    return bm_binary_archive_add_compute_pso_ex(arch_h, func_h, 0, 0, 0, 0, 0, 0, 0, 0, NULL, 0);
}

int32_t bm_binary_archive_serialize(uint64_t arch_h, const uint8_t *path, size_t path_len) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    BmBinaryArchive *arch = nil;
    @try {
        bm_clear_err();
        arch = bm_get_binary_archive(arch_h);
        if (arch == nil) goto done;
        if (path_len == 0) {
            bm_set_err("binary archive serialize path is empty");
            goto done;
        }
        NSString *ns_path = bm_nsstring_from_utf8(path, path_len, "binary archive path", false);
        if (ns_path == nil) goto done;
        NSURL *url = [NSURL fileURLWithPath:ns_path];
        if (url == nil) {
            bm_set_err("invalid binary archive file path");
            goto done;
        }
        NSError *err = nil;
        BOOL ok = NO;
        pthread_mutex_lock(&arch->_mu);
        @try {
            ok = [arch->_archive serializeToURL:url error:&err];
        } @finally {
            pthread_mutex_unlock(&arch->_mu);
        }
        if (!ok) {
            bm_set_nserror("MTLBinaryArchive serializeToURL failed", err);
            goto done;
        }
        ret = 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(arch);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_device_new_compute_icb(
    uint64_t dev_h,
    uint64_t max_cmds,
    int32_t inherit_pso,
    int32_t inherit_bufs,
    uint64_t max_kbufs
) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    MTLIndirectCommandBufferDescriptor *desc = nil;
    id<MTLIndirectCommandBuffer> icb = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) goto done;
        if (max_cmds == 0 || max_cmds > 1048576u) {
            bm_set_err("compute ICB max_cmds %llu out of valid range (1..=1048576)", (unsigned long long)max_cmds);
            goto done;
        }
        if (max_kbufs > 31u) {
            bm_set_err("compute ICB max_kbufs %llu exceeds limit 31", (unsigned long long)max_kbufs);
            goto done;
        }
        if (inherit_bufs != 0 && max_kbufs != 0) {
            bm_set_err("compute ICB max_kbufs must be 0 when inherit_buffers is enabled");
            goto done;
        }
        desc = [[MTLIndirectCommandBufferDescriptor alloc] init];
        if (desc == nil) {
            bm_set_err("MTLIndirectCommandBufferDescriptor alloc/init returned nil");
            goto done;
        }
        desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
        desc.inheritPipelineState = (inherit_pso != 0) ? YES : NO;
        desc.inheritBuffers = (inherit_bufs != 0) ? YES : NO;
        desc.maxKernelBufferBindCount = (NSUInteger)max_kbufs;
        icb = [d newIndirectCommandBufferWithDescriptor:desc
                                        maxCommandCount:(NSUInteger)max_cmds
                                                options:MTLResourceStorageModeShared];
        if (icb == nil) {
            bm_set_err("newIndirectCommandBufferWithDescriptor returned nil");
            goto done;
        }
        ret = bm_alloc_handle_ex(
            icb,
            BM_KIND_ICB,
            (inherit_pso != 0) ? 1u : 0u,
            (inherit_bufs != 0) ? 1u : 0u,
            0u,
            (uint64_t)MTLIndirectCommandTypeConcurrentDispatch
        );
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(icb);
        bm_release_nothrow(desc);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

// 4. Persistent ResidencySet attachment on queues

int32_t bm_queue4_add_residency_set(uint64_t q4_h, uint64_t rs_h) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    BmQueue4 *q4 = nil;
    id rs = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 26.0, *)) {
            q4 = bm_get_queue4(q4_h);
            if (q4 == nil) goto done;
            rs = bm_get_handle(rs_h, BM_KIND_RESIDENCY_SET, NULL, NULL);
            if (rs == nil) goto done;
            id<MTL4CommandQueue> q4_t = (id<MTL4CommandQueue>)q4->_queue;
            id<MTLResidencySet> rs_t = (id<MTLResidencySet>)rs;
            if (q4_t.device != rs_t.device) {
                bm_set_err("Metal 4 command queue and residency set must belong to the same device");
                goto done;
            }
            if (![q4_t respondsToSelector:@selector(addResidencySet:)]) {
                bm_set_err("MTL4CommandQueue addResidencySet is not supported");
                goto done;
            }
            pthread_mutex_lock(&g_rs_mu);
            @try {
                pthread_mutex_lock(&q4->_mu);
                @try {
                    [q4_t addResidencySet:rs_t];
                } @finally {
                    pthread_mutex_unlock(&q4->_mu);
                }
            } @finally {
                pthread_mutex_unlock(&g_rs_mu);
            }
            ret = 0;
        } else {
            bm_set_err("MTL4CommandQueue requires macOS 26.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(rs);
        bm_release_nothrow(q4);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_queue4_remove_residency_set(uint64_t q4_h, uint64_t rs_h) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    BmQueue4 *q4 = nil;
    id rs = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 26.0, *)) {
            q4 = bm_get_queue4(q4_h);
            if (q4 == nil) goto done;
            rs = bm_get_handle(rs_h, BM_KIND_RESIDENCY_SET, NULL, NULL);
            if (rs == nil) goto done;
            id<MTL4CommandQueue> q4_t = (id<MTL4CommandQueue>)q4->_queue;
            id<MTLResidencySet> rs_t = (id<MTLResidencySet>)rs;
            if (q4_t.device != rs_t.device) {
                bm_set_err("Metal 4 command queue and residency set must belong to the same device");
                goto done;
            }
            if (![q4_t respondsToSelector:@selector(removeResidencySet:)]) {
                bm_set_err("MTL4CommandQueue removeResidencySet is not supported");
                goto done;
            }
            pthread_mutex_lock(&g_rs_mu);
            @try {
                pthread_mutex_lock(&q4->_mu);
                @try {
                    [q4_t removeResidencySet:rs_t];
                } @finally {
                    pthread_mutex_unlock(&q4->_mu);
                }
            } @finally {
                pthread_mutex_unlock(&g_rs_mu);
            }
            ret = 0;
        } else {
            bm_set_err("MTL4CommandQueue requires macOS 26.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(rs);
        bm_release_nothrow(q4);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_queue_add_residency_set(uint64_t q_h, uint64_t rs_h) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLCommandQueue> q = nil;
    id rs = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 15.0, *)) {
            q = bm_get_handle(q_h, BM_KIND_QUEUE, NULL, NULL);
            if (q == nil) goto done;
            rs = bm_get_handle(rs_h, BM_KIND_RESIDENCY_SET, NULL, NULL);
            if (rs == nil) goto done;
            id<MTLResidencySet> rs_t = (id<MTLResidencySet>)rs;
            if (q.device != rs_t.device) {
                bm_set_err("command queue and residency set must belong to the same device");
                goto done;
            }
            if (![q respondsToSelector:@selector(addResidencySet:)]) {
                bm_set_err("MTLCommandQueue addResidencySet is not supported");
                goto done;
            }
            pthread_mutex_lock(&g_rs_mu);
            @try {
                [q addResidencySet:rs_t];
            } @finally {
                pthread_mutex_unlock(&g_rs_mu);
            }
            ret = 0;
        } else {
            bm_set_err("MTLResidencySet requires macOS 15.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(rs);
        bm_release_nothrow(q);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_queue_remove_residency_set(uint64_t q_h, uint64_t rs_h) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLCommandQueue> q = nil;
    id rs = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 15.0, *)) {
            q = bm_get_handle(q_h, BM_KIND_QUEUE, NULL, NULL);
            if (q == nil) goto done;
            rs = bm_get_handle(rs_h, BM_KIND_RESIDENCY_SET, NULL, NULL);
            if (rs == nil) goto done;
            id<MTLResidencySet> rs_t = (id<MTLResidencySet>)rs;
            if (q.device != rs_t.device) {
                bm_set_err("command queue and residency set must belong to the same device");
                goto done;
            }
            if (![q respondsToSelector:@selector(removeResidencySet:)]) {
                bm_set_err("MTLCommandQueue removeResidencySet is not supported");
                goto done;
            }
            pthread_mutex_lock(&g_rs_mu);
            @try {
                [q removeResidencySet:rs_t];
            } @finally {
                pthread_mutex_unlock(&g_rs_mu);
            }
            ret = 0;
        } else {
            bm_set_err("MTLResidencySet requires macOS 15.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(rs);
        bm_release_nothrow(q);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

// 5. SharedEvent

uint64_t bm_device_new_shared_event(uint64_t dev_h, uint64_t initial_value) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id<MTLSharedEvent> ev = nil;
    @try {
        bm_clear_err();
        d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
        if (d == nil) goto done;
        ev = [d newSharedEvent];
        if (ev == nil) {
            bm_set_err("newSharedEvent returned nil");
            goto done;
        }
        if (initial_value != 0) {
            ev.signaledValue = initial_value;
        }
        ret = bm_alloc_handle(ev, BM_KIND_SHARED_EVENT, 0, 0);
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(ev);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_shared_event_signaled_value(uint64_t ev_h) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLSharedEvent> ev = nil;
    @try {
        bm_clear_err();
        ev = bm_get_handle(ev_h, BM_KIND_SHARED_EVENT, NULL, NULL);
        if (ev == nil) goto done;
        ret = ev.signaledValue;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(ev);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_shared_event_set_value(uint64_t ev_h, uint64_t value) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLSharedEvent> ev = nil;
    @try {
        bm_clear_err();
        ev = bm_get_handle(ev_h, BM_KIND_SHARED_EVENT, NULL, NULL);
        if (ev == nil) goto done;
        ev.signaledValue = value;
        ret = 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(ev);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_shared_event_wait(uint64_t ev_h, uint64_t value, uint64_t timeout_ms) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLSharedEvent> ev = nil;
    @try {
        bm_clear_err();
        ev = bm_get_handle(ev_h, BM_KIND_SHARED_EVENT, NULL, NULL);
        if (ev == nil) goto done;
        if (ev.signaledValue >= value) {
            ret = 0;
            goto done;
        }
        if (timeout_ms == 0) {
            ret = 1;
            goto done;
        }
        ret = [ev waitUntilSignaledValue:value timeoutMS:timeout_ms] ? 0 : 1;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(ev);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

// 6. CounterHeap (Metal 4 timestamp profiling)

uint64_t bm_device_new_timestamp_counter_heap(uint64_t dev_h, uint64_t count) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    id desc = nil;
    id heap = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 26.0, *)) {
            d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
            if (d == nil) goto done;
            if (![d supportsFamily:(MTLGPUFamily)5002] ||
                ![d respondsToSelector:@selector(newCounterHeapWithDescriptor:error:)]) {
                bm_set_err("device does not support Metal 4 MTL4CounterHeap");
                goto done;
            }
            if (count == 0 || count > 1048576u) {
                bm_set_err("counter heap count %llu out of valid range (1..=1048576)", (unsigned long long)count);
                goto done;
            }
            MTL4CounterHeapDescriptor *desc_t = [[MTL4CounterHeapDescriptor alloc] init];
            desc = desc_t;
            if (desc_t == nil) {
                bm_set_err("MTL4CounterHeapDescriptor alloc/init returned nil");
                goto done;
            }
            desc_t.type = MTL4CounterHeapTypeTimestamp;
            desc_t.count = (NSUInteger)count;
            NSError *err = nil;
            heap = [d newCounterHeapWithDescriptor:desc_t error:&err];
            if (heap == nil) {
                bm_set_nserror("newCounterHeapWithDescriptor failed", err);
                goto done;
            }
            ret = bm_alloc_handle(heap, BM_KIND_COUNTER_HEAP, 0, d.registryID);
        } else {
            bm_set_err("MTL4CounterHeap requires macOS 26.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(heap);
        bm_release_nothrow(desc);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

uint64_t bm_counter_heap_count(uint64_t heap_h) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id heap = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 26.0, *)) {
            heap = bm_get_handle(heap_h, BM_KIND_COUNTER_HEAP, NULL, NULL);
            if (heap == nil) goto done;
            ret = (uint64_t)[(id<MTL4CounterHeap>)heap count];
        } else {
            bm_set_err("MTL4CounterHeap requires macOS 26.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(heap);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_counter_heap_resolve_timestamps(
    uint64_t heap_h,
    uint64_t start,
    uint64_t count,
    uint64_t *out_ticks,
    size_t out_ticks_len
) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id heap = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 26.0, *)) {
            heap = bm_get_handle(heap_h, BM_KIND_COUNTER_HEAP, NULL, NULL);
            if (heap == nil) goto done;
            id<MTL4CounterHeap> h_t = (id<MTL4CounterHeap>)heap;
            uint64_t total = (uint64_t)h_t.count;
            if (start > total || count > total - start) {
                bm_set_err(
                    "counter heap resolve range (%llu..+%llu) out of bounds for count %llu",
                    (unsigned long long)start, (unsigned long long)count, (unsigned long long)total
                );
                goto done;
            }
            if ((uint64_t)out_ticks_len < count) {
                bm_set_err(
                    "counter heap output slice length %zu is smaller than count %llu",
                    out_ticks_len, (unsigned long long)count
                );
                goto done;
            }
            if (count == 0) {
                ret = 0;
                goto done;
            }
            if (out_ticks == NULL) {
                bm_set_err("counter heap output pointer is NULL with non-zero count %llu", (unsigned long long)count);
                goto done;
            }
            if (count > SIZE_MAX / sizeof(MTL4TimestampHeapEntry)) {
                bm_set_err("counter heap resolve byte size overflow");
                goto done;
            }
            NSData *data = [h_t resolveCounterRange:NSMakeRange((NSUInteger)start, (NSUInteger)count)];
            if (data == nil) {
                bm_set_err("MTL4CounterHeap resolveCounterRange returned nil");
                goto done;
            }
            size_t needed = (size_t)count * sizeof(MTL4TimestampHeapEntry);
            if ((size_t)data.length < needed || data.bytes == NULL) {
                bm_set_err(
                    "MTL4CounterHeap resolveCounterRange returned insufficient data (%lu < %zu)",
                    (unsigned long)data.length, needed
                );
                goto done;
            }
            const uint8_t *raw = (const uint8_t *)data.bytes;
            for (uint64_t i = 0; i < count; i++) {
                MTL4TimestampHeapEntry entry;
                memcpy(&entry, raw + (size_t)i * sizeof(entry), sizeof(entry));
                out_ticks[i] = entry.timestamp;
            }
            ret = 0;
        } else {
            bm_set_err("MTL4CounterHeap requires macOS 26.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        bm_release_nothrow(heap);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

// 7. Batched ComputePass (classic & Metal 4) + reusable ComputeContext4

#define BM_COP_STRIDE 8u
#define BM_COP_MAX_OPS 65536u
#define BM_COP_MAX_INLINE_BYTES 4096u

#define BM_COMPUTE_FLAG_CONCURRENT 1ULL
#define BM_COMPUTE_FLAG_ASYNC 2ULL
#define BM_COMPUTE_FLAG_NO_AUTO_RESIDENCY 4ULL

// Holds strong MRC references to every object touched by an in-flight async Metal 4 commit.
@interface BmAsyncRetainBox : NSObject {
    id *_items;
    size_t _len;
}
- (nullable instancetype)initWithPool:(const BmObjPool *)pool
                               extras:(id const *)extras
                           extraCount:(size_t)extraCount;
@end

@implementation BmAsyncRetainBox

- (nullable instancetype)initWithPool:(const BmObjPool *)pool
                               extras:(id const *)extras
                           extraCount:(size_t)extraCount {
    self = [super init];
    if (self == nil) {
        return nil;
    }
    size_t n_pool = (pool != NULL) ? pool->len : 0;
    size_t total = n_pool;
    for (size_t i = 0; i < extraCount; i++) {
        if (extras != NULL && extras[i] != nil) {
            if (total == SIZE_MAX) {
                [self release];
                return nil;
            }
            total += 1;
        }
    }
    if (total > 0) {
        if (total > SIZE_MAX / sizeof(id)) {
            [self release];
            return nil;
        }
        _items = (id *)calloc(total, sizeof(id));
        if (_items == NULL) {
            [self release];
            return nil;
        }
        @try {
            for (size_t i = 0; i < n_pool; i++) {
                id obj = pool->items[i];
                if (obj != nil) {
                    _items[_len] = [obj retain];
                    _len += 1;
                }
            }
            for (size_t i = 0; i < extraCount; i++) {
                id obj = (extras != NULL) ? extras[i] : nil;
                if (obj != nil) {
                    _items[_len] = [obj retain];
                    _len += 1;
                }
            }
        } @catch (id ex) {
            (void)ex;
            bm_release_nothrow(self);
            @throw;
        }
    }
    return self;
}

- (void)dealloc {
    if (_items != NULL) {
        for (size_t i = 0; i < _len; i++) {
            id obj = _items[i];
            _items[i] = nil;
            bm_release_nothrow(obj);
        }
        free(_items);
        _items = NULL;
    }
    _len = 0;
    [super dealloc];
}

@end

// Reusable Metal 4 compute submission context (zero per-pass Metal allocations in steady state).
@interface BmComputeContext4 : NSObject {
    @public
    pthread_mutex_t _mu;
    BOOL _muInit;
    id<MTLDevice> _device;
    id _allocator;     // id<MTL4CommandAllocator>
    id _cmdBuf;        // id<MTL4CommandBuffer>
    id _argTable;      // id<MTL4ArgumentTable>
    id<MTLBuffer> _stagingBuf;
    id _stagingRs;     // id<MTLResidencySet>
    BOOL _stagingRsReady;
    id _autoRs;        // id<MTLResidencySet>
    uint64_t _maxBuffers;
    uint64_t _maxTextures;
    uint64_t _maxSamplers;
    BOOL _hasEncodedOnce;
    BOOL _poisoned;
    uint32_t _dirtyBufs;
    uint64_t _dirtyTexs[2];
    BmCommitFeedback *_pendingFb;
    id<MTLSharedEvent> _pendingEv;
    uint64_t _pendingVal;
}
- (nullable instancetype)initWithDevice:(id<MTLDevice>)dev
                             maxBuffers:(uint64_t)maxBufs
                            maxTextures:(uint64_t)maxTexs
                            maxSamplers:(uint64_t)maxSamps;
- (BOOL)ensureStagingBytes:(uint64_t)needed;
- (BOOL)ensureAutoResidencyCapacity:(size_t)cap;
@end

@implementation BmComputeContext4

- (nullable instancetype)initWithDevice:(id<MTLDevice>)dev
                             maxBuffers:(uint64_t)maxBufs
                            maxTextures:(uint64_t)maxTexs
                            maxSamplers:(uint64_t)maxSamps {
    self = [super init];
    if (self == nil) {
        return nil;
    }
    if (pthread_mutex_init(&_mu, NULL) != 0) {
        [self release];
        bm_set_err("failed to initialize ComputeContext4 mutex");
        return nil;
    }
    _muInit = YES;
    id atd = nil;
    @try {
        _device = [dev retain];
        _maxBuffers = maxBufs;
        _maxTextures = maxTexs;
        _maxSamplers = maxSamps;
        if (@available(macOS 26.0, *)) {
            _allocator = [dev newCommandAllocator];
            if (_allocator == nil) {
                bm_set_err("newCommandAllocator returned nil");
                [self release];
                return nil;
            }
            _cmdBuf = [dev newCommandBuffer];
            if (_cmdBuf == nil) {
                bm_set_err("MTLDevice newCommandBuffer returned nil");
                [self release];
                return nil;
            }
            if ((maxBufs | maxTexs | maxSamps) > 0) {
                MTL4ArgumentTableDescriptor *atd_t = [[MTL4ArgumentTableDescriptor alloc] init];
                atd = atd_t;
                if (atd_t == nil) {
                    bm_set_err("MTL4ArgumentTableDescriptor alloc/init returned nil");
                    [self release];
                    return nil;
                }
                atd_t.maxBufferBindCount = (NSUInteger)maxBufs;
                atd_t.maxTextureBindCount = (NSUInteger)maxTexs;
                atd_t.maxSamplerStateBindCount = (NSUInteger)maxSamps;
                atd_t.initializeBindings = YES;
                NSError *err = nil;
                _argTable = [dev newArgumentTableWithDescriptor:atd_t error:&err];
                bm_release_nothrow(atd);
                atd = nil;
                if (_argTable == nil) {
                    bm_set_nserror("newArgumentTableWithDescriptor failed", err);
                    [self release];
                    return nil;
                }
            }
        } else {
            bm_set_err("ComputeContext4 requires macOS 26.0 or later");
            [self release];
            return nil;
        }
    } @catch (id ex) {
        (void)ex;
        bm_release_nothrow(atd);
        bm_release_nothrow(self);
        @throw;
    }
    return self;
}

- (BOOL)ensureStagingBytes:(uint64_t)needed {
    if (needed == 0) {
        return YES;
    }
    if (_stagingBuf != nil && (uint64_t)_stagingBuf.length >= needed && _stagingRsReady) {
        return YES;
    }
    uint64_t max_len = (uint64_t)_device.maxBufferLength;
    if (needed > max_len) {
        bm_set_err(
            "compute pass inline_bytes total %llu exceeds device maxBufferLength %llu",
            (unsigned long long)needed, (unsigned long long)max_len
        );
        return NO;
    }
    uint64_t cap = (_stagingBuf != nil) ? (uint64_t)_stagingBuf.length : 4096u;
    if (cap < 4096u) cap = 4096u;
    if (cap > max_len) cap = max_len;
    while (cap < needed) {
        if (cap > max_len / 2u) {
            cap = max_len;
            break;
        }
        cap *= 2u;
    }
    id<MTLBuffer> nb = nil;
    id rsd = nil;
    id new_rs = nil;
    @try {
        nb = [_device newBufferWithLength:(NSUInteger)cap options:MTLResourceStorageModeShared];
        if (nb == nil) {
            bm_set_err("failed to allocate compute staging buffer (%llu bytes)", (unsigned long long)cap);
            return NO;
        }
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> srs = (id<MTLResidencySet>)_stagingRs;
            if (srs == nil) {
                MTLResidencySetDescriptor *rsd_t = [[MTLResidencySetDescriptor alloc] init];
                rsd = rsd_t;
                if (rsd_t == nil) {
                    bm_set_err("MTLResidencySetDescriptor alloc/init returned nil");
                    return NO;
                }
                rsd_t.initialCapacity = 1;
                NSError *err = nil;
                srs = [_device newResidencySetWithDescriptor:rsd_t error:&err];
                bm_release_nothrow(rsd);
                rsd = nil;
                if (srs == nil) {
                    bm_set_nserror("newResidencySetWithDescriptor failed for staging buffer", err);
                    return NO;
                }
                new_rs = srs;
            }
            _stagingRsReady = NO;
            [srs removeAllAllocations];
            [srs addAllocation:nb];
            [srs commit];
            if (_stagingRs == nil && new_rs != nil) {
                _stagingRs = new_rs;
                new_rs = nil;
            }
        } else {
            bm_set_err("MTLResidencySet requires macOS 15.0 or later");
            return NO;
        }
        bm_release_nothrow(_stagingBuf);
        _stagingBuf = nb;
        nb = nil;
        _stagingRsReady = YES;
        return YES;
    } @finally {
        bm_release_nothrow(rsd);
        bm_release_nothrow(new_rs);
        bm_release_nothrow(nb);
    }
}

- (BOOL)ensureAutoResidencyCapacity:(size_t)cap {
    if (@available(macOS 15.0, *)) {
        if (_autoRs != nil) {
            return YES;
        }
        MTLResidencySetDescriptor *rsd = nil;
        @try {
            rsd = [[MTLResidencySetDescriptor alloc] init];
            if (rsd == nil) {
                bm_set_err("MTLResidencySetDescriptor alloc/init returned nil");
                return NO;
            }
            rsd.initialCapacity = (NSUInteger)(cap > 16u ? cap : 16u);
            NSError *err = nil;
            _autoRs = [_device newResidencySetWithDescriptor:rsd error:&err];
            if (_autoRs == nil) {
                bm_set_nserror("newResidencySetWithDescriptor failed", err);
                return NO;
            }
            return YES;
        } @finally {
            bm_release_nothrow(rsd);
        }
    }
    bm_set_err("MTLResidencySet requires macOS 15.0 or later");
    return NO;
}

- (void)dealloc {
    bool can_release = !_poisoned;
    if (can_release && _pendingEv != nil && _pendingEv.signaledValue < _pendingVal) {
        can_release = false;
    }
    if (can_release && _pendingFb != nil && ![_pendingFb isDone]) {
        can_release = false;
    }
    BmCommitFeedback *pfb = _pendingFb; _pendingFb = nil;
    id<MTLSharedEvent> pev = _pendingEv; _pendingEv = nil;
    id auto_rs = _autoRs; _autoRs = nil;
    id staging_rs = _stagingRs; _stagingRs = nil;
    id<MTLBuffer> staging_buf = _stagingBuf; _stagingBuf = nil;
    id arg_table = _argTable; _argTable = nil;
    id cmd_buf = _cmdBuf; _cmdBuf = nil;
    id alloc = _allocator; _allocator = nil;
    id<MTLDevice> dev = _device; _device = nil;
    bm_release_inflight_nothrow(can_release, pfb);
    bm_release_inflight_nothrow(can_release, pev);
    bm_release_inflight_nothrow(can_release, auto_rs);
    bm_release_inflight_nothrow(can_release, staging_rs);
    bm_release_inflight_nothrow(can_release, staging_buf);
    bm_release_inflight_nothrow(can_release, arg_table);
    bm_release_inflight_nothrow(can_release, cmd_buf);
    bm_release_inflight_nothrow(can_release, alloc);
    bm_release_inflight_nothrow(can_release, dev);
    if (_muInit) {
        pthread_mutex_destroy(&_mu);
        _muInit = NO;
    }
    [super dealloc];
}

@end

uint64_t bm_device_new_compute_ctx4(
    uint64_t dev_h,
    uint64_t max_buffers,
    uint64_t max_textures,
    uint64_t max_samplers
) {
    void *pool = objc_autoreleasePoolPush();
    uint64_t ret = 0;
    id<MTLDevice> d = nil;
    BmComputeContext4 *ctx = nil;
    @try {
        bm_clear_err();
        if (@available(macOS 26.0, *)) {
            d = bm_get_handle(dev_h, BM_KIND_DEVICE, NULL, NULL);
            if (d == nil) goto done;
            if (![d supportsFamily:(MTLGPUFamily)5002]) {
                bm_set_err("device does not support MTLGPUFamilyMetal4");
                goto done;
            }
            if (max_buffers > 31u) {
                bm_set_err("ComputeContext4 max_buffers %llu exceeds Metal 4 limit 31", (unsigned long long)max_buffers);
                goto done;
            }
            if (max_textures > 128u) {
                bm_set_err("ComputeContext4 max_textures %llu exceeds Metal 4 limit 128", (unsigned long long)max_textures);
                goto done;
            }
            if (max_samplers > 16u) {
                bm_set_err("ComputeContext4 max_samplers %llu exceeds Metal 4 limit 16", (unsigned long long)max_samplers);
                goto done;
            }
            ctx = [[BmComputeContext4 alloc] initWithDevice:d
                                                 maxBuffers:max_buffers
                                                maxTextures:max_textures
                                                maxSamplers:max_samplers];
            if (ctx == nil) goto done;
            ret = bm_alloc_handle(ctx, BM_KIND_COMPUTE_CTX4, 0, 0);
        } else {
            bm_set_err("ComputeContext4 requires macOS 26.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = 0;
    } @finally {
        bm_release_nothrow(ctx);
        bm_release_nothrow(d);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

typedef struct {
    uint64_t opcode;
    uint64_t a[7];
    id obj;        // non-owning; owned by BmComputePassPlan.retained
    id obj2;       // non-owning (dst buffer for BLIT_COPY)
    BmKind kind;
    uint64_t staging_off;
} BmDecodedComputeOp;

typedef struct {
    BmObjPool retained;
    BmDecodedComputeOp *dops;
    size_t op_count;
    size_t total_allocs;
    uint64_t staging_bytes;
    bool has_buf_or_ten;
    size_t max_buf_slot_used;
    bool has_tex;
    size_t max_tex_slot_used;
    bool has_gpu_work;
} BmComputePassPlan;

static void bm_free_compute_pass(BmComputePassPlan *plan, bool can_release) {
    free(plan->dops);
    plan->dops = NULL;
    plan->op_count = 0;
    bm_obj_pool_drain(&plan->retained, can_release);
}

// Validates threadgroup dimensions and memory against device & pipeline constraints.
// When BM_PSO_FLAG_TG_MULT_SIMD is set, enforces (tx * ty * tz) % threadExecutionWidth == 0;
// non-uniform `dispatch_threads` callers remain responsible for matching grid dimensions if
// avoiding partial edge threadgroups (matching existing non-uniform dispatch behavior).
static bool bm_validate_compute_tg(
    size_t op_idx,
    id<MTLComputePipelineState> pso,
    uint8_t pso_flags,
    MTLSize max_tg_dims,
    uint64_t max_tg_mem,
    uint64_t active_dyn_tg_mem,
    uint64_t tx,
    uint64_t ty,
    uint64_t tz
) {
    if (pso == nil) {
        bm_set_err("compute op[%zu] dispatch requires an active ComputePipeline", op_idx);
        return false;
    }
    if (tx == 0 || ty == 0 || tz == 0) {
        bm_set_err("compute op[%zu] threadgroup dimensions must all be greater than zero", op_idx);
        return false;
    }
    if (tx > (uint64_t)UINT32_MAX || ty > (uint64_t)UINT32_MAX || tz > (uint64_t)UINT32_MAX) {
        bm_set_err("compute op[%zu] threadgroup dimensions exceed UINT32_MAX", op_idx);
        return false;
    }
    if (tx > (uint64_t)max_tg_dims.width ||
        ty > (uint64_t)max_tg_dims.height ||
        tz > (uint64_t)max_tg_dims.depth) {
        bm_set_err(
            "compute op[%zu] threadgroup (%llu,%llu,%llu) exceeds device maxThreadsPerThreadgroup (%lu,%lu,%lu)",
            op_idx, (unsigned long long)tx, (unsigned long long)ty, (unsigned long long)tz,
            (unsigned long)max_tg_dims.width, (unsigned long)max_tg_dims.height, (unsigned long)max_tg_dims.depth
        );
        return false;
    }
    uint64_t max_threads = (uint64_t)pso.maxTotalThreadsPerThreadgroup;
    if (max_threads == 0 || tx > max_threads || ty > max_threads / tx || tz > max_threads / (tx * ty)) {
        bm_set_err(
            "compute op[%zu] threadgroup (%llu,%llu,%llu) exceeds maxTotalThreadsPerThreadgroup (%llu)",
            op_idx, (unsigned long long)tx, (unsigned long long)ty, (unsigned long long)tz,
            (unsigned long long)max_threads
        );
        return false;
    }
    uint64_t static_tg = (uint64_t)pso.staticThreadgroupMemoryLength;
    if (static_tg > max_tg_mem || active_dyn_tg_mem > max_tg_mem - static_tg) {
        bm_set_err(
            "compute op[%zu] static (%llu) + dynamic (%llu) threadgroup memory exceeds device limit %llu",
            op_idx, (unsigned long long)static_tg, (unsigned long long)active_dyn_tg_mem, (unsigned long long)max_tg_mem
        );
        return false;
    }
    if (@available(macOS 26.0, *)) {
        if ([pso respondsToSelector:@selector(requiredThreadsPerThreadgroup)]) {
            MTLSize req = pso.requiredThreadsPerThreadgroup;
            if ((req.width | req.height | req.depth) != 0) {
                if (tx != (uint64_t)req.width || ty != (uint64_t)req.height || tz != (uint64_t)req.depth) {
                    bm_set_err(
                        "compute op[%zu] threadgroup (%llu,%llu,%llu) must match requiredThreadsPerThreadgroup (%lu,%lu,%lu)",
                        op_idx, (unsigned long long)tx, (unsigned long long)ty, (unsigned long long)tz,
                        (unsigned long)req.width, (unsigned long)req.height, (unsigned long)req.depth
                    );
                    return false;
                }
            }
        }
    }
    if ((pso_flags & BM_PSO_FLAG_TG_MULT_SIMD) != 0) {
        uint64_t simd_w = (uint64_t)pso.threadExecutionWidth;
        uint64_t tg_total = tx * ty * tz;
        if (simd_w > 0 && (tg_total % simd_w) != 0) {
            bm_set_err(
                "compute op[%zu] threadgroup total (%llu = %llu*%llu*%llu) must be a multiple of threadExecutionWidth (%llu)",
                op_idx, (unsigned long long)tg_total,
                (unsigned long long)tx, (unsigned long long)ty, (unsigned long long)tz,
                (unsigned long long)simd_w
            );
            return false;
        }
    }
    return true;
}

static bool bm_prepare_compute_pass(
    id<MTLDevice> dev,
    bool is_metal4,
    uint64_t max_buf_slots,
    uint64_t max_tex_slots,
    const uint64_t *ops,
    size_t ops_len,
    const uint8_t *inline_bytes,
    size_t inline_bytes_len,
    BmComputePassPlan *plan
) {
    memset(plan, 0, sizeof(*plan));
    if (ops_len % BM_COP_STRIDE != 0) {
        bm_set_err("compute pass ops length %zu is not a multiple of stride %u", ops_len, BM_COP_STRIDE);
        return false;
    }
    if (ops_len > 0 && ops == NULL) {
        bm_set_err("compute pass ops pointer is NULL with non-zero length %zu", ops_len);
        return false;
    }
    if (inline_bytes_len > 0 && inline_bytes == NULL) {
        bm_set_err("compute pass inline_bytes pointer is NULL with non-zero length %zu", inline_bytes_len);
        return false;
    }
    size_t op_count = ops_len / BM_COP_STRIDE;
    if (op_count > BM_COP_MAX_OPS) {
        bm_set_err("compute pass op count %zu exceeds limit %u", op_count, BM_COP_MAX_OPS);
        return false;
    }
    if (op_count == 0) {
        return true;
    }
    plan->dops = (BmDecodedComputeOp *)calloc(op_count, sizeof(BmDecodedComputeOp));
    if (plan->dops == NULL) {
        bm_set_err("out of memory allocating decoded compute pass ops");
        return false;
    }
    plan->op_count = op_count;

    MTLSize max_tg_dims = dev.maxThreadsPerThreadgroup;
    uint64_t max_tg_mem = (uint64_t)dev.maxThreadgroupMemoryLength;
    uint64_t dev_reg_id = dev.registryID;
    uint64_t max_buf_len = (uint64_t)dev.maxBufferLength;
    id<MTLComputePipelineState> cur_pso = nil;
    uint8_t cur_pso_flags = 0;
    uint64_t tg_slot_len[31];
    memset(tg_slot_len, 0, sizeof(tg_slot_len));
    uint64_t active_dyn_tg_mem = 0;
    bool saw_signal = false;

    for (size_t i = 0; i < op_count; i++) {
        const uint64_t *raw = ops + i * BM_COP_STRIDE;
        uint64_t opcode = raw[0];
        BmDecodedComputeOp *dop = &plan->dops[i];
        dop->opcode = opcode;
        for (size_t k = 0; k < 7u; k++) {
            dop->a[k] = raw[k + 1u];
        }
        switch (opcode) {
            case 1: { // SET_PIPELINE(pso_h)
                uint8_t pso_flags = 0;
                id<MTLComputePipelineState> pso = bm_pool_get_handle_ex(&plan->retained, dop->a[0], BM_KIND_COMPUTE_PSO, NULL, &pso_flags, NULL);
                if (pso == nil) return false;
                if (pso.device != dev) {
                    bm_set_err("compute op[%zu] SetPipeline pipeline belongs to a different Metal device", i);
                    return false;
                }
                dop->obj = pso;
                dop->kind = BM_KIND_COMPUTE_PSO;
                cur_pso = pso;
                cur_pso_flags = pso_flags;
                break;
            }
            case 2: { // SET_BUFFER(slot, buf_h, offset)
                uint64_t slot = dop->a[0];
                uint64_t buf_h = dop->a[1];
                uint64_t off = dop->a[2];
                if (slot >= max_buf_slots) {
                    bm_set_err("compute op[%zu] SetBuffer slot %llu exceeds limit %llu", i, (unsigned long long)slot, (unsigned long long)max_buf_slots);
                    return false;
                }
                if (buf_h == 0) {
                    if (off != 0) {
                        bm_set_err("compute op[%zu] SetBuffer unbind (handle 0) requires offset 0", i);
                        return false;
                    }
                    dop->obj = nil;
                    dop->kind = BM_KIND_NONE;
                } else {
                    id<MTLBuffer> b = bm_pool_get_handle(&plan->retained, buf_h, BM_KIND_BUFFER, NULL);
                    if (b == nil) return false;
                    if (b.device != dev) {
                        bm_set_err("compute op[%zu] SetBuffer buffer belongs to a different Metal device", i);
                        return false;
                    }
                    if (b.storageMode == MTLStorageModeMemoryless) {
                        bm_set_err("compute op[%zu] SetBuffer cannot bind memoryless buffer", i);
                        return false;
                    }
                    if (off >= (uint64_t)b.length) {
                        bm_set_err(
                            "compute op[%zu] SetBuffer offset %llu out of bounds for buffer length %lu",
                            i, (unsigned long long)off, (unsigned long)b.length
                        );
                        return false;
                    }
                    if (off > UINT64_MAX - (uint64_t)b.gpuAddress) {
                        bm_set_err("compute op[%zu] SetBuffer gpuAddress + offset overflow", i);
                        return false;
                    }
                    dop->obj = b;
                    dop->kind = BM_KIND_BUFFER;
                    if (!bm_add_alloc_count(&plan->total_allocs, bm_count_allocations(b, BM_KIND_BUFFER))) return false;
                }
                plan->has_buf_or_ten = true;
                if ((size_t)slot > plan->max_buf_slot_used) plan->max_buf_slot_used = (size_t)slot;
                break;
            }
            case 3: { // SET_BYTES(slot, byte_off, byte_len)
                uint64_t slot = dop->a[0];
                uint64_t boff = dop->a[1];
                uint64_t blen = dop->a[2];
                if (slot >= max_buf_slots) {
                    bm_set_err("compute op[%zu] SetBytes slot %llu exceeds limit %llu", i, (unsigned long long)slot, (unsigned long long)max_buf_slots);
                    return false;
                }
                if (blen == 0 || blen > BM_COP_MAX_INLINE_BYTES) {
                    bm_set_err("compute op[%zu] SetBytes length %llu out of range (1..=%u)", i, (unsigned long long)blen, BM_COP_MAX_INLINE_BYTES);
                    return false;
                }
                if (boff > (uint64_t)inline_bytes_len || blen > (uint64_t)inline_bytes_len - boff) {
                    bm_set_err(
                        "compute op[%zu] SetBytes slice (%llu..+%llu) out of bounds for inline_bytes length %zu",
                        i, (unsigned long long)boff, (unsigned long long)blen, inline_bytes_len
                    );
                    return false;
                }
                if (is_metal4) {
                    uint64_t aligned = (blen + 15u) & ~15ULL;
                    if (aligned > max_buf_len || plan->staging_bytes > max_buf_len - aligned) {
                        bm_set_err("compute op[%zu] SetBytes total staging bytes exceed device maxBufferLength", i);
                        return false;
                    }
                    dop->staging_off = plan->staging_bytes;
                    plan->staging_bytes += aligned;
                }
                plan->has_buf_or_ten = true;
                if ((size_t)slot > plan->max_buf_slot_used) plan->max_buf_slot_used = (size_t)slot;
                break;
            }
            case 4: { // SET_TENSOR(slot, ten_h)
                if (!is_metal4) {
                    bm_set_err("compute op[%zu] SetTensor requires Metal 4 (CommandQueue4)", i);
                    return false;
                }
                if (@available(macOS 26.0, *)) {
                    uint64_t slot = dop->a[0];
                    uint64_t ten_h = dop->a[1];
                    if (slot >= max_buf_slots) {
                        bm_set_err("compute op[%zu] SetTensor slot %llu exceeds limit %llu", i, (unsigned long long)slot, (unsigned long long)max_buf_slots);
                        return false;
                    }
                    if (ten_h == 0) {
                        dop->obj = nil;
                        dop->kind = BM_KIND_NONE;
                    } else {
                        id tt_obj = bm_pool_get_handle(&plan->retained, ten_h, BM_KIND_TENSOR, NULL);
                        if (tt_obj == nil) return false;
                        id<MTLTensor> tt = (id<MTLTensor>)tt_obj;
                        if (tt.device != dev) {
                            bm_set_err("compute op[%zu] SetTensor tensor belongs to a different Metal device", i);
                            return false;
                        }
                        if ((tt.usage & MTLTensorUsageCompute) == 0) {
                            bm_set_err("compute op[%zu] SetTensor tensor lacks MTLTensorUsageCompute usage", i);
                            return false;
                        }
                        dop->obj = tt_obj;
                        dop->kind = BM_KIND_TENSOR;
                        if (!bm_add_alloc_count(&plan->total_allocs, bm_count_allocations(tt_obj, BM_KIND_TENSOR))) return false;
                    }
                    plan->has_buf_or_ten = true;
                    if ((size_t)slot > plan->max_buf_slot_used) plan->max_buf_slot_used = (size_t)slot;
                } else {
                    bm_set_err("compute op[%zu] SetTensor requires macOS 26.0 or later", i);
                    return false;
                }
                break;
            }
            case 5: { // SET_TEXTURE(slot, tex_h)
                uint64_t slot = dop->a[0];
                uint64_t tex_h = dop->a[1];
                if (slot >= max_tex_slots) {
                    bm_set_err("compute op[%zu] SetTexture slot %llu exceeds limit %llu", i, (unsigned long long)slot, (unsigned long long)max_tex_slots);
                    return false;
                }
                if (tex_h == 0) {
                    dop->obj = nil;
                    dop->kind = BM_KIND_NONE;
                } else {
                    id<MTLTexture> t = bm_pool_get_handle(&plan->retained, tex_h, BM_KIND_TEXTURE, NULL);
                    if (t == nil) return false;
                    if (t.device != dev) {
                        bm_set_err("compute op[%zu] SetTexture texture belongs to a different Metal device", i);
                        return false;
                    }
                    if (t.storageMode == MTLStorageModeMemoryless) {
                        bm_set_err("compute op[%zu] SetTexture cannot bind memoryless texture", i);
                        return false;
                    }
                    MTLTextureUsage u = t.usage;
                    if (u != MTLTextureUsageUnknown &&
                        (u & (MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageShaderAtomic)) == 0) {
                        bm_set_err("compute op[%zu] SetTexture texture lacks shader access usage", i);
                        return false;
                    }
                    dop->obj = t;
                    dop->kind = BM_KIND_TEXTURE;
                    if (!bm_add_alloc_count(&plan->total_allocs, bm_count_allocations(t, BM_KIND_TEXTURE))) return false;
                }
                plan->has_tex = true;
                if ((size_t)slot > plan->max_tex_slot_used) plan->max_tex_slot_used = (size_t)slot;
                break;
            }
            case 6: { // SET_TG_MEM(slot, length_bytes)
                uint64_t slot = dop->a[0];
                uint64_t length = dop->a[1];
                if (slot >= 31u) {
                    bm_set_err("compute op[%zu] SetThreadgroupMemory slot %llu exceeds limit (0..30)", i, (unsigned long long)slot);
                    return false;
                }
                if ((length % 16u) != 0) {
                    bm_set_err("compute op[%zu] SetThreadgroupMemory length %llu must be a multiple of 16", i, (unsigned long long)length);
                    return false;
                }
                if (length > max_tg_mem) {
                    bm_set_err(
                        "compute op[%zu] SetThreadgroupMemory length %llu exceeds device maxThreadgroupMemoryLength %llu",
                        i, (unsigned long long)length, (unsigned long long)max_tg_mem
                    );
                    return false;
                }
                uint64_t base = active_dyn_tg_mem - tg_slot_len[slot];
                if (length > UINT64_MAX - base) {
                    bm_set_err("compute op[%zu] SetThreadgroupMemory total overflows uint64_t", i);
                    return false;
                }
                tg_slot_len[slot] = length;
                active_dyn_tg_mem = base + length;
                break;
            }
            case 7: { // DISPATCH_GRID(gx, gy, gz, tx, ty, tz)
                if (is_metal4 && saw_signal) {
                    bm_set_err("compute op[%zu] Metal 4 SignalEvent must appear after GPU commands", i);
                    return false;
                }
                uint64_t gx = dop->a[0], gy = dop->a[1], gz = dop->a[2];
                uint64_t tx = dop->a[3], ty = dop->a[4], tz = dop->a[5];
                if (!bm_validate_compute_tg(i, cur_pso, cur_pso_flags, max_tg_dims, max_tg_mem, active_dyn_tg_mem, tx, ty, tz)) {
                    return false;
                }
                if (gx == 0 || gy == 0 || gz == 0) {
                    bm_set_err("compute op[%zu] DispatchGrid grid dimensions must all be greater than zero", i);
                    return false;
                }
                if (gx > (uint64_t)UINT32_MAX || gy > (uint64_t)UINT32_MAX || gz > (uint64_t)UINT32_MAX) {
                    bm_set_err("compute op[%zu] DispatchGrid grid dimensions exceed UINT32_MAX", i);
                    return false;
                }
                if (gx > (uint64_t)UINT32_MAX / tx ||
                    gy > (uint64_t)UINT32_MAX / ty ||
                    gz > (uint64_t)UINT32_MAX / tz) {
                    bm_set_err("compute op[%zu] DispatchGrid total threads exceed UINT32_MAX", i);
                    return false;
                }
                if (gx > UINT64_MAX / gy || (gx * gy) > UINT64_MAX / gz) {
                    bm_set_err("compute op[%zu] DispatchGrid threadgroup count overflows uint64_t", i);
                    return false;
                }
                plan->has_gpu_work = true;
                break;
            }
            case 8: { // DISPATCH_THREADS(wx, wy, wz, tx, ty, tz)
                if (is_metal4 && saw_signal) {
                    bm_set_err("compute op[%zu] Metal 4 SignalEvent must appear after GPU commands", i);
                    return false;
                }
                uint64_t wx = dop->a[0], wy = dop->a[1], wz = dop->a[2];
                uint64_t tx = dop->a[3], ty = dop->a[4], tz = dop->a[5];
                if (!bm_validate_compute_tg(i, cur_pso, cur_pso_flags, max_tg_dims, max_tg_mem, active_dyn_tg_mem, tx, ty, tz)) {
                    return false;
                }
                if (wx == 0 || wy == 0 || wz == 0) {
                    bm_set_err("compute op[%zu] DispatchThreads grid dimensions must all be greater than zero", i);
                    return false;
                }
                if (wx > (uint64_t)UINT32_MAX || wy > (uint64_t)UINT32_MAX || wz > (uint64_t)UINT32_MAX) {
                    bm_set_err("compute op[%zu] DispatchThreads grid dimensions exceed UINT32_MAX", i);
                    return false;
                }
                plan->has_gpu_work = true;
                break;
            }
            case 9: { // DISPATCH_INDIRECT(buf_h, offset, tx, ty, tz)
                if (is_metal4 && saw_signal) {
                    bm_set_err("compute op[%zu] Metal 4 SignalEvent must appear after GPU commands", i);
                    return false;
                }
                uint64_t buf_h = dop->a[0];
                uint64_t off = dop->a[1];
                uint64_t tx = dop->a[2], ty = dop->a[3], tz = dop->a[4];
                if (!bm_validate_compute_tg(i, cur_pso, cur_pso_flags, max_tg_dims, max_tg_mem, active_dyn_tg_mem, tx, ty, tz)) {
                    return false;
                }
                id<MTLBuffer> ib = bm_pool_get_handle(&plan->retained, buf_h, BM_KIND_BUFFER, NULL);
                if (ib == nil) return false;
                if (ib.device != dev) {
                    bm_set_err("compute op[%zu] DispatchIndirect buffer belongs to a different Metal device", i);
                    return false;
                }
                if (ib.storageMode == MTLStorageModeMemoryless) {
                    bm_set_err("compute op[%zu] DispatchIndirect cannot use memoryless buffer", i);
                    return false;
                }
                if ((off % 4u) != 0) {
                    bm_set_err("compute op[%zu] DispatchIndirect offset %llu must be aligned to 4 bytes", i, (unsigned long long)off);
                    return false;
                }
                uint64_t ilen = (uint64_t)ib.length;
                if (off > ilen || ilen - off < 12u) {
                    bm_set_err(
                        "compute op[%zu] DispatchIndirect range (%llu..+12) out of bounds for buffer length %llu",
                        i, (unsigned long long)off, (unsigned long long)ilen
                    );
                    return false;
                }
                if (off > UINT64_MAX - (uint64_t)ib.gpuAddress) {
                    bm_set_err("compute op[%zu] DispatchIndirect gpuAddress + offset overflow", i);
                    return false;
                }
                dop->obj = ib;
                dop->kind = BM_KIND_BUFFER;
                if (!bm_add_alloc_count(&plan->total_allocs, bm_count_allocations(ib, BM_KIND_BUFFER))) return false;
                plan->has_gpu_work = true;
                break;
            }
            case 10: { // BARRIER_STAGES(after_stages, before_stages, vis_options)
                if (is_metal4 && saw_signal) {
                    bm_set_err("compute op[%zu] Metal 4 SignalEvent must appear after GPU commands", i);
                    return false;
                }
                // MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure
                const uint64_t valid_stages = (1ULL << 27) | (1ULL << 28) | (1ULL << 29);
                uint64_t after_s = dop->a[0];
                uint64_t before_s = dop->a[1];
                uint64_t vis = dop->a[2];
                if ((after_s & ~valid_stages) != 0 || (before_s & ~valid_stages) != 0) {
                    bm_set_err(
                        "compute op[%zu] Barrier invalid compute stages (after=0x%llx, before=0x%llx)",
                        i, (unsigned long long)after_s, (unsigned long long)before_s
                    );
                    return false;
                }
                if ((vis & ~3ULL) != 0) {
                    bm_set_err("compute op[%zu] Barrier invalid visibility options 0x%llx", i, (unsigned long long)vis);
                    return false;
                }
                plan->has_gpu_work = true;
                break;
            }
            case 11: { // BLIT_COPY(src_h, src_off, dst_h, dst_off, len)
                if (is_metal4 && saw_signal) {
                    bm_set_err("compute op[%zu] Metal 4 SignalEvent must appear after GPU commands", i);
                    return false;
                }
                uint64_t src_off = dop->a[1];
                uint64_t dst_off = dop->a[3];
                uint64_t len = dop->a[4];
                if (len == 0) {
                    bm_set_err("compute op[%zu] BlitCopy length must be greater than zero", i);
                    return false;
                }
                id<MTLBuffer> src = bm_pool_get_handle(&plan->retained, dop->a[0], BM_KIND_BUFFER, NULL);
                if (src == nil) return false;
                uint8_t dst_flags = 0;
                id<MTLBuffer> dst = bm_pool_get_handle_ex(&plan->retained, dop->a[2], BM_KIND_BUFFER, NULL, &dst_flags, NULL);
                if (dst == nil) return false;
                if ((dst_flags & BM_BUF_FLAG_READONLY) != 0) {
                    bm_set_err("compute op[%zu] BlitCopy cannot write to read-only mmap buffer", i);
                    return false;
                }
                if (src.device != dev || dst.device != dev) {
                    bm_set_err("compute op[%zu] BlitCopy buffers must belong to the queue's Metal device", i);
                    return false;
                }
                if (src.storageMode == MTLStorageModeMemoryless || dst.storageMode == MTLStorageModeMemoryless) {
                    bm_set_err("compute op[%zu] BlitCopy does not support memoryless buffers", i);
                    return false;
                }
                uint64_t slen = (uint64_t)src.length;
                uint64_t dlen = (uint64_t)dst.length;
                if (src_off > slen || len > slen - src_off) {
                    bm_set_err("compute op[%zu] BlitCopy source range out of bounds", i);
                    return false;
                }
                if (dst_off > dlen || len > dlen - dst_off) {
                    bm_set_err("compute op[%zu] BlitCopy destination range out of bounds", i);
                    return false;
                }
                if (src == dst && src_off < dst_off + len && dst_off < src_off + len) {
                    bm_set_err("compute op[%zu] BlitCopy source and destination ranges overlap", i);
                    return false;
                }
                dop->obj = src;
                dop->obj2 = dst;
                dop->kind = BM_KIND_BUFFER;
                if (!bm_add_alloc_count(&plan->total_allocs, bm_count_allocations(src, BM_KIND_BUFFER))) return false;
                if (!bm_add_alloc_count(&plan->total_allocs, bm_count_allocations(dst, BM_KIND_BUFFER))) return false;
                plan->has_gpu_work = true;
                break;
            }
            case 12: { // BLIT_FILL(dst_h, dst_off, len, byte_val)
                if (is_metal4 && saw_signal) {
                    bm_set_err("compute op[%zu] Metal 4 SignalEvent must appear after GPU commands", i);
                    return false;
                }
                uint64_t dst_off = dop->a[1];
                uint64_t len = dop->a[2];
                if (len == 0) {
                    bm_set_err("compute op[%zu] BlitFill length must be greater than zero", i);
                    return false;
                }
                uint8_t dst_flags = 0;
                id<MTLBuffer> dst = bm_pool_get_handle_ex(&plan->retained, dop->a[0], BM_KIND_BUFFER, NULL, &dst_flags, NULL);
                if (dst == nil) return false;
                if ((dst_flags & BM_BUF_FLAG_READONLY) != 0) {
                    bm_set_err("compute op[%zu] BlitFill cannot write to read-only mmap buffer", i);
                    return false;
                }
                if (dst.device != dev) {
                    bm_set_err("compute op[%zu] BlitFill buffer belongs to a different Metal device", i);
                    return false;
                }
                if (dst.storageMode == MTLStorageModeMemoryless) {
                    bm_set_err("compute op[%zu] BlitFill does not support memoryless buffers", i);
                    return false;
                }
                uint64_t dlen = (uint64_t)dst.length;
                if (dst_off > dlen || len > dlen - dst_off) {
                    bm_set_err("compute op[%zu] BlitFill destination range out of bounds", i);
                    return false;
                }
                dop->obj = dst;
                dop->kind = BM_KIND_BUFFER;
                if (!bm_add_alloc_count(&plan->total_allocs, bm_count_allocations(dst, BM_KIND_BUFFER))) return false;
                plan->has_gpu_work = true;
                break;
            }
            case 13: { // SAMPLE_TIMESTAMP(heap_h, index, is_precise)
                if (!is_metal4) {
                    bm_set_err("compute op[%zu] SampleTimestamp requires Metal 4 (CommandQueue4)", i);
                    return false;
                }
                if (saw_signal) {
                    bm_set_err("compute op[%zu] Metal 4 SignalEvent must appear after GPU commands", i);
                    return false;
                }
                if (@available(macOS 26.0, *)) {
                    uint64_t heap_reg_id = 0;
                    id heap = bm_pool_get_handle_fmt(&plan->retained, dop->a[0], BM_KIND_COUNTER_HEAP, NULL, &heap_reg_id);
                    if (heap == nil) return false;
                    if (heap_reg_id != dev_reg_id) {
                        bm_set_err("compute op[%zu] SampleTimestamp counter heap belongs to a different Metal device", i);
                        return false;
                    }
                    id<MTL4CounterHeap> h_t = (id<MTL4CounterHeap>)heap;
                    if (dop->a[1] >= (uint64_t)h_t.count) {
                        bm_set_err(
                            "compute op[%zu] SampleTimestamp index %llu out of bounds for heap count %lu",
                            i, (unsigned long long)dop->a[1], (unsigned long)h_t.count
                        );
                        return false;
                    }
                    dop->obj = heap;
                    dop->kind = BM_KIND_COUNTER_HEAP;
                    plan->has_gpu_work = true;
                } else {
                    bm_set_err("compute op[%zu] SampleTimestamp requires macOS 26.0 or later", i);
                    return false;
                }
                break;
            }
            case 14: { // EXECUTE_ICB(icb_h, start, count)
                if (is_metal4 && saw_signal) {
                    bm_set_err("compute op[%zu] Metal 4 SignalEvent must appear after GPU commands", i);
                    return false;
                }
                uint8_t inherit_pso = 0;
                uint64_t icb_cmd_types = 0;
                id<MTLIndirectCommandBuffer> icb = bm_pool_get_handle_fmt(
                    &plan->retained, dop->a[0], BM_KIND_ICB, &inherit_pso, &icb_cmd_types
                );
                if (icb == nil) return false;
                if (icb.device != dev) {
                    bm_set_err("compute op[%zu] ExecuteIcb ICB belongs to a different Metal device", i);
                    return false;
                }
                const uint64_t compute_mask = (uint64_t)(
                    MTLIndirectCommandTypeConcurrentDispatch |
                    MTLIndirectCommandTypeConcurrentDispatchThreads
                );
                if (icb_cmd_types == 0 || (icb_cmd_types & ~compute_mask) != 0) {
                    bm_set_err("compute op[%zu] ExecuteIcb requires a compute indirect command buffer", i);
                    return false;
                }
                if (inherit_pso != 0) {
                    if (cur_pso == nil) {
                        bm_set_err("compute op[%zu] ExecuteIcb with inherit_pipeline_state requires an active ComputePipeline", i);
                        return false;
                    }
                    if (!cur_pso.supportIndirectCommandBuffers) {
                        bm_set_err("compute op[%zu] ExecuteIcb active ComputePipeline does not enable supportIndirectCommandBuffers", i);
                        return false;
                    }
                }
                uint64_t sz = (uint64_t)icb.size;
                if (dop->a[1] > sz || dop->a[2] > sz - dop->a[1]) {
                    bm_set_err(
                        "compute op[%zu] ExecuteIcb range (%llu..+%llu) out of bounds for size %llu",
                        i, (unsigned long long)dop->a[1], (unsigned long long)dop->a[2], (unsigned long long)sz
                    );
                    return false;
                }
                dop->obj = icb;
                dop->kind = BM_KIND_ICB;
                if (!bm_add_alloc_count(&plan->total_allocs, bm_count_allocations(icb, BM_KIND_ICB))) return false;
                plan->has_gpu_work = true;
                break;
            }
            case 15: { // USE_RESOURCE(handle, usage)
                uint64_t u = dop->a[1];
                if (u == 0 || (u & ~3ULL) != 0) {
                    bm_set_err("compute op[%zu] UseResource invalid usage 0x%llx", i, (unsigned long long)u);
                    return false;
                }
                BmKind rkind = BM_KIND_NONE;
                uint8_t rflags = 0;
                uint8_t rflags2 = 0;
                id r = bm_pool_get_resource_ex(&plan->retained, dop->a[0], &rkind, &rflags, &rflags2);
                if (r == nil) return false;
                if ((u & (uint64_t)MTLResourceUsageWrite) != 0 && bm_resource_is_readonly(rkind, rflags, rflags2)) {
                    bm_set_err("compute op[%zu] UseResource cannot request write usage on a read-only %s", i, bm_kind_name((uint8_t)rkind));
                    return false;
                }
                id<MTLDevice> rdev = nil;
                bool rmemless = false;
                if (!bm_resource_device_and_memoryless(r, rkind, &rdev, &rmemless)) return false;
                if (rdev != dev) {
                    bm_set_err("compute op[%zu] UseResource handle belongs to a different Metal device", i);
                    return false;
                }
                if (rmemless) {
                    bm_set_err("compute op[%zu] UseResource cannot reference a memoryless resource", i);
                    return false;
                }
                dop->obj = r;
                dop->kind = rkind;
                if (!bm_add_alloc_count(&plan->total_allocs, bm_count_allocations(r, rkind))) return false;
                break;
            }
            case 16: { // WAIT_EVENT(event_h, value)
                if (is_metal4 && (plan->has_gpu_work || saw_signal)) {
                    bm_set_err("compute op[%zu] Metal 4 WaitEvent must appear before GPU commands (split passes or pass wait_event to submit)", i);
                    return false;
                }
                id<MTLSharedEvent> ev = bm_pool_get_handle(&plan->retained, dop->a[0], BM_KIND_SHARED_EVENT, NULL);
                if (ev == nil) return false;
                dop->obj = ev;
                dop->kind = BM_KIND_SHARED_EVENT;
                break;
            }
            case 17: { // SIGNAL_EVENT(event_h, value)
                id<MTLSharedEvent> ev = bm_pool_get_handle(&plan->retained, dop->a[0], BM_KIND_SHARED_EVENT, NULL);
                if (ev == nil) return false;
                dop->obj = ev;
                dop->kind = BM_KIND_SHARED_EVENT;
                saw_signal = true;
                break;
            }
            default:
                bm_set_err("compute op[%zu] unknown opcode %llu", i, (unsigned long long)opcode);
                return false;
        }
    }
    return true;
}

typedef struct {
    id<MTLCommandBuffer> cb;
    MTLDispatchType dispatch_type;
    id<MTLComputeCommandEncoder> cenc;
    id<MTLBlitCommandEncoder> benc;
    id<MTLComputePipelineState> cur_pso;
    uint8_t buf_kind[31]; // 0 = unset/nil, 1 = buffer, 2 = inline bytes
    id<MTLBuffer> buf_obj[31];
    uint64_t buf_off[31];
    uint64_t buf_len[31];
    bool tex_set[128];
    id<MTLTexture> tex_obj[128];
    uint64_t tg_len[31];
    const uint8_t *inline_bytes;
    const BmDecodedComputeOp *dops;
    size_t use_upto;
} BmClassicComputeState;

static void bm_classic_close_encoders(BmClassicComputeState *st) {
    if (st->cenc != nil) {
        [st->cenc endEncoding];
        st->cenc = nil;
    }
    if (st->benc != nil) {
        [st->benc endEncoding];
        st->benc = nil;
    }
}

static bool bm_classic_ensure_compute(BmClassicComputeState *st) {
    if (st->cenc != nil) {
        return true;
    }
    if (st->benc != nil) {
        [st->benc endEncoding];
        st->benc = nil;
    }
    st->cenc = [st->cb computeCommandEncoderWithDispatchType:st->dispatch_type];
    if (st->cenc == nil) {
        bm_set_err("computeCommandEncoderWithDispatchType returned nil");
        return false;
    }
    if (st->cur_pso != nil) {
        [st->cenc setComputePipelineState:st->cur_pso];
    }
    for (size_t s = 0; s < 31u; s++) {
        if (st->buf_kind[s] == 1u) {
            [st->cenc setBuffer:st->buf_obj[s] offset:(NSUInteger)st->buf_off[s] atIndex:(NSUInteger)s];
        } else if (st->buf_kind[s] == 2u) {
            [st->cenc setBytes:(st->inline_bytes + st->buf_off[s]) length:(NSUInteger)st->buf_len[s] atIndex:(NSUInteger)s];
        }
    }
    for (size_t s = 0; s < 128u; s++) {
        if (st->tex_set[s]) {
            [st->cenc setTexture:st->tex_obj[s] atIndex:(NSUInteger)s];
        }
    }
    for (size_t s = 0; s < 31u; s++) {
        if (st->tg_len[s] > 0) {
            [st->cenc setThreadgroupMemoryLength:(NSUInteger)st->tg_len[s] atIndex:(NSUInteger)s];
        }
    }
    for (size_t u = 0; u < st->use_upto; u++) {
        if (st->dops[u].opcode == 15u) {
            [st->cenc useResource:(id<MTLResource>)st->dops[u].obj usage:(MTLResourceUsage)st->dops[u].a[1]];
        }
    }
    return true;
}

static bool bm_classic_ensure_blit(BmClassicComputeState *st) {
    if (st->benc != nil) {
        return true;
    }
    if (st->cenc != nil) {
        [st->cenc endEncoding];
        st->cenc = nil;
    }
    st->benc = [st->cb blitCommandEncoder];
    if (st->benc == nil) {
        bm_set_err("blitCommandEncoder returned nil");
        return false;
    }
    return true;
}

int32_t bm_queue_submit_compute_pass(
    uint64_t q_h,
    const uint64_t *ops,
    size_t ops_len,
    const uint8_t *inline_bytes,
    size_t inline_bytes_len,
    uint64_t flags,
    uint64_t *out_gpu_ns,
    size_t out_gpu_ns_len
) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    id<MTLCommandQueue> q = nil;
    BmComputePassPlan plan;
    memset(&plan, 0, sizeof(plan));
    BmClassicComputeState st;
    memset(&st, 0, sizeof(st));
    bool committed = false;
    bool gpu_done = false;
    if (out_gpu_ns != NULL && out_gpu_ns_len >= 1u) {
        *out_gpu_ns = 0;
    }
    @try {
        bm_clear_err();
        g_last_gpu_ns = 0;
        if ((flags & ~BM_COMPUTE_FLAG_CONCURRENT) != 0) {
            bm_set_err("classic compute pass unsupported flags 0x%llx", (unsigned long long)flags);
            goto done;
        }
        q = bm_get_handle(q_h, BM_KIND_QUEUE, NULL, NULL);
        if (q == nil) goto done;
        id<MTLDevice> dev = q.device;
        if (dev == nil) {
            bm_set_err("command queue has no associated device");
            goto done;
        }
        if (!bm_prepare_compute_pass(dev, false, 31u, 128u, ops, ops_len, inline_bytes, inline_bytes_len, &plan)) {
            goto done;
        }
        if (plan.op_count == 0) {
            ret = 0;
            goto done;
        }
        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (cb == nil) {
            bm_set_err("commandBuffer returned nil");
            goto done;
        }
        st.cb = cb;
        st.dispatch_type = ((flags & BM_COMPUTE_FLAG_CONCURRENT) != 0)
            ? MTLDispatchTypeConcurrent
            : MTLDispatchTypeSerial;
        st.inline_bytes = inline_bytes;
        st.dops = plan.dops;

        for (size_t i = 0; i < plan.op_count; i++) {
            const BmDecodedComputeOp *dop = &plan.dops[i];
            switch (dop->opcode) {
                case 1:
                    st.cur_pso = (id<MTLComputePipelineState>)dop->obj;
                    if (st.cenc != nil) {
                        [st.cenc setComputePipelineState:st.cur_pso];
                    }
                    break;
                case 2: {
                    size_t slot = (size_t)dop->a[0];
                    if (dop->obj == nil) {
                        st.buf_kind[slot] = 0;
                        st.buf_obj[slot] = nil;
                        st.buf_off[slot] = 0;
                        st.buf_len[slot] = 0;
                        if (st.cenc != nil) {
                            [st.cenc setBuffer:nil offset:0 atIndex:(NSUInteger)slot];
                        }
                    } else {
                        st.buf_kind[slot] = 1u;
                        st.buf_obj[slot] = (id<MTLBuffer>)dop->obj;
                        st.buf_off[slot] = dop->a[2];
                        st.buf_len[slot] = 0;
                        if (st.cenc != nil) {
                            [st.cenc setBuffer:st.buf_obj[slot] offset:(NSUInteger)st.buf_off[slot] atIndex:(NSUInteger)slot];
                        }
                    }
                    break;
                }
                case 3: {
                    size_t slot = (size_t)dop->a[0];
                    st.buf_kind[slot] = 2u;
                    st.buf_obj[slot] = nil;
                    st.buf_off[slot] = dop->a[1];
                    st.buf_len[slot] = dop->a[2];
                    if (st.cenc != nil) {
                        [st.cenc setBytes:(inline_bytes + st.buf_off[slot]) length:(NSUInteger)st.buf_len[slot] atIndex:(NSUInteger)slot];
                    }
                    break;
                }
                case 5: {
                    size_t slot = (size_t)dop->a[0];
                    st.tex_set[slot] = (dop->obj != nil);
                    st.tex_obj[slot] = (id<MTLTexture>)dop->obj;
                    if (st.cenc != nil) {
                        [st.cenc setTexture:st.tex_obj[slot] atIndex:(NSUInteger)slot];
                    }
                    break;
                }
                case 6: {
                    size_t slot = (size_t)dop->a[0];
                    st.tg_len[slot] = dop->a[1];
                    if (st.cenc != nil) {
                        [st.cenc setThreadgroupMemoryLength:(NSUInteger)dop->a[1] atIndex:(NSUInteger)slot];
                    }
                    break;
                }
                case 7:
                    if (!bm_classic_ensure_compute(&st)) goto done;
                    [st.cenc dispatchThreadgroups:MTLSizeMake((NSUInteger)dop->a[0], (NSUInteger)dop->a[1], (NSUInteger)dop->a[2])
                            threadsPerThreadgroup:MTLSizeMake((NSUInteger)dop->a[3], (NSUInteger)dop->a[4], (NSUInteger)dop->a[5])];
                    break;
                case 8:
                    if (!bm_classic_ensure_compute(&st)) goto done;
                    [st.cenc dispatchThreads:MTLSizeMake((NSUInteger)dop->a[0], (NSUInteger)dop->a[1], (NSUInteger)dop->a[2])
                       threadsPerThreadgroup:MTLSizeMake((NSUInteger)dop->a[3], (NSUInteger)dop->a[4], (NSUInteger)dop->a[5])];
                    break;
                case 9:
                    if (!bm_classic_ensure_compute(&st)) goto done;
                    [st.cenc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)dop->obj
                                               indirectBufferOffset:(NSUInteger)dop->a[1]
                                              threadsPerThreadgroup:MTLSizeMake((NSUInteger)dop->a[2], (NSUInteger)dop->a[3], (NSUInteger)dop->a[4])];
                    break;
                case 10:
                    if (st.cenc != nil) {
                        [st.cenc memoryBarrierWithScope:(MTLBarrierScopeBuffers | MTLBarrierScopeTextures)];
                    }
                    break;
                case 11:
                    if (!bm_classic_ensure_blit(&st)) goto done;
                    [st.benc copyFromBuffer:(id<MTLBuffer>)dop->obj
                               sourceOffset:(NSUInteger)dop->a[1]
                                   toBuffer:(id<MTLBuffer>)dop->obj2
                          destinationOffset:(NSUInteger)dop->a[3]
                                       size:(NSUInteger)dop->a[4]];
                    break;
                case 12:
                    if (!bm_classic_ensure_blit(&st)) goto done;
                    [st.benc fillBuffer:(id<MTLBuffer>)dop->obj
                                  range:NSMakeRange((NSUInteger)dop->a[1], (NSUInteger)dop->a[2])
                                  value:(uint8_t)(dop->a[3] & 0xFFu)];
                    break;
                case 14:
                    if (dop->a[2] > 0) {
                        if (!bm_classic_ensure_compute(&st)) goto done;
                        [st.cenc executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)dop->obj
                                               withRange:NSMakeRange((NSUInteger)dop->a[1], (NSUInteger)dop->a[2])];
                    }
                    break;
                case 15:
                    if (st.cenc != nil) {
                        [st.cenc useResource:(id<MTLResource>)dop->obj usage:(MTLResourceUsage)dop->a[1]];
                    }
                    st.use_upto = i + 1u;
                    break;
                case 16:
                    bm_classic_close_encoders(&st);
                    [cb encodeWaitForEvent:(id<MTLSharedEvent>)dop->obj value:dop->a[1]];
                    break;
                case 17:
                    bm_classic_close_encoders(&st);
                    [cb encodeSignalEvent:(id<MTLSharedEvent>)dop->obj value:dop->a[1]];
                    break;
                default:
                    break;
            }
        }
        bm_classic_close_encoders(&st);
        [cb commit];
        committed = true;
        [cb waitUntilCompleted];
        gpu_done = true;
        uint64_t gpu_ns = bm_cb_gpu_ns(cb);
        g_last_gpu_ns = gpu_ns;
        if (out_gpu_ns != NULL && out_gpu_ns_len >= 1u) {
            *out_gpu_ns = gpu_ns;
        }
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            bm_set_nserror("compute pass command buffer failed", cb.error);
            goto done;
        }
        ret = 0;
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        if (st.cenc != nil) {
            @try { [st.cenc endEncoding]; } @catch (id ignored) { (void)ignored; }
        }
        if (st.benc != nil) {
            @try { [st.benc endEncoding]; } @catch (id ignored) { (void)ignored; }
        }
        bool can_release = (!committed || gpu_done);
        bm_free_compute_pass(&plan, can_release);
        bm_release_inflight_nothrow(can_release, q);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}

int32_t bm_queue4_submit_compute_pass(
    uint64_t q4_h,
    uint64_t ctx4_h,
    const uint64_t *ops,
    size_t ops_len,
    const uint8_t *inline_bytes,
    size_t inline_bytes_len,
    uint64_t flags,
    uint64_t wait_ev_h,
    uint64_t wait_val,
    uint64_t sig_ev_h,
    uint64_t sig_val,
    uint64_t *out_gpu_ns,
    size_t out_gpu_ns_len
) {
    void *pool = objc_autoreleasePoolPush();
    int32_t ret = -1;
    BmQueue4 *q4 = nil;
    BmComputeContext4 *ctx4 = nil;
    bool ctx_locked = false;
    id<MTLSharedEvent> wait_ev = nil;
    id<MTLSharedEvent> sig_ev = nil;
    id temp_alloc = nil;
    id temp_cb = nil;
    id temp_atd = nil;
    id temp_at = nil;
    id temp_rsd = nil;
    id temp_rs = nil;
    id<MTLBuffer> temp_staging = nil;
    id temp_staging_rsd = nil;
    id temp_staging_rs = nil;
    id<MTLSharedEvent> sync_ev = nil;
    id copts = nil;
    BmCommitFeedback *fb = nil;
    BmAsyncRetainBox *retain_box = nil;
    NSError *prev_err = nil;
    NSError *fb_err = nil;
    id cb_active = nil;
    id enc = nil;
    bool enc_ended = false;
    bool cb_begun = false;
    bool cb_ended = false;
    bool committed = false;
    bool async_handed_off = false;
    bool user_sig_signaled = false;
    bool sync_signaled = false;
    bool sync_waited = false;
    bool fb_done = false;
    bool ev_done = false;
    bool gpu_done = false;
    bool is_async = false;
    BmComputePassPlan plan;
    memset(&plan, 0, sizeof(plan));
    if (out_gpu_ns != NULL && out_gpu_ns_len >= 1u) {
        *out_gpu_ns = 0;
    }
    @try {
        bm_clear_err();
        g_last_gpu_ns = 0;
        const uint64_t valid_flags = BM_COMPUTE_FLAG_CONCURRENT | BM_COMPUTE_FLAG_ASYNC | BM_COMPUTE_FLAG_NO_AUTO_RESIDENCY;
        if ((flags & ~valid_flags) != 0) {
            bm_set_err("Metal 4 compute pass unsupported flags 0x%llx", (unsigned long long)flags);
            goto done;
        }
        is_async = ((flags & BM_COMPUTE_FLAG_ASYNC) != 0);
        bool auto_residency = ((flags & BM_COMPUTE_FLAG_NO_AUTO_RESIDENCY) == 0);
        if (is_async && sig_ev_h == 0) {
            bm_set_err("async Metal 4 compute pass requires a non-null signal event");
            goto done;
        }
        if (@available(macOS 26.0, *)) {
            q4 = bm_get_queue4(q4_h);
            if (q4 == nil) goto done;
            id<MTL4CommandQueue> q4_t = (id<MTL4CommandQueue>)q4->_queue;
            id<MTLDevice> dev = q4_t.device;
            if (dev == nil) {
                bm_set_err("Metal 4 command queue has no associated device");
                goto done;
            }
            uint64_t max_buf_slots = 31u;
            uint64_t max_tex_slots = 128u;
            if (ctx4_h != 0) {
                ctx4 = bm_get_handle(ctx4_h, BM_KIND_COMPUTE_CTX4, NULL, NULL);
                if (ctx4 == nil) goto done;
                if (ctx4->_device != dev) {
                    bm_set_err("ComputeContext4 belongs to a different Metal device");
                    goto done;
                }
                max_buf_slots = ctx4->_maxBuffers;
                max_tex_slots = ctx4->_maxTextures;
            }
            if (wait_ev_h != 0) {
                wait_ev = bm_get_handle(wait_ev_h, BM_KIND_SHARED_EVENT, NULL, NULL);
                if (wait_ev == nil) goto done;
            }
            if (sig_ev_h != 0) {
                sig_ev = bm_get_handle(sig_ev_h, BM_KIND_SHARED_EVENT, NULL, NULL);
                if (sig_ev == nil) goto done;
                if (is_async) {
                    uint64_t cur_sig = sig_ev.signaledValue;
                    if (sig_val <= cur_sig) {
                        bm_set_err(
                            "async Metal 4 compute pass signal value %llu must exceed current signaled value %llu",
                            (unsigned long long)sig_val,
                            (unsigned long long)cur_sig
                        );
                        goto done;
                    }
                }
            }
            if (!bm_prepare_compute_pass(dev, true, max_buf_slots, max_tex_slots, ops, ops_len, inline_bytes, inline_bytes_len, &plan)) {
                goto done;
            }

            // Lock ComputeContext4 strictly after all g_tbl_mu lookups have completed.
            if (ctx4 != nil) {
                pthread_mutex_lock(&ctx4->_mu);
                ctx_locked = true;
                if (ctx4->_poisoned) {
                    bm_set_err("compute context poisoned after failed/timed-out synchronous submission");
                    goto done;
                }
                if (ctx4->_pendingFb != nil || ctx4->_pendingEv != nil) {
                    BmCommitFeedback *old_fb = ctx4->_pendingFb;
                    id<MTLSharedEvent> old_ev = ctx4->_pendingEv;
                    uint64_t old_val = ctx4->_pendingVal;
                    BOOL fb_is_done = (old_fb != nil && [old_fb isDone]);
                    if (!fb_is_done) {
                        if (old_ev == nil || old_ev.signaledValue < old_val) {
                            bm_set_err("compute context is still in flight on the GPU");
                            goto done;
                        }
                        if (old_fb != nil) {
                            [old_fb wait];
                        }
                    }
                    ctx4->_pendingFb = nil;
                    ctx4->_pendingEv = nil;
                    ctx4->_pendingVal = 0;
                    @try {
                        prev_err = (old_fb != nil) ? [old_fb copyError] : nil;
                    } @finally {
                        bm_release_nothrow(old_fb);
                        bm_release_nothrow(old_ev);
                    }
                    if (prev_err != nil) {
                        bm_set_nserror("previous async GPU submission failed", prev_err);
                        goto done;
                    }
                }
                if (ctx4->_hasEncodedOnce) {
                    [(id<MTL4CommandAllocator>)ctx4->_allocator reset];
                    ctx4->_hasEncodedOnce = NO;
                }
            }

            id<MTL4CommandAllocator> alloc_t = nil;
            id<MTL4CommandBuffer> cb_t = nil;
            id<MTL4ArgumentTable> at_t = nil;
            id<MTLBuffer> staging_buf = nil;
            id<MTLResidencySet> staging_rs = nil;
            id<MTLResidencySet> rs_t = nil;

            if (ctx4 != nil) {
                alloc_t = (id<MTL4CommandAllocator>)ctx4->_allocator;
                cb_t = (id<MTL4CommandBuffer>)ctx4->_cmdBuf;
                at_t = (id<MTL4ArgumentTable>)ctx4->_argTable;
                if (plan.staging_bytes > 0) {
                    if (![ctx4 ensureStagingBytes:plan.staging_bytes]) goto done;
                    staging_buf = ctx4->_stagingBuf;
                    staging_rs = (id<MTLResidencySet>)ctx4->_stagingRs;
                }
            } else {
                alloc_t = [dev newCommandAllocator];
                temp_alloc = alloc_t;
                if (alloc_t == nil) {
                    bm_set_err("newCommandAllocator returned nil");
                    goto done;
                }
                cb_t = [dev newCommandBuffer];
                temp_cb = cb_t;
                if (cb_t == nil) {
                    bm_set_err("MTLDevice newCommandBuffer returned nil");
                    goto done;
                }
                if (plan.has_buf_or_ten || plan.has_tex) {
                    MTL4ArgumentTableDescriptor *atd_t = [[MTL4ArgumentTableDescriptor alloc] init];
                    temp_atd = atd_t;
                    if (atd_t == nil) {
                        bm_set_err("MTL4ArgumentTableDescriptor alloc/init returned nil");
                        goto done;
                    }
                    atd_t.maxBufferBindCount = plan.has_buf_or_ten ? (NSUInteger)(plan.max_buf_slot_used + 1u) : 0;
                    atd_t.maxTextureBindCount = plan.has_tex ? (NSUInteger)(plan.max_tex_slot_used + 1u) : 0;
                    atd_t.maxSamplerStateBindCount = 0;
                    atd_t.initializeBindings = YES;
                    NSError *at_err = nil;
                    at_t = [dev newArgumentTableWithDescriptor:atd_t error:&at_err];
                    temp_at = at_t;
                    if (at_t == nil) {
                        bm_set_nserror("newArgumentTableWithDescriptor failed", at_err);
                        goto done;
                    }
                }
                if (plan.staging_bytes > 0) {
                    temp_staging = [dev newBufferWithLength:(NSUInteger)plan.staging_bytes options:MTLResourceStorageModeShared];
                    if (temp_staging == nil) {
                        bm_set_err("failed to allocate temporary compute staging buffer (%llu bytes)", (unsigned long long)plan.staging_bytes);
                        goto done;
                    }
                    staging_buf = temp_staging;
                    if (!auto_residency) {
                        MTLResidencySetDescriptor *srsd = [[MTLResidencySetDescriptor alloc] init];
                        temp_staging_rsd = srsd;
                        if (srsd == nil) {
                            bm_set_err("MTLResidencySetDescriptor alloc/init returned nil");
                            goto done;
                        }
                        srsd.initialCapacity = 1;
                        NSError *srs_err = nil;
                        id<MTLResidencySet> srs = [dev newResidencySetWithDescriptor:srsd error:&srs_err];
                        temp_staging_rs = srs;
                        if (srs == nil) {
                            bm_set_nserror("newResidencySetWithDescriptor failed for staging buffer", srs_err);
                            goto done;
                        }
                        [srs addAllocation:temp_staging];
                        [srs commit];
                        staging_rs = srs;
                    }
                }
            }

            if (plan.staging_bytes > 0) {
                uint8_t *sdst = (uint8_t *)staging_buf.contents;
                if (sdst == NULL) {
                    bm_set_err("compute staging buffer contents are NULL");
                    goto done;
                }
                for (size_t i = 0; i < plan.op_count; i++) {
                    const BmDecodedComputeOp *dop = &plan.dops[i];
                    if (dop->opcode == 3u) {
                        memcpy(sdst + dop->staging_off, inline_bytes + dop->a[1], (size_t)dop->a[2]);
                    }
                }
            }

            size_t need_allocs = plan.total_allocs;
            if (auto_residency && staging_buf != nil) {
                if (!bm_add_alloc_count(&need_allocs, 1u)) goto done;
            }
            if (auto_residency && need_allocs > 0) {
                if (ctx4 != nil) {
                    if (![ctx4 ensureAutoResidencyCapacity:need_allocs]) goto done;
                    rs_t = (id<MTLResidencySet>)ctx4->_autoRs;
                    [rs_t removeAllAllocations];
                } else {
                    MTLResidencySetDescriptor *rsd_t = [[MTLResidencySetDescriptor alloc] init];
                    temp_rsd = rsd_t;
                    if (rsd_t == nil) {
                        bm_set_err("MTLResidencySetDescriptor alloc/init returned nil");
                        goto done;
                    }
                    rsd_t.initialCapacity = (NSUInteger)need_allocs;
                    NSError *rs_err = nil;
                    rs_t = [dev newResidencySetWithDescriptor:rsd_t error:&rs_err];
                    temp_rs = rs_t;
                    if (rs_t == nil) {
                        bm_set_nserror("newResidencySetWithDescriptor failed", rs_err);
                        goto done;
                    }
                }
                for (size_t i = 0; i < plan.op_count; i++) {
                    const BmDecodedComputeOp *dop = &plan.dops[i];
                    switch (dop->opcode) {
                        case 2:
                        case 4:
                        case 5:
                        case 9:
                        case 12:
                        case 14:
                        case 15:
                            bm_rs_add_resource(rs_t, dop->obj, dop->kind);
                            break;
                        case 11:
                            bm_rs_add_resource(rs_t, dop->obj, BM_KIND_BUFFER);
                            bm_rs_add_resource(rs_t, dop->obj2, BM_KIND_BUFFER);
                            break;
                        default:
                            break;
                    }
                }
                if (staging_buf != nil) {
                    [rs_t addAllocation:staging_buf];
                }
                [rs_t commit];
            }

            fb = [[BmCommitFeedback alloc] init];
            if (fb == nil) {
                bm_set_err("BmCommitFeedback alloc/init returned nil");
                goto done;
            }
            if (!is_async) {
                sync_ev = [dev newSharedEvent];
                if (sync_ev == nil) {
                    bm_set_err("newSharedEvent returned nil");
                    goto done;
                }
            } else {
                const id extras[11] = {
                    ctx4, q4, wait_ev, sig_ev,
                    temp_alloc, temp_cb, temp_at, temp_rs, temp_staging, temp_staging_rs, fb
                };
                retain_box = [[BmAsyncRetainBox alloc] initWithPool:&plan.retained extras:extras extraCount:11u];
                if (retain_box == nil) {
                    bm_set_err("out of memory allocating async Metal 4 retain box");
                    goto done;
                }
            }
            MTL4CommitOptions *copts_t = [[MTL4CommitOptions alloc] init];
            copts = copts_t;
            if (copts_t == nil) {
                bm_set_err("MTL4CommitOptions alloc/init returned nil");
                goto done;
            }
            BmCommitFeedback *fb_ref = fb;
            BmAsyncRetainBox *box_ref = retain_box;
            [copts_t addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
                void *fb_pool = objc_autoreleasePoolPush();
                NSError *cb_err = nil;
                double dur = 0.0;
                @try {
                    if (feedback != nil) {
                        cb_err = feedback.error;
                        CFTimeInterval s = feedback.GPUStartTime;
                        CFTimeInterval e = feedback.GPUEndTime;
                        if (e > s) {
                            dur = e - s;
                        }
                    }
                } @catch (id ignored_ex) {
                    (void)ignored_ex;
                    @try {
                        cb_err = [NSError errorWithDomain:@"blood_metal_rt"
                                                     code:-1
                                                 userInfo:@{NSLocalizedDescriptionKey: @"exception in MTL4 commit feedback handler"}];
                    } @catch (id ignored2) {
                        (void)ignored2;
                    }
                } @finally {
                    [fb_ref completeWithError:cb_err gpuDuration:dur];
                    (void)[box_ref self];
                    bm_pop_pool_nothrow(fb_pool);
                }
            }];

            cb_active = cb_t;
            [cb_t beginCommandBufferWithAllocator:alloc_t];
            cb_begun = true;
            if (ctx4 != nil) {
                ctx4->_hasEncodedOnce = YES;
            }
            if (rs_t != nil) {
                [cb_t useResidencySet:rs_t];
            } else if (!auto_residency && staging_rs != nil) {
                [cb_t useResidencySet:staging_rs];
            }

            if (ctx4 != nil && at_t != nil) {
                uint32_t db = ctx4->_dirtyBufs;
                while (db != 0) {
                    uint32_t bit = (uint32_t)__builtin_ctz(db);
                    [at_t setAddress:0 atIndex:(NSUInteger)bit];
                    db &= (db - 1u);
                }
                ctx4->_dirtyBufs = 0;
                MTLResourceID zero_id = {0};
                for (size_t w = 0; w < 2u; w++) {
                    uint64_t dt = ctx4->_dirtyTexs[w];
                    while (dt != 0) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(dt);
                        [at_t setTexture:zero_id atIndex:(NSUInteger)(w * 64u + bit)];
                        dt &= (dt - 1ULL);
                    }
                    ctx4->_dirtyTexs[w] = 0;
                }
            }

            if (plan.has_gpu_work) {
                id<MTL4ComputeCommandEncoder> enc_t = [cb_t computeCommandEncoder];
                enc = enc_t;
                if (enc_t == nil) {
                    bm_set_err("MTL4CommandBuffer computeCommandEncoder returned nil");
                    goto done;
                }
                bool arg_dirty = false;
                if (at_t != nil) {
                    [enc_t setArgumentTable:at_t];
                }
                uint64_t staging_gpu_addr = (staging_buf != nil) ? (uint64_t)staging_buf.gpuAddress : 0;

                for (size_t i = 0; i < plan.op_count; i++) {
                    const BmDecodedComputeOp *dop = &plan.dops[i];
                    switch (dop->opcode) {
                        case 1:
                            [enc_t setComputePipelineState:(id<MTLComputePipelineState>)dop->obj];
                            break;
                        case 2: {
                            NSUInteger slot = (NSUInteger)dop->a[0];
                            if (dop->obj == nil) {
                                [at_t setAddress:0 atIndex:slot];
                                if (ctx4 != nil) {
                                    ctx4->_dirtyBufs &= ~(1u << (uint32_t)slot);
                                }
                            } else {
                                if (ctx4 != nil) {
                                    ctx4->_dirtyBufs |= (1u << (uint32_t)slot);
                                }
                                id<MTLBuffer> b = (id<MTLBuffer>)dop->obj;
                                [at_t setAddress:(MTLGPUAddress)((uint64_t)b.gpuAddress + dop->a[2]) atIndex:slot];
                            }
                            arg_dirty = true;
                            break;
                        }
                        case 3: {
                            NSUInteger slot = (NSUInteger)dop->a[0];
                            if (ctx4 != nil) {
                                ctx4->_dirtyBufs |= (1u << (uint32_t)slot);
                            }
                            [at_t setAddress:(MTLGPUAddress)(staging_gpu_addr + dop->staging_off) atIndex:slot];
                            arg_dirty = true;
                            break;
                        }
                        case 4: {
                            NSUInteger slot = (NSUInteger)dop->a[0];
                            if (dop->obj == nil) {
                                [at_t setAddress:0 atIndex:slot];
                                if (ctx4 != nil) {
                                    ctx4->_dirtyBufs &= ~(1u << (uint32_t)slot);
                                }
                            } else {
                                if (ctx4 != nil) {
                                    ctx4->_dirtyBufs |= (1u << (uint32_t)slot);
                                }
                                id<MTLTensor> tt = (id<MTLTensor>)dop->obj;
                                [at_t setResource:tt.gpuResourceID atBufferIndex:slot];
                            }
                            arg_dirty = true;
                            break;
                        }
                        case 5: {
                            NSUInteger slot = (NSUInteger)dop->a[0];
                            if (dop->obj == nil) {
                                MTLResourceID zero_id = {0};
                                [at_t setTexture:zero_id atIndex:slot];
                                if (ctx4 != nil) {
                                    ctx4->_dirtyTexs[slot >> 6] &= ~(1ULL << (slot & 63u));
                                }
                            } else {
                                if (ctx4 != nil) {
                                    ctx4->_dirtyTexs[slot >> 6] |= (1ULL << (slot & 63u));
                                }
                                id<MTLTexture> t = (id<MTLTexture>)dop->obj;
                                [at_t setTexture:t.gpuResourceID atIndex:slot];
                            }
                            arg_dirty = true;
                            break;
                        }
                        case 6:
                            [enc_t setThreadgroupMemoryLength:(NSUInteger)dop->a[1] atIndex:(NSUInteger)dop->a[0]];
                            break;
                        case 7:
                            if (arg_dirty && at_t != nil) {
                                [enc_t setArgumentTable:at_t];
                                arg_dirty = false;
                            }
                            [enc_t dispatchThreadgroups:MTLSizeMake((NSUInteger)dop->a[0], (NSUInteger)dop->a[1], (NSUInteger)dop->a[2])
                                  threadsPerThreadgroup:MTLSizeMake((NSUInteger)dop->a[3], (NSUInteger)dop->a[4], (NSUInteger)dop->a[5])];
                            break;
                        case 8:
                            if (arg_dirty && at_t != nil) {
                                [enc_t setArgumentTable:at_t];
                                arg_dirty = false;
                            }
                            [enc_t dispatchThreads:MTLSizeMake((NSUInteger)dop->a[0], (NSUInteger)dop->a[1], (NSUInteger)dop->a[2])
                             threadsPerThreadgroup:MTLSizeMake((NSUInteger)dop->a[3], (NSUInteger)dop->a[4], (NSUInteger)dop->a[5])];
                            break;
                        case 9: {
                            if (arg_dirty && at_t != nil) {
                                [enc_t setArgumentTable:at_t];
                                arg_dirty = false;
                            }
                            id<MTLBuffer> ib = (id<MTLBuffer>)dop->obj;
                            [enc_t dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)((uint64_t)ib.gpuAddress + dop->a[1])
                                                    threadsPerThreadgroup:MTLSizeMake((NSUInteger)dop->a[2], (NSUInteger)dop->a[3], (NSUInteger)dop->a[4])];
                            break;
                        }
                        case 10: {
                            MTLStages after_s = (dop->a[0] == 0) ? MTLStageDispatch : (MTLStages)dop->a[0];
                            MTLStages before_s = (dop->a[1] == 0) ? MTLStageDispatch : (MTLStages)dop->a[1];
                            [enc_t barrierAfterEncoderStages:after_s
                                         beforeEncoderStages:before_s
                                           visibilityOptions:(MTL4VisibilityOptions)dop->a[2]];
                            break;
                        }
                        case 11:
                            [enc_t copyFromBuffer:(id<MTLBuffer>)dop->obj
                                     sourceOffset:(NSUInteger)dop->a[1]
                                         toBuffer:(id<MTLBuffer>)dop->obj2
                                destinationOffset:(NSUInteger)dop->a[3]
                                             size:(NSUInteger)dop->a[4]];
                            break;
                        case 12:
                            [enc_t fillBuffer:(id<MTLBuffer>)dop->obj
                                        range:NSMakeRange((NSUInteger)dop->a[1], (NSUInteger)dop->a[2])
                                        value:(uint8_t)(dop->a[3] & 0xFFu)];
                            break;
                        case 13: {
                            MTL4TimestampGranularity gran = (dop->a[2] != 0)
                                ? MTL4TimestampGranularityPrecise
                                : MTL4TimestampGranularityRelaxed;
                            [enc_t writeTimestampWithGranularity:gran
                                                        intoHeap:(id<MTL4CounterHeap>)dop->obj
                                                         atIndex:(NSUInteger)dop->a[1]];
                            break;
                        }
                        case 14:
                            if (dop->a[2] > 0) {
                                if (arg_dirty && at_t != nil) {
                                    [enc_t setArgumentTable:at_t];
                                    arg_dirty = false;
                                }
                                [enc_t executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)dop->obj
                                                     withRange:NSMakeRange((NSUInteger)dop->a[1], (NSUInteger)dop->a[2])];
                            }
                            break;
                        case 15:
                        case 16:
                        case 17:
                            break;
                        default:
                            break;
                    }
                }
                [enc_t endEncoding];
                enc_ended = true;
            }

            [cb_t endCommandBuffer];
            cb_ended = true;

            pthread_mutex_lock(&q4->_mu);
            @try {
                if (wait_ev != nil) {
                    [q4_t waitForEvent:wait_ev value:wait_val];
                }
                for (size_t i = 0; i < plan.op_count; i++) {
                    const BmDecodedComputeOp *dop = &plan.dops[i];
                    if (dop->opcode == 16u) {
                        [q4_t waitForEvent:(id<MTLSharedEvent>)dop->obj value:dop->a[1]];
                    }
                }

                const id<MTL4CommandBuffer> cbs[1] = { cb_t };
                [q4_t commit:cbs count:1 options:copts_t];
                committed = true;
                if (is_async) {
                    async_handed_off = true;
                }

                for (size_t i = 0; i < plan.op_count; i++) {
                    const BmDecodedComputeOp *dop = &plan.dops[i];
                    if (dop->opcode == 17u) {
                        [q4_t signalEvent:(id<MTLSharedEvent>)dop->obj value:dop->a[1]];
                    }
                }
                if (sig_ev != nil) {
                    [q4_t signalEvent:sig_ev value:sig_val];
                    user_sig_signaled = true;
                }
                if (!is_async) {
                    [q4_t signalEvent:sync_ev value:1];
                    sync_signaled = true;
                }
            } @finally {
                pthread_mutex_unlock(&q4->_mu);
            }

            if (is_async) {
                if (ctx4 != nil) {
                    ctx4->_pendingFb = [fb retain];
                    ctx4->_pendingEv = [sig_ev retain];
                    ctx4->_pendingVal = sig_val;
                }
                ret = 0;
                goto done;
            }

            [fb wait];
            fb_done = true;
            fb_err = [fb copyError];
            uint64_t gpu_ns = [fb gpuDurationNs];
            g_last_gpu_ns = gpu_ns;
            if (out_gpu_ns != NULL && out_gpu_ns_len >= 1u) {
                *out_gpu_ns = gpu_ns;
            }

            uint64_t ev_timeout = (fb_err != nil) ? 5000u : UINT64_MAX;
            BOOL ev_ok = [sync_ev waitUntilSignaledValue:1 timeoutMS:ev_timeout];
            sync_waited = true;
            if (ev_ok) {
                ev_done = true;
            }
            if (fb_done && ev_done) {
                gpu_done = true;
            }
            if (fb_err != nil) {
                bm_set_nserror("Metal 4 compute pass command buffer failed", fb_err);
                goto done;
            }
            if (!gpu_done) {
                bm_set_err("Metal 4 compute pass did not signal completion");
                goto done;
            }
            ret = 0;
        } else {
            bm_set_err("MTL4ComputeCommandEncoder requires macOS 26.0 or later");
        }
    done:;
    } @catch (id ex) {
        bm_set_exception(ex);
        ret = -1;
    } @finally {
        if (@available(macOS 26.0, *)) {
            if (enc != nil && !enc_ended) {
                @try { [(id<MTL4ComputeCommandEncoder>)enc endEncoding]; } @catch (id ignored) { (void)ignored; }
            }
            if (cb_active != nil && cb_begun && !cb_ended) {
                @try { [(id<MTL4CommandBuffer>)cb_active endCommandBuffer]; } @catch (id ignored) { (void)ignored; }
            }
            if (committed && !is_async && !fb_done && fb != nil) {
                @try {
                    [fb wait];
                    fb_done = true;
                    if (fb_err == nil) {
                        fb_err = [fb copyError];
                    }
                } @catch (id ignored) { (void)ignored; }
            }
            if (committed && !is_async && !ev_done && !sync_waited && q4 != nil && sync_ev != nil) {
                @try {
                    if (!sync_signaled) {
                        pthread_mutex_lock(&q4->_mu);
                        @try {
                            [(id<MTL4CommandQueue>)q4->_queue signalEvent:sync_ev value:1];
                            sync_signaled = true;
                        } @finally {
                            pthread_mutex_unlock(&q4->_mu);
                        }
                    }
                    uint64_t retry_timeout = (fb_err != nil) ? 5000u : UINT64_MAX;
                    BOOL ok = [sync_ev waitUntilSignaledValue:1 timeoutMS:retry_timeout];
                    sync_waited = true;
                    if (ok) {
                        ev_done = true;
                    }
                } @catch (id ignored) { (void)ignored; }
            }
            if (fb_done && ev_done) {
                gpu_done = true;
            }
        }
        if (ctx4 != nil && ctx_locked) {
            // If an exception occurred after an async commit before recording pending state,
            // prevent reusing this context until feedback completes.
            if (async_handed_off && ctx4->_pendingFb == nil && fb != nil) {
                ctx4->_pendingFb = [fb retain];
                if (user_sig_signaled && sig_ev != nil) {
                    ctx4->_pendingEv = [sig_ev retain];
                    ctx4->_pendingVal = sig_val;
                }
            }
            // If a synchronous commit failed/timed out before confirmed GPU completion, keep
            // tracking pending completion (or poison when no completion signal was enqueued)
            // so _allocator reset / _stagingBuf writes cannot race an in-flight GPU.
            if (committed && !is_async && !gpu_done) {
                if (ctx4->_pendingFb == nil && fb != nil) {
                    ctx4->_pendingFb = [fb retain];
                }
                if (sync_signaled && sync_ev != nil) {
                    if (ctx4->_pendingEv == nil) {
                        ctx4->_pendingEv = [sync_ev retain];
                        ctx4->_pendingVal = 1;
                    }
                } else {
                    ctx4->_poisoned = YES;
                }
            }
            pthread_mutex_unlock(&ctx4->_mu);
        }
        bool can_release_inflight = (!committed || gpu_done || async_handed_off);
        bm_release_nothrow(prev_err);
        bm_release_nothrow(fb_err);
        bm_release_nothrow(fb);
        bm_release_nothrow(retain_box);
        bm_release_nothrow(copts);
        bm_release_nothrow(temp_staging_rsd);
        bm_release_nothrow(temp_rsd);
        bm_release_nothrow(temp_atd);
        bm_release_inflight_nothrow(can_release_inflight, sync_ev);
        bm_release_inflight_nothrow(can_release_inflight, temp_staging_rs);
        bm_release_inflight_nothrow(can_release_inflight, temp_staging);
        bm_release_inflight_nothrow(can_release_inflight, temp_rs);
        bm_release_inflight_nothrow(can_release_inflight, temp_at);
        bm_release_inflight_nothrow(can_release_inflight, temp_cb);
        bm_release_inflight_nothrow(can_release_inflight, temp_alloc);
        bm_free_compute_pass(&plan, can_release_inflight);
        bm_release_inflight_nothrow(can_release_inflight, sig_ev);
        bm_release_inflight_nothrow(can_release_inflight, wait_ev);
        bm_release_inflight_nothrow(can_release_inflight, ctx4);
        bm_release_inflight_nothrow(can_release_inflight, q4);
        bm_pop_pool_nothrow(pool);
    }
    return ret;
}
