#!/usr/bin/env python3
"""Lossless Q4 layout for a 16x16 Metal cooperative fragment on Apple GPUs.

Base packing follows MLX byte order. For each 16x16 tile, two rows eight apart
contribute four nibbles apiece to the same lane word. Store full tiles in the
order consumed by a SIMD group. Keep the two 16-bit affine fields intact.
"""
import numpy as np


LAYOUT = "apple-fragment16-q4-v1"
ROW_MAJOR = "affine-pair-v1"
MIXED = "apple-fragment16-q3q4-v1"
LANES = "apple-fragment16-q3q4-v2"
FRAGMENTS = (LAYOUT, MIXED, LANES)
MIXED_FORMATS = (MIXED, LANES)


def layout_version(layout):
    return {ROW_MAJOR:"1", LAYOUT:"2", MIXED:"3", LANES:"4"}[layout]


def is_fragment(layout, key, bits):
    if layout not in (ROW_MAJOR, *FRAGMENTS):
        raise ValueError(f"Unknown affine layout {layout}")
    # Embeddings are individual row gathers. Only linear projections are tiled.
    embedding = key.removesuffix(".weight") == "embed_tokens"
    if bits == 3 and (embedding or layout not in MIXED_FORMATS):
        raise ValueError("Q3 requires a tiled projection in a mixed checkpoint")
    return layout in FRAGMENTS and bits in (3, 4) and not embedding


def pack16(codes):
    if codes.dtype != np.uint32 or codes.ndim != 2 or codes.shape[0] % 16 or codes.shape[1] % 2:
        raise ValueError("Expected a matrix of full 16x16 Q4 tiles")
    n, k8 = codes.shape
    # Tile lane bits, from high to low: row[2], col[3], row[1:0], col[2].
    pairs = codes.view("<u2").reshape(n//16,2,2,4,k8//2,2,2)
    a = pairs[:,0].transpose(0,3,1,4,2,5).astype("<u4")
    b = pairs[:,1].transpose(0,3,1,4,2,5).astype("<u4")
    return np.ascontiguousarray(a | b << 16).reshape(codes.shape)


def unpack16(codes):
    if codes.dtype!=np.uint32 or codes.ndim!=2 or codes.shape[0]%16 or codes.shape[1]%2:
        raise ValueError("Expected full cooperative-matrix tiles")
    n,k8=codes.shape
    words=codes.reshape(n//16,k8//2,2,2,4,2).transpose(0,2,4,1,3,5)
    half=np.stack([np.uint16(words & 65535),np.uint16(words >> 16)],axis=1)
    return np.ascontiguousarray(half).view("<u4").reshape(codes.shape)



def _shape3(codes):
    if (codes.dtype != np.uint32 or codes.ndim != 2 or codes.shape[0] % 16
            or not codes.size or codes.shape[1] % 6):
        raise ValueError("Expected a U32 matrix with full 16×64 Q3 strips")
    n,words=codes.shape
    return n,words*32//3


def pack3_16(codes):
    """Turn a little-endian Q3 stream into 16×64 strips for the M5.

    A lane needs four adjacent columns of the low row and four of the
    high row. Store its 24 bits in two aligned arrays of 16 and 8 bits.
    Four adjacent K tiles fill 384 B. Neither array straddles a cache
    line at the start of a strip. The shader never reads a fourth byte.
    """
    n,k=_shape3(codes)
    a,b,c=np.ascontiguousarray(codes).view("<u2").reshape(n,k//16,3).transpose(2,0,1)
    quads=np.stack([a & 4095, (a >> 12) | ((b & 255) << 4),
                    (b >> 8) | ((c & 15) << 8), c >> 4],axis=2)
    # [row block, row half, row high, row low, tile, col high, col low].
    pairs=quads.reshape(n//16,2,2,4,k//16,2,2)
    lo,hi=(pairs[:,z].transpose(0,3,1,4,2,5).reshape(-1,128) for z in (0,1))
    result=np.empty((len(lo),384),dtype=np.uint8)
    result[:,:256].view("<u2")[:]=lo | (hi << 12)
    result[:,256:]=hi >> 4
    return result.view("<u4").reshape(codes.shape)


def unpack3_16(codes):
    """Inverse permutation for independent MLX model scoring and CPU tests."""
    n,k=_shape3(codes)
    buf=np.ascontiguousarray(codes).view("u1").reshape(-1,384)
    low=buf[:,:256].view("<u2")
    lanes=np.stack([low & 4095, (low >> 12) | (buf[:,256:].astype("<u2") << 4)],axis=2)
    quads=lanes.reshape(n//16,k//16,2,2,4,2,2).transpose(0,1,6,2,3,4,5).transpose(0,2,3,5,1,4,6).reshape(n,k//16,4)
    a,b,c,d=quads.transpose(2,0,1)
    words=np.stack([a | (b << 12), (b >> 4) | (c << 8), (c >> 8) | (d << 4)],axis=-1)
    return np.ascontiguousarray(words).reshape(n,-1).view("<u4")


def zip3_16(codes):
    """Rearrange one v1 mixed projection for four synchronous K steps.

    Three aligned 128-byte reads cover 32 lanes × 4 tiles × 24 bits.
    A thread obtains the first three codes in the low bits and assembles
    the fourth from the three high bytes. Neither code nor BF16 pair changes.
    """
    _shape3(codes)
    old = np.ascontiguousarray(codes).view("u1").reshape(-1,384)
    low = old[:,:256].view("<u2").reshape(-1,4,32).astype("<u4")
    low |= old[:,256:].reshape(-1,4,32).astype("<u4") << 16
    a,b,c,d = low.transpose(1,0,2)
    return np.ascontiguousarray(np.stack([a | (d << 24), b | ((d >> 8) << 24),
                                           c | ((d >> 16) << 24)], axis=1)).reshape(codes.shape)


def unzip3_16(codes):
    """Convert lane triples into split strips for old readers and validation."""
    _shape3(codes)
    a,b,c = np.ascontiguousarray(codes).reshape(-1,3,32).transpose(1,0,2)
    d = (a >> 24) | ((b >> 24) << 8) | ((c >> 24) << 16)
    raw = np.stack([a & 0xffffff, b & 0xffffff, c & 0xffffff, d], axis=1).reshape(-1,128)
    result = np.empty((len(d),384),dtype=np.uint8)
    result[:,:256].view("<u2")[:] = raw & 65535
    result[:,256:] = (raw >> 16).astype(np.uint8)
    return result.view("<u4").reshape(codes.shape)


def pack3_lanes(codes):
    return zip3_16(pack3_16(codes))


def unpack_codes(codes, bits, layout):
    if bits == 3:
        if layout not in MIXED_FORMATS:
            raise ValueError("Q3 requires a mixed layout")
        return unpack3_16(unzip3_16(codes) if layout == LANES else codes)
    if bits != 4 or layout not in FRAGMENTS:
        raise ValueError("Expected a Q3 or Q4 linear projection")
    return unpack16(codes)

def scales16(sb):
    if sb.dtype!=np.uint32 or sb.ndim!=2 or sb.shape[0]%16:
        raise ValueError("Expected a two-dimensional U32 affine table")
    n,g=sb.shape
    return np.ascontiguousarray(sb.reshape(n//16,2,8,g).transpose(0,3,2,1)).reshape(sb.shape)


def unscale16(sb):
    n,g=sb.shape
    return np.ascontiguousarray(sb.reshape(n//16,g,8,2).transpose(0,3,2,1)).reshape(sb.shape)

def pack_pairs(codes, affine, tiled, chunk=4096, *, bits=4, lanes=False):
    if codes.shape[0]!=affine.shape[0] or chunk<=0 or chunk%16:
        raise ValueError("Invalid packed row span or chunk size")
    if lanes and (not tiled or bits!=3):
        raise ValueError("Coalesced lanes require a Q3 fragment")
    for i in range(0, len(codes), chunk):
        w = codes[i:i+chunk]
        sb = affine[i:i+chunk]
        if tiled:
            yield (pack3_lanes(w) if lanes else pack3_16(w) if bits == 3 else pack16(w)), scales16(sb)
        else:
            if bits == 3:
                raise ValueError("Q3 is available only for fragment matrices")
            yield w,sb
