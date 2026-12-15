"""Clean edges where the person's real hair and hands lie over the robe (the last step of live_puppet.RobePlacer).

Why: the parser's mask of "what stays in front" keeps a rim of the person's own clothes: blue T-shirt between dark curls,
grey hoodie at the hair's tips, a white line round a dark hand; and fingers get a jagged outline.

    blend_on_top(im, res, top, hide, masks, x0, y0, x1, y1) -> picture of the region (BGR, uint8)

takes the place of cv2.blendLinear(im, res, top, 1 - top): the same arguments as RobePlacer.put_on_top.

Hair. Around every border between hair and something that was replaced (own clothes, bare skin, wall under the robe) the
two colours are measured in cells of 16 px: the hair's (mean, spread) and what is behind it (mean, spread). The best
straight line between the two in colour space (linear discriminant, like a ruler laid through both colour clouds) gives
every pixel a number p: 1 = hair, 0 = clothes. p becomes the transparency in a band of about 25 px on both sides of the
border, so curls and tips outside the parser's mask come back and clothes inside the mask go away; and a pixel that is
part clothes gets its colour from the hair around it (its own brightness stays). The measuring is done twice: the second
time only from pixels that the first time called clean. Where the two colours are too alike, or the check on sure hair
and sure clothes fails, or a pixel has a third colour (earring, wall), the parser's mask stays as it is: everything
fades smoothly between the two ways. Face, ears, neck: not touched. Where res is the camera picture nothing changes.

Hands. Pixels that look like the clothes are cut off, but only from the outline inwards and at most 5 px deep. Not cut:
a third colour (painted nail, ring: neither the hand nor the clothes right outside, nor a colour that the clothes around
have anywhere), and a hand over bare skin (what lies behind has the hand's own colour). Small holes inside the hand's mask
(a shining nail) are filled; the outline is smoothed and pulled in by about a pixel (thin fingers less); the edge gets the
colour from inside the hand; tiny pieces that the parser does not call a hand go away, and so does a bit of wrist beyond
the cuff. (A nail that has the colour of the clothes, e.g. white before a white shirt in a far too bright picture, cannot
be told apart: up to 5 px of it can be lost.)

Speed: the per-pixel work is written in C (below) and compiled once with gcc (5-10 s at the very first import; the
library is kept in __pycache__). Why C: numpy needs several hundred small calls, and the live server has other Python threads
running, each call would have to wait for them; the C code is three calls and lets the other threads run. If there is no
compiler, blend_on_top does today's plain blending and says so once in the log.
"""
import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
import threading

import cv2
import numpy as np

log = logging.getLogger("live_edges")

# ------------------------------------------------------------------------------------------- settings
HAIR = dict(
    lo=0.12, hi=0.82,             # p below lo: see-through, above hi: solid
    chroma0=0.75, chroma1=1.1,    # p below chroma0: the pixel takes the hair's colour, above chroma1: it keeps its own
    far_w=0.2, eps=45.0,          # weight of far samples; smallest spread of the colours (noise)
    luma1=0.45,                   # how mixed a pixel must be before its brightness is corrected too
    sep0=4.0, sep1=12.0,          # how far apart hair and clothes must be (squared, in spreads): below sep0 today's mask
    smp0=0.004, smp1=0.03,        # how many clean samples there must be near
    odd0=1.3, odd1=2.6,           # pixels farther than this (in spreads) from both colours keep today's mask
    err0=0.06, err1=0.25,         # self check: share of sure hair / sure clothes that looks like the other side
    in0=0.93, in1=0.985, out0=0.02, out1=0.1,     # the band: how deep inside, how far outside
    pure0=0.7, pure1=1.0, pureb0=0.6, pureb1=0.95,  # what counts as a clean sample of hair, of clothes
    near1=1.5, near2=0.9,         # how far samples are gathered, in cells of 16 px (first, second round)
    strict=0.1,                   # outside the parser's mask p must be this much higher
    fine=0.5)                     # how much of the finest brightness detail goes into the transparency (1 = all)
HAND = dict(
    eps=60.0, sep0=5.0, sep1=14.0, err0=0.08, err1=0.3,
    cut0=0.3, cut1=0.6, deep=0.25,   # p below cut0: clothes, above cut1: hand; deep inside p counts as this much higher
    sig=1.6, e0=0.52, e1=0.92,       # smoothing of the outline (px) and the part of it that becomes the new edge
    drop0=40.0, drop1=80.0,          # pieces smaller than this (px) go away if the parser does not call them a hand
    smp0=0.004, smp1=0.03, near1=1.0, near2=0.75, far_w=0.2,
    odd0=24.0, odd1=48.0,            # a third colour (painted nail, ring, glint): this far (grey levels) from clothes and hand: not cut
    like0=9.0, like1=24.0,           # clothes and hand differ less than this (grey levels, the shade not counted): no cut
    many0=0.0008, many1=0.003,      # share of the clothes around the hand with the pixel's colour: above many1 it is not a third colour
    hole0=100.0, hole1=200.0)        # holes in the middle of the hand smaller than this (px) are filled
HAND_STEPS, HAND_CELL = 5, 4         # depth of the cut in px; cell of the colour statistics in quarter pixels

# ------------------------------------------------------------------------------------------- the C part
C_SOURCE = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef float f32;
typedef uint8_t u8;
#define I static inline __attribute__((always_inline))
#define R restrict
I f32 mn(f32 a, f32 b) { return a < b ? a : b; }
I f32 mx(f32 a, f32 b) { return a > b ? a : b; }
I f32 c01(f32 x) { return mn(mx(x, 0.f), 1.f); }
I f32 lin(f32 x, f32 lo, f32 hi) { return c01((x - lo) / (hi - lo)); }                 /* ramp 0..1 */
I f32 stp(f32 x, f32 lo, f32 hi) { f32 t = lin(x, lo, hi); return t * t * (3 - 2 * t); } /* smooth ramp 0..1 */
I int cl(int x, int n) { return x < 0 ? 0 : x >= n ? n - 1 : x; }
#define MAXW 1920                                                                       /* widest region */

/* work memory: one block, given by the caller (Pic.mem), cut into pieces */
static __thread struct { char *p; size_t at, size; } A_;
static int arena(char *p, size_t size) { A_.p = (char *)(((uintptr_t)p + 63) & ~(uintptr_t)63); A_.size = size - (size_t)(A_.p - p); A_.at = 0; return 1; }
static f32 *room(size_t n) {
    size_t b = (n * sizeof(f32) + 127) & ~(size_t)63; f32 *r;
    if (A_.at + b > A_.size) return 0;
    r = (f32 *)(A_.p + A_.at); A_.at += b; return r;
}

static void split3(const u8 *R c, f32 *R b, f32 *R g, f32 *R r, int n) { for (int x = 0; x < n; x++) { b[x] = c[3 * x]; g[x] = c[3 * x + 1]; r[x] = c[3 * x + 2]; } }
static void put3(u8 *R o, const f32 *R b, const f32 *R g, const f32 *R r, int n) {
    for (int x = 0; x < n; x++) { o[3 * x] = (u8)(int)mn(mx(b[x], 0), 255.f); o[3 * x + 1] = (u8)(int)mn(mx(g[x], 0), 255.f); o[3 * x + 2] = (u8)(int)mn(mx(r[x], 0), 255.f); }
}
static void mix(const f32 *R a, const f32 *R b, f32 t, f32 *R d, int n) { for (int x = 0; x < n; x++) d[x] = a[x] + t * (b[x] - a[x]); }
static void axpy2(f32 *R o, const f32 *R a, const f32 *R b, f32 q, int n) { for (int x = 0; x < n; x++) o[x] += q * (a[x] + b[x]); }
static void scale(f32 *R o, const f32 *R a, f32 q, int n) { for (int x = 0; x < n; x++) o[x] = q * a[x]; }

/* Gaussian blur of a map, in place, borders repeated; t: room for the map */
static void blur(f32 *R a, int h, int w, f32 s, f32 *R t) {
    int r = (int)ceilf(3 * s); f32 k[32], sum = 0, line[MAXW + 128], *L = line + 64;
    if (r > 30) r = 30;
    for (int i = 0; i <= r; i++) { k[i] = expf(-0.5f * i * i / (s * s)); sum += i ? 2 * k[i] : k[i]; }
    for (int i = 0; i <= r; i++) k[i] /= sum;
    for (int y = 0; y < h; y++) {
        f32 *o = a + (size_t)y * w;
        memcpy(L, o, w * sizeof(f32));
        for (int i = 1; i <= r; i++) { L[-i] = L[0]; L[w - 1 + i] = L[w - 1]; }
        scale(o, L, k[0], w);
        for (int i = 1; i <= r; i++) axpy2(o, L - i, L + i, k[i], w);
    }
    memcpy(t, a, (size_t)h * w * sizeof(f32));
    for (int y = 0; y < h; y++) {
        f32 *o = a + (size_t)y * w;
        scale(o, t + (size_t)y * w, k[0], w);
        for (int i = 1; i <= r; i++) axpy2(o, t + (size_t)cl(y - i, h) * w, t + (size_t)cl(y + i, h) * w, k[i], w);
    }
}
/* enlarge a row n -> n * f (pixel centres as in cv2.resize) */
static void uprow2(const f32 *R s, int n, f32 *R d) {
    d[0] = s[0]; d[2 * n - 1] = s[n - 1];
    for (int x = 0; x + 1 < n; x++) { d[2 * x + 1] = .75f * s[x] + .25f * s[x + 1]; d[2 * x + 2] = .25f * s[x] + .75f * s[x + 1]; }
}
static void uprow(const f32 *R s, int n, int f, f32 *R d) {
    if (f == 2) { uprow2(s, n, d); return; }
    int g = f / 2;
    for (int k = 0; k < g; k++) { d[k] = s[0]; d[n * f - 1 - k] = s[n - 1]; }
    for (int c = 0; c + 1 < n; c++) {
        f32 a = s[c], e = (s[c + 1] - a) / f; f32 *R o = d + c * f + g;
        for (int k = 0; k < f; k++) o[k] = a + e * (k + 0.5f);
    }
}
/* row y of the map m (h x w) enlarged f times: up and down only */
static void mixrow(const f32 *R m, int h, int w, int f, int y, f32 *R d) {
    f32 v = (y + 0.5f) / f - 0.5f; int i = (int)floorf(v);
    mix(m + (size_t)cl(i, h) * w, m + (size_t)cl(i + 1, h) * w, v - i, d, w);
}
I void row_up(const f32 *m, int h, int w, int f, int y, f32 *tmp, f32 *d) { mixrow(m, h, w, f, y, tmp); uprow(tmp, w, f, d); }
static void up(const f32 *m, int h, int w, int f, f32 *o) { f32 r[MAXW]; for (int y = 0; y < h * f; y++) row_up(m, h, w, f, y, r, o + (size_t)y * w * f); }
static void down2(const f32 *R a, int h, int w, f32 *R o) {
    for (int y = 0; y < h / 2; y++) { const f32 *R p = a + (size_t)2 * y * w, *R q = p + w; f32 *R r = o + (size_t)y * (w / 2);
        for (int x = 0; x < w / 2; x++) r[x] = 0.25f * (p[2 * x] + p[2 * x + 1] + q[2 * x] + q[2 * x + 1]); }
}

/* ------------------------------------------------------------------ the two-colour model of every cell */
enum { V0, V1, V2, V3, C0, C1, C2, D0, D1, D2, H0, H1, H2, SEP, SIG, YD, IYH, GG, NA, NB, NM };
/* weighted samples of one row into the 10 moment maps of a side; f samples per cell across */
static void sample(f32 *R M, int n, const f32 *R w, const f32 *R b, const f32 *R g, const f32 *R r, int wc, int f, int row) {
    for (int c = 0; c < wc; c++) {
        f32 s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0, s8 = 0, s9 = 0; f32 *R m = M + (size_t)row * wc + c;
        for (int k = c * f; k < c * f + f; k++) {
            f32 W = w[k], wb = W * b[k], wg = W * g[k], wr = W * r[k];
            s0 += W; s1 += wb; s2 += wg; s3 += wr; s4 += wb * b[k]; s5 += wb * g[k]; s6 += wb * r[k]; s7 += wg * g[k]; s8 += wg * r[k]; s9 += wr * r[k];
        }
        m[0] += s0; m[n] += s1; m[2 * n] += s2; m[3 * n] += s3; m[4 * n] += s4; m[5 * n] += s5; m[6 * n] += s6; m[7 * n] += s7; m[8 * n] += s8; m[9 * n] += s9;
    }
}
/* M: 20 moment maps (10 in front, 10 behind), hc x wc each -> m: NM maps. p = V.(b, g, r, 1) is 1 at the mean colour in front (H),
   0 at the mean colour behind (C), with the least noise (linear discriminant). */
static void fit(f32 *R M, int hc, int wc, f32 q, f32 near, f32 far_w, f32 eps, f32 *R o, f32 *R T) {
    int n = hc * wc; f32 *F = T + n;
    for (int i = 0; i < 20 * n; i++) M[i] *= q;
    memcpy(o + NA * n, M, n * sizeof(f32)); memcpy(o + NB * n, M + 10 * n, n * sizeof(f32));
    blur(o + NA * n, hc, wc, 1.5f, T); blur(o + NB * n, hc, wc, 1.5f, T);
    for (int k = 0; k < 20; k++) {
        f32 *m = M + k * n;
        memcpy(F, m, n * sizeof(f32)); blur(F, hc, wc, 3.f, T); blur(m, hc, wc, near, T);
        for (int i = 0; i < n; i++) m[i] += far_w * F[i];
    }
    const f32 *R a = M, *R b = M + 10 * n;
    for (int i = 0; i < n; i++) {
        f32 ia = 1 / (a[i] + 1e-5f), ib = 1 / (b[i] + 1e-5f);
        f32 h0 = a[i + n] * ia, h1 = a[i + 2 * n] * ia, h2 = a[i + 3 * n] * ia, c0 = b[i + n] * ib, c1 = b[i + 2 * n] * ib, c2 = b[i + 3 * n] * ib;
        f32 bb = .5f * (a[i + 4 * n] * ia - h0 * h0 + b[i + 4 * n] * ib - c0 * c0), bg = .5f * (a[i + 5 * n] * ia - h0 * h1 + b[i + 5 * n] * ib - c0 * c1);
        f32 br = .5f * (a[i + 6 * n] * ia - h0 * h2 + b[i + 6 * n] * ib - c0 * c2), gg = .5f * (a[i + 7 * n] * ia - h1 * h1 + b[i + 7 * n] * ib - c1 * c1);
        f32 gr = .5f * (a[i + 8 * n] * ia - h1 * h2 + b[i + 8 * n] * ib - c1 * c2), rr = .5f * (a[i + 9 * n] * ia - h2 * h2 + b[i + 9 * n] * ib - c2 * c2);
        f32 vy = 0.01f * bb + 0.35f * gg + 0.09f * rr, sg = sqrtf(mx(bb + gg + rr, 0));
        bb += eps; gg += eps; rr += eps;
        f32 d0 = h0 - c0, d1 = h1 - c1, d2 = h2 - c2;
        f32 a11 = gg * rr - gr * gr, a12 = br * gr - bg * rr, a13 = bg * gr - br * gg, a22 = bb * rr - br * br, a23 = bg * br - bb * gr, a33 = bb * gg - bg * bg;
        f32 z = 1 / (bb * a11 + bg * a12 + br * a13);
        f32 v0 = (a11 * d0 + a12 * d1 + a13 * d2) * z, v1 = (a12 * d0 + a22 * d1 + a23 * d2) * z, v2 = (a13 * d0 + a23 * d1 + a33 * d2) * z;
        f32 sep = v0 * d0 + v1 * d1 + v2 * d2; z = 1 / mx(sep, 1e-6f); v0 *= z; v1 *= z; v2 *= z;
        f32 yd = .114f * d0 + .587f * d1 + .299f * d2, yh = .114f * h0 + .587f * h1 + .299f * h2;
        o[V0 * n + i] = v0; o[V1 * n + i] = v1; o[V2 * n + i] = v2; o[V3 * n + i] = -(v0 * c0 + v1 * c1 + v2 * c2);
        o[C0 * n + i] = c0; o[C1 * n + i] = c1; o[C2 * n + i] = c2; o[D0 * n + i] = d0; o[D1 * n + i] = d1; o[D2 * n + i] = d2;
        o[H0 * n + i] = h0; o[H1 * n + i] = h1; o[H2 * n + i] = h2; o[SEP * n + i] = sep; o[SIG * n + i] = sg;
        o[YD * n + i] = yd; o[IYH * n + i] = 1 / mx(yh, 4); o[GG * n + i] = yd / (yd * yd + vy + 150);
    }
}

/* ------------------------------------------------------------------ the pictures */
typedef struct {
    const u8 *im, *res; const f32 *top; u8 *out; long im_s, res_s, top_s, out_s; int h, w;             /* full size; _s: bytes per row */
    const u8 *im2, *hands2, *arms2; int h2, w2;                                                                /* half size, padded to multiples of 8 */
    const u8 *im4, *rep4, *t4, *head4, *face4, *bg4, *tdil, *tero; int h4, w4;                          /* quarter size */
    f32 *dbg_conf, *dbg_cut;                                                                            /* maps for looking at, or 0 */
    char *mem; size_t mem_size;                                                                        /* work memory */
} Pic;

/* today's blending, exactly as cv2.blendLinear(im, res, top, 1 - top) */
int edges_base(const Pic *P) {
    for (int y = 0; y < P->h; y++) {
        const u8 *R a = P->im + y * P->im_s, *R b = P->res + y * P->res_s; const f32 *R t = (const f32 *)((const char *)P->top + y * P->top_s); u8 *R o = P->out + y * P->out_s;
        int x = 0;
        while (x < P->w) {
            int e = x + 16 < P->w ? x + 16 : P->w, z = 1, f = 1;
            for (int k = x; k < e; k++) { z &= t[k] <= 0.f; f &= t[k] >= 1.f; }
            if (z) memcpy(o + 3 * x, b + 3 * x, 3 * (e - x)); else if (f) memcpy(o + 3 * x, a + 3 * x, 3 * (e - x));
            else for (int k = x; k < e; k++) { f32 T = t[k], U = 1 - T, q = 1.f / (T + U + 1e-5f); for (int c = 0; c < 3; c++) o[3 * k + c] = (u8)(int)nearbyintf((a[3 * k + c] * T + b[3 * k + c] * U) * q); }
            x = e;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ hair */
typedef struct { f32 lo, hi, chroma0, chroma1, far_w, eps, luma1, sep0, sep1, smp0, smp1, odd0, odd1, err0, err1, in0, in1, out0, out1, pure0, pure1, pureb0, pureb1, near1, near2, strict, fine; } Par;

static void hair_p(int n, const f32 *R v0, const f32 *R v1, const f32 *R v2, const f32 *R v3, const f32 *R k0, const f32 *R k1, const f32 *R k2, const f32 *R d0, const f32 *R d1, const f32 *R d2,
                   const f32 *R b, const f32 *R g, const f32 *R r, f32 *R p_, f32 *R r_) {
    for (int x = 0; x < n; x++) {
        f32 p = v0[x] * b[x] + v1[x] * g[x] + v2[x] * r[x] + v3[x], q = c01(p);
        f32 e0 = b[x] - k0[x] - q * d0[x], e1 = g[x] - k1[x] - q * d1[x], e2 = r[x] - k2[x] - q * d2[x];
        p_[x] = p; r_[x] = e0 * e0 + e1 * e1 + e2 * e2;
    }
}
static void hair_half(int n, const Par *Q, const f32 *R b, const f32 *R g, const f32 *R r, const f32 *R v0, const f32 *R v1, const f32 *R v2, const f32 *R v3, const f32 *R h0, const f32 *R h1, const f32 *R h2,
                      const f32 *R yd, const f32 *R iyh, const f32 *R gg, const f32 *R cf, const f32 *R bi, const f32 *R rep, f32 *R u0, f32 *R u1, f32 *R oc, f32 *R e0, f32 *R e1, f32 *R e2) {
    const f32 lo = Q->lo, sc = 1 / (Q->hi - Q->lo), c0 = Q->chroma0, c1 = Q->chroma1, l1 = Q->luma1, fn = Q->fine;
    for (int x = 0; x < n; x++) {
        f32 Y = .114f * b[x] + .587f * g[x] + .299f * r[x], p = v0[x] * b[x] + v1[x] * g[x] + v2[x] * r[x] + v3[x];
        f32 d = mn(mx(1 - p, 0), 1.2f), k = mn(mx((Y + d * lin(d, 0, l1) * yd[x]) * iyh[x], .45f), 2.2f), w = (1 - lin(p, c0, c1)) * cf[x] * rep[x];
        e0[x] = w * (h0[x] * k - b[x]); e1[x] = w * (h1[x] * k - g[x]); e2[x] = w * (h2[x] * k - r[x]);
        f32 gf = gg[x] * fn; u0[x] = (p - gf * Y + bi[x] - lo) * sc; u1[x] = gf * sc; oc[x] = cf[x];
    }
}
static void hair_full(int n, const f32 *R b, const f32 *R g, const f32 *R r, const f32 *R rb, const f32 *R rg, const f32 *R rr, f32 *R ob, f32 *R og, f32 *R or_, const f32 *R tp,
                      const f32 *R u0, const f32 *R u1, const f32 *R cf, const f32 *R e0, const f32 *R e1, const f32 *R e2) {
    for (int x = 0; x < n; x++) {
        f32 T = tp[x], Y = .114f * b[x] + .587f * g[x] + .299f * r[x], q = c01(u0[x] + u1[x] * Y), a = T + cf[x] * (q - T), da = a - T;
        f32 rd = lin(mx(mx(fabsf(b[x] - rb[x]), fabsf(g[x] - rg[x])), fabsf(r[x] - rr[x])), 4, 20), ac = a * rd;   /* colour fix only where the robe changed the pixel */
        /* new - today = a * F + (1 - a) * res - (T * im + (1 - T) * res), F = im + e */
        ob[x] += .5f + da * (b[x] - rb[x]) + ac * (mn(mx(b[x] + e0[x], 0), 255) - b[x]);
        og[x] += .5f + da * (g[x] - rg[x]) + ac * (mn(mx(g[x] + e1[x], 0), 255) - g[x]);
        or_[x] += .5f + da * (r[x] - rr[x]) + ac * (mn(mx(r[x] + e2[x], 0), 255) - r[x]);
    }
}
static void load_quarter(const Pic *P, int ox, int oy, int H, int W, f32 *B, f32 *G, f32 *Rr) {
    for (int y = 0; y < H; y++) split3(P->im4 + 3 * ((size_t)(y + oy) * P->w4 + ox), B + (size_t)y * W, G + (size_t)y * W, Rr + (size_t)y * W, W);
}

/* Hair over clothes. The box is in cells of 16 px. Adds (new - today) to out. */
int edges_hair(const Pic *P, const Par *Q, int ix0, int iy0, int ix1, int iy1) {
    int w4 = P->w4, HC = P->h4 / 4, WC = w4 / 4;
    int ox0 = cl(ix0 - 4, WC), oy0 = cl(iy0 - 4, HC), ox1 = cl(ix1 + 3, WC) + 1, oy1 = cl(iy1 + 3, HC) + 1;
    int hc = oy1 - oy0, wc = ox1 - ox0, n = hc * wc, H = hc * 4, W = wc * 4, N = H * W, h8 = H / 2, w8 = W / 2, n8 = h8 * w8, S = W * 2, FW = W * 4;
    if (FW > MAXW || !arena(P->mem, P->mem_size)) return 1;
    f32 *B = room(N), *G = room(N), *Rr = room(N), *t = room(N), *rp = room(N), *nf = room(N), *a4 = room(N), *b4 = room(N), *X = room(W), *r2 = room(W), *inv = room(N);
    f32 *conf = room(N), *bias = room(N), *tmp = room(N + 4 * (size_t)n), *ins4 = room(N), *e4 = room(N), *f4 = room(N);
    f32 *t8 = room(n8), *s8 = room(n8), *sd8 = room(n8), *q8 = room(n8), *c8 = room(n8), *hd = room(n8), *hn = room(n8), *fn = room(n8), *A8 = room(n8), *B8 = room(n8), *p8 = room(3 * (size_t)n8);
    f32 *M = room(20 * (size_t)n), *m = room(NM * (size_t)n), *rates = room(4 * (size_t)n), *eo = room(n), *ei = room(n);
    int U = W + 64; f32 *u = room(16 * (size_t)U), *lo = room(wc + 64);
    size_t org = (size_t)oy0 * 4 * w4 + ox0 * 4;
    if (!lo) return 1;
    load_quarter(P, ox0 * 4, oy0 * 4, H, W, B, G, Rr);
    for (int y = 0; y < H; y++) {
        const u8 *R T = P->t4 + org + (size_t)y * w4, *R r = P->rep4 + org + (size_t)y * w4, *R fc = P->face4 + org + (size_t)y * w4;
        f32 *R t_ = t + (size_t)y * W, *R r_ = rp + (size_t)y * W, *R n_ = nf + (size_t)y * W, *R a_ = a4 + (size_t)y * W, *R b_ = b4 + (size_t)y * W;
        for (int x = 0; x < W; x++) { f32 q = T[x] * (1 / 255.f), k = lin(r[x], 4, 20), f = 1 - lin(fc[x], .1f * 255, .4f * 255); t_[x] = q; r_[x] = k; n_[x] = f; a_[x] = f * q; b_[x] = k * (1 - q); }
    }
    down2(t, H, W, t8); down2(a4, H, W, A8); down2(b4, H, W, B8); down2(B, H, W, p8); down2(G, H, W, p8 + n8); down2(Rr, H, W, p8 + 2 * n8);
    memcpy(s8, t8, n8 * 4); blur(s8, h8, w8, .9f, tmp); memcpy(sd8, t8, n8 * 4); blur(sd8, h8, w8, 1.75f, tmp);

    /* round 1: sure hair and sure clothes by their depth inside / outside the mask */
    for (int i = 0; i < n8; i++) { f32 s = s8[i] * s8[i], q = 1 - s8[i]; q *= q; A8[i] *= s * s * s + .01f; B8[i] *= q * q * q + .01f; }
    memset(M, 0, 20 * (size_t)n * 4);
    for (int y = 0; y < h8; y++) { const f32 *b = p8 + (size_t)y * w8, *g = b + n8, *r = g + n8; sample(M, n, A8 + (size_t)y * w8, b, g, r, wc, 2, y / 2); sample(M + 10 * n, n, B8 + (size_t)y * w8, b, g, r, wc, 2, y / 2); }
    fit(M, hc, wc, .25f, Q->near1, Q->far_w, Q->eps, m, tmp);

    /* round 2: only clean samples (p says hair / clothes). round 3: check the model, and confidence of every quarter pixel */
    for (int round = 2; round <= 3; round++) {
        if (round == 2) memset(M, 0, 20 * (size_t)n * 4); else memset(rates, 0, 4 * (size_t)n * 4);
        for (int y = 0; y < H; y += (round == 2 ? 2 : 1)) {
            static const int need[11] = {V0, V1, V2, V3, C0, C1, C2, D0, D1, D2, SIG};
            for (int k = 0; k < 11; k++) row_up(m + need[k] * n, hc, wc, 4, y, lo, u + k * U);
            const f32 *b = B + (size_t)y * W, *g = G + (size_t)y * W, *r = Rr + (size_t)y * W;
            hair_p(W, u, u + U, u + 2 * U, u + 3 * U, u + 4 * U, u + 5 * U, u + 6 * U, u + 7 * U, u + 8 * U, u + 9 * U, b, g, r, X, r2);
            const f32 *R pa = a4 + (size_t)y * W, *R pb = b4 + (size_t)y * W, *R sg = u + 10 * U; f32 *R k0 = u + 11 * U, *R k1 = u + 12 * U, *R k2 = u + 13 * U, *R k3 = u + 14 * U;
            if (round == 2) {
                const f32 p0 = Q->pure0, p1 = Q->pure1, q0 = Q->pureb0, q1 = Q->pureb1;
                for (int x = 0; x < W; x++) { k0[x] = pa[x] / (1 + r2[x] * (1 / 1600.f)) * stp(X[x], p0, p1); k1[x] = pb[x] * stp(1 - X[x], q0, q1); }
                sample(M, n, k0, b, g, r, wc, 4, y / 4); sample(M + 10 * n, n, k1, b, g, r, wc, 4, y / 4);
            } else {
                const u8 *R td = P->tdil + org + (size_t)y * w4, *R te = P->tero + org + (size_t)y * w4; const f32 *R rr = rp + (size_t)y * W, *R ff = nf + (size_t)y * W; f32 *R od = inv + (size_t)y * W; const f32 o0 = Q->odd0, o1 = Q->odd1;
                for (int x = 0; x < W; x++) od[x] = 1 - stp(sqrtf(r2[x]) / (sg[x] + 14), o0, o1);
                for (int x = 0; x < W; x++) { f32 s = lin(X[x], .3f, .7f), f = (255 - td[x]) * (1 / 255.f) * rr[x], d = te[x] * (1 / 255.f) * ff[x]; k0[x] = f * s; k1[x] = f; k2[x] = d * (1 - s); k3[x] = d; }
                for (int c = 0; c < wc; c++) { int i = (y / 4) * wc + c; for (int k = c * 4; k < c * 4 + 4; k++) { rates[i] += k0[k]; rates[n + i] += k1[k]; rates[2 * n + i] += k2[k]; rates[3 * n + i] += k3[k]; } }
            }
        }
        if (round == 2) { fit(M, hc, wc, .125f, Q->near2, Q->far_w, Q->eps, m, tmp); }
    }

    for (int i = 0; i < 4 * n; i++) rates[i] *= 1 / 16.f;
    for (int k = 0; k < 4; k++) blur(rates + k * n, hc, wc, 1.5f, tmp);
    for (int i = 0; i < n; i++) {
        f32 c = lin(m[SEP * n + i], Q->sep0, Q->sep1) * lin(m[NA * n + i], Q->smp0, Q->smp1) * lin(m[NB * n + i], Q->smp0, Q->smp1);
        eo[i] = c * (1 - stp(rates[i] / (rates[n + i] + .02f), Q->err0, Q->err1));                          /* outside: do clothes look like hair? */
        ei[i] = c * (1 - stp(rates[2 * n + i] / (rates[3 * n + i] + .02f), Q->err0, Q->err1));              /* inside: does hair look like clothes? */
    }
    /* smooth things at an eighth: is it hair (not a hand), is the face near, how far is the border */
    for (int y = 0; y < h8; y++) for (int x = 0; x < w8; x++) {
        size_t o = org + (size_t)2 * y * w4 + 2 * x; int hh = 0, oo = 0, fc = 0, i = y * w8 + x;
        for (int j = 0; j < 2; j++) for (int k = 0; k < 2; k++) { size_t e = o + j * w4 + k; int a = P->head4[e], f = P->face4[e], T = P->t4[e]; hh += a > f ? a - f : 0; oo += T > a ? T - a : 0; fc += f; }
        hd[i] = hh / 1020.f; hn[i] = oo / 1020.f; q8[i] = fc / 1020.f;
    }
    for (int y = 0; y < h8; y++) for (int x = 0; x < w8; x++) { f32 v = 0; for (int j = -1; j <= 1; j++) for (int k = -1; k <= 1; k++) v = mx(v, q8[cl(y + j, h8) * w8 + cl(x + k, w8)]); fn[y * w8 + x] = v; }
    blur(hd, h8, w8, 1.f, tmp); blur(hn, h8, w8, 1.f, tmp); blur(fn, h8, w8, .7f, tmp);
    for (int i = 0; i < n8; i++) {
        c8[i] = (1 - stp(fn[i], .15f, .6f)) * stp(hd[i] / (hd[i] + hn[i] + .03f), .45f, .8f) * (1 - stp(sd8[i], Q->in0, Q->in1)) * stp(sd8[i], Q->out0, Q->out1);
        q8[i] = .2f * (s8[i] - .5f) + .6f * mx(sd8[i] - .8f, 0) - .8f * mx(.15f - sd8[i], 0);
        s8[i] = stp(s8[i], .3f, .7f);
        q8[i] -= Q->strict * (1 - s8[i]);
    }
    up(s8, h8, w8, 2, ins4); up(c8, h8, w8, 2, conf); up(q8, h8, w8, 2, bias); up(eo, hc, wc, 4, e4); up(ei, hc, wc, 4, f4);
    for (int y = 0; y < H; y++) {
        const u8 *R bg = P->bg4 + org + (size_t)y * w4; f32 *R c = conf + (size_t)y * W; const f32 *R in = ins4 + (size_t)y * W, *R a = f4 + (size_t)y * W, *R b = e4 + (size_t)y * W, *R v = inv + (size_t)y * W;
        for (int x = 0; x < W; x++) c[x] *= (in[x] * a[x] + (1 - in[x]) * b[x]) * (1 - stp(bg[x], .2f * 255, .7f * 255) * (1 - in[x])) * v[x];
    }
    if (P->dbg_conf) for (int y = 0; y < H; y++) memcpy(P->dbg_conf + org + (size_t)y * w4, conf + (size_t)y * W, W * 4);

    /* rows: the matte at half size, the blending at full size */
    enum { U0, U1, CF, E0, E1, E2, NR };
    int SS = S + 64, FF = FW + 64; f32 *ra = room(NR * (size_t)SS), *rb = room(NR * (size_t)SS), *hi = room(20 * (size_t)SS), *full = room(NR * (size_t)FF), *mid = room(SS), *pl = room(9 * (size_t)FF);
    if (!pl) return 1;
    int bx0 = (ix0 - ox0) * 4, bx1 = (ix1 - ox0) * 4, y2a = (iy0 - oy0) * 8, y2b = (iy1 - oy0) * 8, la = -1, lb = -1, ka = 0, kb = 0;   /* ka..la: columns that matter in ra, kb..lb in rb */
    for (int y2 = y2a - 1; y2 <= y2b; y2++) {
        int yy = cl(y2, H * 2), q0 = cl(yy / 2 - 1, H), q1 = cl(yy / 2 + 1, H), x0 = W, x1 = -1;
        { f32 *z = ra; ra = rb; rb = z; kb = ka; lb = la; }
        { const f32 *R c0 = conf + (size_t)q0 * W, *R c1 = conf + (size_t)(yy / 2) * W, *R c2 = conf + (size_t)q1 * W; for (int x = bx0; x < bx1; x++) if (c0[x] + c1[x] + c2[x] > .005f) { if (x < x0) x0 = x; x1 = x; } }
        if (x1 < 0) { ka = 0; la = -1; for (int k = 0; k < NR; k++) memset(ra + k * SS, 0, S * 4); }
        else {
            ka = cl(x0 - 2, W) * 2; la = cl(x1 + 2, W) * 2 + 1;
            static const int nd[10] = {V0, V1, V2, V3, H0, H1, H2, YD, IYH, GG};
            f32 *x4 = hi + 19 * SS;
            for (int k = 0; k < 10; k++) row_up(m + nd[k] * n, hc, wc, 8, yy, lo, hi + k * SS);
            row_up(conf, H, W, 2, yy, x4, hi + 10 * SS); row_up(bias, H, W, 2, yy, x4, hi + 11 * SS); row_up(rp, H, W, 2, yy, x4, hi + 12 * SS);
            split3(P->im2 + 3 * ((size_t)(yy + oy0 * 8) * P->w2 + ox0 * 8), hi + 13 * SS, hi + 14 * SS, hi + 15 * SS, S);
            for (int k = 0; k < NR; k++) memset(ra + k * SS, 0, S * 4);
            int s = ka;
            hair_half(la - ka + 1, Q, hi + 13 * SS + s, hi + 14 * SS + s, hi + 15 * SS + s, hi + s, hi + SS + s, hi + 2 * SS + s, hi + 3 * SS + s, hi + 4 * SS + s, hi + 5 * SS + s, hi + 6 * SS + s, hi + 7 * SS + s, hi + 8 * SS + s, hi + 9 * SS + s,
                      hi + 10 * SS + s, hi + 11 * SS + s, hi + 12 * SS + s, ra + s, ra + SS + s, ra + 2 * SS + s, ra + 3 * SS + s, ra + 4 * SS + s, ra + 5 * SS + s);
        }
        if (y2 == y2a - 1) continue;
        if (la < 0 && lb < 0) continue;
        int k0 = la < 0 ? kb : lb < 0 ? ka : ka < kb ? ka : kb, k1 = la > lb ? la : lb;
        int X0 = 2 * k0, X1 = 2 * (k1 + 1), off = ox0 * 16; if (off + X1 > P->w) X1 = P->w - off;
        if (X1 <= X0) continue;
        for (int part = 0; part < 2; part++) {
            int fy = y2 * 2 - 1 + part, Yf = fy + oy0 * 16;             /* the full rows between the half rows y2 - 1 and y2 */
            if (fy < y2a * 2 || fy >= y2b * 2 || Yf >= P->h) continue;
            for (int k = 0; k < NR; k++) { mix(rb + k * SS + k0, ra + k * SS + k0, part ? .75f : .25f, mid, k1 - k0 + 1); uprow2(mid, k1 - k0 + 1, full + k * FF); }
            int nn = X1 - X0; u8 *op = P->out + Yf * P->out_s + 3 * (off + X0);
            split3(P->im + Yf * P->im_s + 3 * (off + X0), pl, pl + FF, pl + 2 * FF, nn); split3(P->res + Yf * P->res_s + 3 * (off + X0), pl + 3 * FF, pl + 4 * FF, pl + 5 * FF, nn); split3(op, pl + 6 * FF, pl + 7 * FF, pl + 8 * FF, nn);
            hair_full(nn, pl, pl + FF, pl + 2 * FF, pl + 3 * FF, pl + 4 * FF, pl + 5 * FF, pl + 6 * FF, pl + 7 * FF, pl + 8 * FF, (const f32 *)((const char *)P->top + Yf * P->top_s) + off + X0, full, full + FF, full + 2 * FF, full + 3 * FF, full + 4 * FF, full + 5 * FF);
            put3(op, pl + 6 * FF, pl + 7 * FF, pl + 8 * FF, nn);
        }
    }

    return 0;
}

/* ------------------------------------------------------------------ hands */
typedef struct { f32 eps, sep0, sep1, err0, err1, cut0, cut1, deep, sig, e0, e1, drop0, drop1, smp0, smp1, near1, near2, far_w, odd0, odd1, like0, like1, many0, many1, hole0, hole1; int steps, cell; } ParH;

static void hand_half(int n, f32 deep, const f32 *R b, const f32 *R g, const f32 *R r, const f32 *R v0, const f32 *R v1, const f32 *R v2, const f32 *R v3, const f32 *R gg, const f32 *R s, f32 *R o) {
    for (int x = 0; x < n; x++) o[x] = v0[x] * b[x] + v1[x] * g[x] + v2[x] * r[x] + v3[x] - gg[x] * (.114f * b[x] + .587f * g[x] + .299f * r[x]) + deep * c01(2 * s[x] - 1);
}
static void hand_like(int n, f32 c0, f32 c1, const f32 *R b, const f32 *R g, const f32 *R r, const f32 *R f0, const f32 *R f2, const f32 *R tp, u8 *R like, u8 *R o) {
    for (int x = 0; x < n; x++) {
        f32 Y = .114f * b[x] + .587f * g[x] + .299f * r[x], l = 1 - stp(f0[x] + f2[x] * Y, c0, c1);
        like[x] = (u8)(int)(l * 255 + .5f); o[x] = (u8)(int)(255.5f - 255 * mn(mx(tp[x], 0), 1));
    }
}
/* o: 1 where a pixel is neither the clothes (also in shade), nor the hand, nor a mixture of the two. The clothes' colour is the one
      right outside the outline (c / w); where no sure outside is near (a gap between two fingers), the cell's (m), and then the pixel
      must be closer to it
   d: 0 where those clothes have the hand's own colour, only lighter or darker (bare skin): nothing can be told by colour */
static void odd_row(int n, f32 e0, f32 e1, f32 l0, f32 l1, const f32 *R b, const f32 *R g, const f32 *R r, const f32 *R w, const f32 *R c0, const f32 *R c1, const f32 *R c2,
                    const f32 *R m0, const f32 *R m1, const f32 *R m2, const f32 *R h0, const f32 *R h1, const f32 *R h2, f32 *R o, f32 *R d) {
    for (int x = 0; x < n; x++) {
        f32 q = 1 / (w[x] + 1e-5f), v = lin(w[x], 4e-3f, 1.5e-2f), k0 = m0[x] + v * (c0[x] * q - m0[x]), k1 = m1[x] + v * (c1[x] * q - m1[x]), k2 = m2[x] + v * (c2[x] * q - m2[x]);
        f32 i0 = b[x] - k0, i1 = g[x] - k1, i2 = r[x] - k2, d0 = h0[x] - k0, d1 = h1[x] - k1, d2 = h2[x] - k2;
        f32 t = c01((i0 * d0 + i1 * d1 + i2 * d2) / (d0 * d0 + d1 * d1 + d2 * d2 + 1)), a0 = i0 - t * d0, a1 = i1 - t * d1, a2 = i2 - t * d2;
        f32 s = mn(mx((b[x] * k0 + g[x] * k1 + r[x] * k2) / (k0 * k0 + k1 * k1 + k2 * k2 + 1), .6f), 1 + .2f * v), s0 = b[x] - s * k0, s1 = g[x] - s * k1, s2 = r[x] - s * k2;
        f32 z = .5f + .5f * v;
        o[x] = stp(sqrtf(mn(a0 * a0 + a1 * a1 + a2 * a2, s0 * s0 + s1 * s1 + s2 * s2)), e0 * z, e1 * z);
        f32 u = mn(mx((k0 * h0[x] + k1 * h1[x] + k2 * h2[x]) / (h0[x] * h0[x] + h1[x] * h1[x] + h2[x] * h2[x] + 1), .65f), 1.4f), u0 = k0 - u * h0[x], u1 = k1 - u * h1[x], u2 = k2 - u * h2[x];
        d[x] = lin(sqrtf(u0 * u0 + u1 * u1 + u2 * u2), l0, l1);
    }
}
/* how often a colour occurs in the clothes around the hand: H counts them in 16 x 16 x 16 boxes of colour (smoothed, as a share) */
static void smooth_colours(f32 *R a, f32 *R b, f32 q) {
    for (int ax = 0; ax < 3; ax++) {
        int s = ax == 0 ? 256 : ax == 1 ? 16 : 1; const f32 *R f = ax & 1 ? b : a; f32 *R t = ax & 1 ? a : b;
        for (int i = 0; i < 4096; i++) { int c = (i / s) & 15; t[i] = .5f * f[i] + .25f * (f[c ? i - s : i] + f[c < 15 ? i + s : i]); }
    }
    for (int i = 0; i < 4096; i++) a[i] = b[i] * q;
}
I f32 share(const f32 *R a, f32 b, f32 g, f32 r) {
    f32 x = mn(mx(b * (1 / 16.f) - .5f, 0), 14.999f), y = mn(mx(g * (1 / 16.f) - .5f, 0), 14.999f), z = mn(mx(r * (1 / 16.f) - .5f, 0), 14.999f), v[4];
    int i = (int)x, j = (int)y, k = (int)z; x -= i; y -= j; z -= k;
    for (int n = 0; n < 4; n++) { const f32 *e = a + (i + (n >> 1)) * 256 + (j + (n & 1)) * 16 + k; v[n] = e[0] + z * (e[1] - e[0]); }
    f32 p = v[0] + y * (v[1] - v[0]), q = v[2] + y * (v[3] - v[2]);
    return p + x * (q - p);
}
/* connected pieces (8 neighbours) of the 1-pixels of z (h x w): runs per row, joined with those of the row above.
   o: 5 numbers per run: from, to, row, number of its piece's first run, and (first runs only) the piece's size; returns the number of runs, -1: too many */
static int runs(const u8 *R z, int h, int w, int *R o, int most) {
    int n = 0, p0 = 0, p1 = 0;
    for (int y = 0; y < h; y++) {
        const u8 *R l = z + (size_t)y * w; int from = n;
        for (int x = 0; x < w;) {
            const u8 *q = (const u8 *)memchr(l + x, 1, w - x); if (!q) break;
            int a = (int)(q - l); q = (const u8 *)memchr(l + a, 0, w - a); x = q ? (int)(q - l) : w;
            if (n >= most) return -1;
            int *c = o + 5 * n; c[0] = a; c[1] = x; c[2] = y; c[3] = n; c[4] = x - a;
            while (p0 < p1 && o[5 * p0 + 1] < a) p0++;
            for (int j = p0; j < p1 && o[5 * j] <= x; j++) {
                int e = j, f = n; while (o[5 * e + 3] != e) e = o[5 * e + 3]; while (o[5 * f + 3] != f) f = o[5 * f + 3];
                if (e > f) { int k = e; e = f; f = k; }
                if (e < f) { o[5 * f + 3] = e; o[5 * e + 4] += o[5 * f + 4]; }
            }
            n++;
        }
        p0 = from; p1 = n;
    }
    for (int i = 0; i < n; i++) o[5 * i + 3] = o[5 * o[5 * i + 3] + 3];                       /* (a run's first run always comes before it) */
    return n;
}
static void grow_cross(int n, const u8 *R a, const u8 *R c, const u8 *R b, const u8 *R l, u8 *R q) {
    for (int x = 1; x + 1 < n; x++) { u8 v = a[x] > b[x] ? a[x] : b[x], z = c[x - 1] > c[x + 1] ? c[x - 1] : c[x + 1]; v = v > z ? v : z; v = v < l[x] ? v : l[x]; q[x] = v > c[x] ? v : c[x]; }
    q[0] = c[0]; q[n - 1] = c[n - 1];
}
static void grow_square(int n, const u8 *R a, const u8 *R c, const u8 *R b, const u8 *R l, u8 *R q) {
    for (int x = 1; x + 1 < n; x++) {
        u8 v = a[x] > b[x] ? a[x] : b[x], z = c[x - 1] > c[x + 1] ? c[x - 1] : c[x + 1], e = a[x - 1] > a[x + 1] ? a[x - 1] : a[x + 1], f = b[x - 1] > b[x + 1] ? b[x - 1] : b[x + 1];
        v = v > z ? v : z; e = e > f ? e : f; v = v > e ? v : e; v = v < l[x] ? v : l[x]; q[x] = v > c[x] ? v : c[x];
    }
    q[0] = c[0]; q[n - 1] = c[n - 1];
}
static void down4_u8(const u8 *R a, int h, int w, f32 *R o, int qh, int qw) {          /* mean of 4 x 4, o: 0..1; h, w multiples of 4 except at the region's end */
    for (int y = 0; y < qh; y++) for (int x = 0; x < qw; x++) { int s = 0, c = 0; for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) { int yy = 4 * y + j, xx = 4 * x + i; if (yy < h && xx < w) { s += a[(size_t)yy * w + xx]; c++; } } o[y * qw + x] = s / (255.f * c); }
}
static void down2_u8(const u8 *R a, int h, int w, f32 *R o, int ch, int cw) {
    for (int y = 0; y < ch; y++) { const u8 *R p = a + (size_t)2 * y * w, *R q = 2 * y + 1 < h ? p + w : p; f32 *R r = o + (size_t)y * cw; int m = w / 2;
        for (int x = 0; x < m; x++) r[x] = (p[2 * x] + p[2 * x + 1] + q[2 * x] + q[2 * x + 1]) * (1 / 1020.f);
        if (m < cw) r[m] = (p[w - 1] + q[w - 1]) * (1 / 510.f); }
}
static void box5(f32 *R a, int h, int w, f32 *R t) {
    f32 line[MAXW + 16], *L = line + 4;
    for (int y = 0; y < h; y++) { f32 *R o = a + (size_t)y * w; memcpy(L, o, w * 4); L[-1] = L[-2] = L[0]; L[w] = L[w + 1] = L[w - 1]; for (int x = 0; x < w; x++) o[x] = L[x - 2] + L[x - 1] + L[x] + L[x + 1] + L[x + 2]; }
    memcpy(t, a, (size_t)h * w * 4);
    for (int y = 0; y < h; y++) { const f32 *R a0 = t + (size_t)cl(y - 2, h) * w, *R a1 = t + (size_t)cl(y - 1, h) * w, *R a2 = t + (size_t)y * w, *R a3 = t + (size_t)cl(y + 1, h) * w, *R a4 = t + (size_t)cl(y + 2, h) * w; f32 *R o = a + (size_t)y * w; for (int x = 0; x < w; x++) o[x] = .04f * (a0[x] + a1[x] + a2[x] + a3[x] + a4[x]); }
}
static void hand_full(int n, f32 e0, f32 e1, const f32 *R b, const f32 *R g, const f32 *R r, const f32 *R rb, const f32 *R rg, const f32 *R rr, f32 *R ob, f32 *R og, f32 *R or_, const f32 *R tp,
                      const f32 *R B1, const f32 *R B0, const f32 *R th, const f32 *R w, const f32 *R rep, const f32 *R k0, const f32 *R k1, const f32 *R k2, const f32 *R k3, const f32 *R od) {
    for (int x = 0; x < n; x++) {
        f32 T = tp[x], a1 = lin(B1[x], e0, e1), a0 = lin(B0[x], .4f, .9f), wo = w[x] * (1 - od[x]), a = T + wo * (a0 + th[x] * (a1 - a0) - T), da = a - T;
        f32 us = (1 - stp(B0[x], .9f, .995f)) * lin(k0[x], .02f, .12f) * wo * rep[x], q = 1 / mx(k0[x], 1e-3f);
        us *= a * lin(mx(mx(fabsf(b[x] - rb[x]), fabsf(g[x] - rg[x])), fabsf(r[x] - rr[x])), 4, 20);            /* only where the robe changed the pixel */
        ob[x] += .5f + da * (b[x] - rb[x]) + us * (k1[x] * q - b[x]); og[x] += .5f + da * (g[x] - rg[x]) + us * (k2[x] * q - g[x]); or_[x] += .5f + da * (r[x] - rr[x]) + us * (k3[x] * q - r[x]);
    }
}
/* One hand over clothes. The box is in cells of 16 px. Adds (new - today) to out. */
int edges_hand(const Pic *P, const ParH *Q, int ix0, int iy0, int ix1, int iy1) {
    int w4 = P->w4, HC = P->h4 / 4, WC = w4 / 4;
    int ox0 = cl(ix0 - 2, WC), oy0 = cl(iy0 - 2, HC), ox1 = cl(ix1 + 1, WC) + 1, oy1 = cl(iy1 + 1, HC) + 1;
    int H = (oy1 - oy0) * 4, W = (ox1 - ox0) * 4, N = H * W, f = Q->cell, hc = H / f, wc = W / f, n = hc * wc, S = W * 2, FW = W * 4, SS = S + 64, FF = FW + 64, UU = W + 64;
    int X0 = ix0 * 16, Y0 = iy0 * 16, X1 = ix1 * 16 < P->w ? ix1 * 16 : P->w, Y1 = iy1 * 16 < P->h ? iy1 * 16 : P->h, fw = X1 - X0, fh = Y1 - Y0;
    if (fw < 8 || fh < 8) return 0;
    if (FW > MAXW || !arena(P->mem, P->mem_size)) return 1;
    size_t fn = (size_t)fw * fh, org = (size_t)oy0 * 4 * w4 + ox0 * 4; int rx = (ix0 - ox0) * 16, ry = (iy0 - oy0) * 16;
    f32 *B = room(N), *G = room(N), *Rr = room(N), *t = room(N), *rp = room(N), *wh = room(N), *hd = room(N), *s4 = room(N), *sn = room(N), *dp = room(N), *tmp = room(N + 4 * (size_t)n + fn);
    f32 *M = room(20 * (size_t)n), *m = room(NM * (size_t)n), *u = room(8 * (size_t)UU), *lo = room(2 * (size_t)W + 64), *rates = room(2 * (size_t)n), *cc = room(n), *pl = room(20 * (size_t)FF), *hi = room(16 * (size_t)SS);
    u8 *o0 = (u8 *)room(fn / 4 + 64), *o1 = (u8 *)room(fn / 4 + 64), *like = (u8 *)room(fn / 4 + 64), *cut = (u8 *)room(fn / 4 + 64);
    f32 *b1 = room(fn), *b0 = room(fn);
    if (!b0) return 1;
    load_quarter(P, ox0 * 4, oy0 * 4, H, W, B, G, Rr);
    for (int y = 0; y < H; y++) {
        const u8 *R T = P->t4 + org + (size_t)y * w4, *R r = P->rep4 + org + (size_t)y * w4, *R hh = P->head4 + org + (size_t)y * w4;
        f32 *R t_ = t + (size_t)y * W, *R r_ = rp + (size_t)y * W, *R h_ = hd + (size_t)y * W, *R w_ = wh + (size_t)y * W;
        for (int x = 0; x < W; x++) { f32 q = T[x] * (1 / 255.f), k = hh[x] * (1 / 255.f); t_[x] = q; r_[x] = lin(r[x], 4, 20); h_[x] = k; w_[x] = mx(q - k, 0); }
    }
    memcpy(s4, t, N * 4); memcpy(sn, t, N * 4);
    blur(wh, H, W, 2.f, tmp); blur(hd, H, W, 2.f, tmp); blur(s4, H, W, 1.75f, tmp); blur(sn, H, W, .75f, tmp);
    for (int i = 0; i < N; i++) wh[i] = stp(wh[i] / (wh[i] + hd[i] + .02f), .3f, .65f);          /* hand, not head */
    for (int y = 0; y < H; y++) { const f32 *R a = t + (size_t)cl(y - 2, H) * W, *R b = t + (size_t)cl(y - 1, H) * W, *R c = t + (size_t)y * W, *R d = t + (size_t)cl(y + 1, H) * W, *R e = t + (size_t)cl(y + 2, H) * W; f32 *R o = tmp + (size_t)y * W; for (int x = 0; x < W; x++) o[x] = mn(mn(mn(a[x], b[x]), mn(d[x], e[x])), c[x]); }
    for (int y = 0; y < H; y++) { const f32 *R a = tmp + (size_t)y * W; f32 *R o = dp + (size_t)y * W; for (int x = 2; x + 2 < W; x++) o[x] = mn(mn(mn(a[x - 2], a[x - 1]), mn(a[x + 1], a[x + 2])), a[x]); o[0] = o[1] = o[2]; o[W - 1] = o[W - 2] = o[W - 3]; }

    /* per row of 4 px: the part where the mask is not empty, and 8 px more on all sides: nothing can change elsewhere */
    int *xa = (int *)room(2 * (size_t)(fh / 4 + 2)), *xb = xa + fh / 4 + 2;
    if (!xa) return 1;
    for (int y = 0; y < (fh + 3) / 4; y++) {
        int a = fw, b = 0;
        for (int d = -2; d <= 2; d++) {
            const f32 *T = t + (size_t)cl(y + d + ry / 4, H) * W; int i = cl(rx / 4 - 2, W), j = (rx + fw + 3) / 4 + 2; if (j > W) j = W;
            while (i < j && T[i] <= 0) i++;
            while (j > i && T[j - 1] <= 0) j--;
            if (i < j) { int l = 4 * (i - 2) - rx, r = 4 * (j + 2) - rx; if (l < a) a = l; if (r > b) b = r; }
        }
        a = a < 0 ? 0 : a; b = b > fw ? fw : b; if (a >= b) a = b = 0;
        xa[y] = a; xb[y] = b;
    }

    for (int round = 1; round <= 3; round++) {
        if (round < 3) memset(M, 0, 20 * (size_t)n * 4); else memset(rates, 0, 2 * (size_t)n * 4);
        for (int y = 0; y < H; y++) {
            const f32 *R b = B + (size_t)y * W, *R g = G + (size_t)y * W, *R r = Rr + (size_t)y * W, *R T = t + (size_t)y * W, *R rr = rp + (size_t)y * W, *R wy = wh + (size_t)y * W, *R sy = s4 + (size_t)y * W, *R dy = dp + (size_t)y * W;
            f32 *R wa = u + 4 * UU, *R wb = u + 5 * UU, *R p = u + 6 * UU;
            if (round == 1) for (int x = 0; x < W; x++) { f32 s = sy[x] * sy[x], q = 1 - sy[x]; q *= q; wa[x] = T[x] * wy[x] * (s * s * s + .01f); wb[x] = (1 - T[x]) * rr[x] * (q * q * q + .01f); }
            else {
                for (int k = 0; k < 4; k++) row_up(m + (V0 + k) * n, hc, wc, f, y, lo, u + k * UU);
                const f32 *R v0 = u, *R v1 = u + UU, *R v2 = u + 2 * UU, *R v3 = u + 3 * UU;
                for (int x = 0; x < W; x++) p[x] = v0[x] * b[x] + v1[x] * g[x] + v2[x] * r[x] + v3[x];
                if (round == 2) for (int x = 0; x < W; x++) { wa[x] = T[x] * wy[x] * stp(p[x], .4f, .8f); wb[x] = (1 - T[x]) * rr[x] * stp(1 - p[x], .4f, .8f); }
                else for (int x = 0; x < W; x++) { f32 d = dy[x] * wy[x]; wa[x] = d * (1 - stp(p[x], .3f, .7f)); wb[x] = d; }
            }
            if (round < 3) { sample(M, n, wa, b, g, r, wc, f, y / f); sample(M + 10 * n, n, wb, b, g, r, wc, f, y / f); }
            else for (int x = 0; x < W; x++) { int i = (y / f) * wc + x / f; rates[i] += wa[x]; rates[n + i] += wb[x]; }
        }
        if (round < 3) fit(M, hc, wc, 1.f / (f * f), round == 1 ? Q->near1 : Q->near2, Q->far_w, Q->eps, m, tmp);
    }
    { f32 q = 1.f / (f * f); for (int i = 0; i < 2 * n; i++) rates[i] *= q; }
    blur(rates, hc, wc, 4.f / f, tmp); blur(rates + n, hc, wc, 4.f / f, tmp);
    for (int i = 0; i < n; i++) cc[i] = lin(m[SEP * n + i], Q->sep0, Q->sep1) * lin(m[NA * n + i], Q->smp0, Q->smp1) * lin(m[NB * n + i], Q->smp0, Q->smp1) * (1 - stp(rates[i] / (rates[n + i] + .02f), Q->err0, Q->err1));

    /* how much does a pixel look like the clothes: colours at half size, brightness at full size */
    f32 *ha = hi, *hb = hi + 2 * SS; int last = -100;
    for (int y = 0; y < fh; y++) {
        f32 v = (y + ry + .5f) / 2 - .5f; int i0 = (int)floorf(v); f32 tv = v - i0;
        if (i0 != last) {
            int from = 0; if (last == i0 - 1) { f32 *q = ha; ha = hb; hb = q; from = 1; }
            for (int k = from; k < 2; k++) {
                int yy = cl(i0 + k, H * 2); f32 *d = k ? hb : ha, *q = hi + 4 * SS;
                for (int j = 0; j < 4; j++) row_up(m + (V0 + j) * n, hc, wc, f * 2, yy, lo, q + j * SS);
                row_up(m + GG * n, hc, wc, f * 2, yy, lo, q + 4 * SS); row_up(sn, H, W, 2, yy, lo, q + 5 * SS);
                split3(P->im2 + 3 * ((size_t)cl(yy + oy0 * 8, P->h2) * P->w2 + ox0 * 8), q + 6 * SS, q + 7 * SS, q + 8 * SS, S);
                hand_half(S, Q->deep, q + 6 * SS, q + 7 * SS, q + 8 * SS, q, q + SS, q + 2 * SS, q + 3 * SS, q + 4 * SS, q + 5 * SS, d);
            }
            last = i0;
        }
        f32 *md = hi + 13 * SS, *f0 = pl, *f2 = pl + 2 * FF;
        mix(ha, hb, tv, md, S); uprow2(md, S, f0); row_up(m + GG * n, hc, wc, f * 4, y + ry, lo, f2);
        int l = xa[y / 4], k = xb[y / 4] - l; u8 *ly = like + (size_t)y * fw, *oy = o0 + (size_t)y * fw;
        if (k < fw) { memset(ly, 0, fw); memset(oy, 255, fw); }
        if (k <= 0) continue;
        split3(P->im + (size_t)(y + Y0) * P->im_s + 3 * (X0 + l), pl + 3 * FF, pl + 4 * FF, pl + 5 * FF, k);
        hand_like(k, Q->cut0, Q->cut1, pl + 3 * FF, pl + 4 * FF, pl + 5 * FF, f0 + rx + l, f2 + rx + l, (const f32 *)((const char *)P->top + (size_t)(y + Y0) * P->top_s) + X0 + l, ly + l, oy + l);
    }

    /* a third colour (painted nail, ring, glint on wet skin) is not cut: the colour of the clothes right outside the outline
       (blur of sure outside, quarter size), and how far a pixel is from it, from the hand's colour and from all between */
    int ph = fh / 2, pw = fw / 2, pn = ph * pw;
    f32 *nb = room(4 * (size_t)N), *odd = room(pn + 64), *dif = room(pn + 64), *hs = room(4096), *hs2 = room(4096), many = 0;
    enum { MAXR = 8192 }; int *rb = (int *)room(5 * MAXR); u8 *o00 = (u8 *)room(fn / 4 + 64), *zz = (u8 *)room(pn / 4 + 64);
    if (!zz) return 1;
    memset(hs, 0, 4096 * 4);
    for (int y = 0; y < H; y++) {
        const f32 *R T = t + (size_t)y * W, *R rr = rp + (size_t)y * W, *R b = B + (size_t)y * W, *R g = G + (size_t)y * W, *R r = Rr + (size_t)y * W;
        f32 *R k = nb + (size_t)y * W, *R s1 = k + N, *R s2 = s1 + N, *R s3 = s2 + N;
        for (int x = 0; x < W; x++) { f32 q = stp(1 - T[x], .6f, .98f) * rr[x]; k[x] = q; s1[x] = q * b[x]; s2[x] = q * g[x]; s3[x] = q * r[x]; }
        for (int x = 0; x < W; x++) if (k[x] > .5f) { hs[((int)b[x] >> 4) * 256 + ((int)g[x] >> 4) * 16 + ((int)r[x] >> 4)] += 1; many += 1; }
    }
    smooth_colours(hs, hs2, 1 / mx(many, 50));
    for (int k = 0; k < 4; k++) blur(nb + k * (size_t)N, H, W, 1.f, tmp);
    for (int y = 0; y < ph; y++) {
        f32 *q = hi; int yy = y & ~1; const u8 *R c = P->im2 + 3 * ((size_t)cl(y + iy0 * 8, P->h2) * P->w2 + ix0 * 8); f32 *R o = odd + (size_t)y * pw; const f32 *R dy = dp + (size_t)((y + ry / 2) / 2) * W + rx / 4;
        if (y == yy) {                                                   /* (these maps are smooth: one row for two) */
            for (int j = 0; j < 3; j++) { row_up(m + (H0 + j) * n, hc, wc, f * 2, y + ry / 2, lo, q + j * SS); row_up(m + (C0 + j) * n, hc, wc, f * 2, y + ry / 2, lo, q + (3 + j) * SS); }
            for (int j = 0; j < 4; j++) uprow2(nb + j * (size_t)N + (size_t)((y + ry / 2) / 2) * W, W, q + (6 + j) * SS);
        }
        split3(c, q + 10 * SS, q + 11 * SS, q + 12 * SS, pw);
        const f32 *h = q + rx / 2;
        odd_row(pw, Q->odd0, Q->odd1, Q->like0, Q->like1, q + 10 * SS, q + 11 * SS, q + 12 * SS, h + 6 * SS, h + 7 * SS, h + 8 * SS, h + 9 * SS, h + 3 * SS, h + 4 * SS, h + 5 * SS, h, h + SS, h + 2 * SS, o, dif + (size_t)y * pw);
        for (int x = 0; x < pw; x++) if (o[x] > .02f && dy[x / 2] < .95f) o[x] *= 1 - lin(share(hs, c[3 * x], c[3 * x + 1], c[3 * x + 2]), Q->many0, Q->many1);   /* not a third colour if the clothes around have it too (stripes, folds) */
    }
    for (int y = 0; y < fh; y++) { row_up(odd, ph, pw, 2, y, hi, pl); const f32 *R q = pl; u8 *R l = like + (size_t)y * fw; for (int x = 0; x < fw; x++) l[x] = (u8)(int)(l[x] * (1 - q[x]) + .5f); }

    /* small holes in the middle of the hand (a shining nail the parser did not know) are filled */
    for (int y = 0; y < ph; y++) { const u8 *R a = o0 + (size_t)2 * y * fw, *R e = a + fw; u8 *R z = zz + (size_t)y * pw; for (int x = 0; x < pw; x++) z[x] = (a[2 * x] | a[2 * x + 1] | e[2 * x] | e[2 * x + 1]) > 63; }
    int nr = runs(zz, ph, pw, rb, MAXR);
    for (int i = 0; i < nr; i++) { int *c = rb + 5 * i; if (c[0] == 0 || c[1] == pw || c[2] == 0 || c[2] == ph - 1) rb[5 * c[3] + 4] = 1000000; }
    for (int i = 0; i < nr; i++) {
        const int *c = rb + 5 * i; f32 k = stp(4.f * rb[5 * c[3] + 4], Q->hole0, Q->hole1);
        if (k < 1) for (int r = 0; r < 2; r++) { u8 *R o = o0 + (size_t)(2 * c[2] + r) * fw; for (int x = 2 * c[0]; x < 2 * c[1]; x++) o[x] = (u8)(int)(o[x] * k); }
    }
    memcpy(o00, o0, fn);
    for (size_t i = 0; i < fn; i++) { int v = (o0[i] - 128) * 5 / 2; o0[i] = (u8)(v < 0 ? 0 : v > 255 ? 255 : v); }      /* it starts only from what is clearly outside */

    /* cut what looks like the clothes, but only from the outline inwards, one pixel per step (what lies deeper stays) */
    for (int k = 0; k < Q->steps; k++) {
        u8 *s = k & 1 ? o1 : o0, *d = k & 1 ? o0 : o1;
        for (int y = 0; y < fh; y++) {
            const u8 *c = s + (size_t)y * fw, *a = s + (size_t)cl(y - 1, fh) * fw, *b = s + (size_t)cl(y + 1, fh) * fw, *l = like + (size_t)y * fw;
            if (k & 1) grow_square(fw, a, c, b, l, d + (size_t)y * fw); else grow_cross(fw, a, c, b, l, d + (size_t)y * fw);
        }
    }
    for (int y = 0; y < fh; y++) {                                       /* where the colours are not sure the mask stays as it is */
        const u8 *R s = (Q->steps & 1 ? o1 : o0) + (size_t)y * fw, *R e = o00 + (size_t)y * fw; u8 *R c = cut + (size_t)y * fw;
        row_up(cc, hc, wc, f * 4, y + ry, lo, pl); row_up(dif, ph, pw, 2, y, hi, pl + FF);
        const f32 *R k = pl + rx, *R d = pl + FF;
        for (int x = 0; x < fw; x++) { f32 m_ = 255.f - e[x], c_ = 255.f - (s[x] > e[x] ? s[x] : e[x]); c[x] = (u8)(int)(m_ + k[x] * d[x] * (c_ - m_) + .5f); }
    }

    /* pieces (half size): tiny ones that the parser does not call a hand go away, and a bit of arm beside a much bigger piece (the wrist beyond the cuff) */
    int np = 0, bad = 0, drop = 0;
    enum { MAXP = 64 }; int area[MAXP], bx[MAXP][4], su[MAXP], sa[MAXP]; f32 mp[MAXP], ma[MAXP], kk[MAXP];
    int16_t *lab = (int16_t *)room(pn / 2 + 64); f32 *keep = room(pn + 64), *km = room(pn + 64);
    if (!km) return 1;
    for (int y = 0; y < ph; y++) {
        f32 *q = pl; row_up(wh, H, W, 2, y + ry / 2, lo, hi); q = hi + rx / 2;
        const u8 *R c = cut + (size_t)2 * y * fw, *R e = c + fw; u8 *R z = zz + (size_t)y * pw;
        for (int x = 0; x < pw; x++) z[x] = c[2 * x] > 110 && c[2 * x + 1] > 110 && e[2 * x] > 110 && e[2 * x + 1] > 110 && q[x] > .5f;   /* (all four: so that thin faint links break) */
    }
    nr = runs(zz, ph, pw, rb, MAXR);
    if (nr < 0) bad = 1;
    for (int i = 0; i < nr; i++) {
        int *c = rb + 5 * i, id;
        if (c[3] == i) {                                                                    /* the first run of a piece: c[4] becomes the piece's number */
            if (np + 1 >= MAXP) { bad = 1; break; }
            id = ++np; area[id] = c[4]; c[4] = id; bx[id][0] = pw; bx[id][1] = c[2]; bx[id][2] = 0; bx[id][3] = 0; su[id] = sa[id] = 0;
        } else id = c[4] = rb[5 * c[3] + 4];
        if (c[0] < bx[id][0]) bx[id][0] = c[0]; if (c[1] > bx[id][2]) bx[id][2] = c[1]; bx[id][3] = c[2] + 1;
        size_t at = (size_t)cl(c[2] + iy0 * 8, P->h2) * P->w2 + ix0 * 8; const u8 *R hu = P->hands2 + at, *R au = P->arms2 + at; int v = 0, w = 0;
        for (int x = c[0]; x < c[1]; x++) { v += hu[x]; w += au[x]; }
        su[id] += v; sa[id] += w;
    }
    kk[0] = 1;
    if (!bad) for (int i = 1; i <= np; i++) { mp[i] = su[i] / (255.f * area[i]); ma[i] = sa[i] / (255.f * area[i]); }
    if (!bad) for (int i = 1; i <= np; i++) {
        f32 k = mx(stp(4.f * area[i], Q->drop0, Q->drop1), stp(mp[i], .35f, .5f)), big = 0;
        for (int j = 1; j <= np; j++) if (j != i) {
            int gx = bx[j][0] - bx[i][2] > bx[i][0] - bx[j][2] ? bx[j][0] - bx[i][2] : bx[i][0] - bx[j][2], gy = bx[j][1] - bx[i][3] > bx[i][1] - bx[j][3] ? bx[j][1] - bx[i][3] : bx[i][1] - bx[j][3], gap = gx > gy ? gx : gy;
            if (gap < 14) big = mx(big, area[j] * (1 - lin(gap, 8, 14)));
        }
        if (big > 0) k = mn(k, mx(mx(stp(mp[i], .12f, .3f), stp(area[i] / big, .35f, .8f)), 1 - stp(ma[i], .25f, .6f)));   /* (only what the parser calls an arm) */
        kk[i] = k; if (k < .99f) drop = 1;
    }
    if (!bad && drop) {
        memset(lab, 0, (size_t)pn * 2);
        for (int i = 0; i < nr; i++) { const int *c = rb + 5 * i; for (int x = c[0]; x < c[1]; x++) lab[(size_t)c[2] * pw + x] = (int16_t)c[4]; }
        for (int i = 0; i < pn; i++) keep[i] = lab[i] > 0 ? kk[lab[i]] : 1;
        for (int y = 0; y < ph; y++) for (int x = 0; x < pw; x++) {
            int i = y * pw + x; f32 v = keep[i];
            if (lab[i] <= 0) for (int j = -2; j <= 2; j++) for (int k = -2; k <= 2; k++) v = mn(v, keep[cl(y + j, ph) * pw + cl(x + k, pw)]);
            km[i] = v;
        }
        for (int i = 0; i < pn; i++) odd[i] *= km[i];                     /* a piece that goes away goes away as a whole */
        for (int y = 0; y < fh; y++) { f32 *q = pl; row_up(km, ph, pw, 2, y, lo, q); if (fw > pw * 2) q[fw - 1] = q[fw - 2]; u8 *R c = cut + (size_t)y * fw; for (int x = 0; x < fw; x++) c[x] = (u8)(int)(c[x] * q[x] + .5f); }
    }

    /* smooth the outline and pull it in by about a pixel (thin fingers: less) */
    { const u8 *R c = cut; f32 *R a = b1, *R b = b0; for (size_t i = 0; i < fn; i++) a[i] = b[i] = c[i] * (1 / 255.f); }
    blur(b1, fh, fw, Q->sig, tmp); blur(b0, fh, fw, .8f, tmp);
    int qh = (fh + 3) / 4, qw = (fw + 3) / 4, ch = (fh + 1) / 2, cw = (fw + 1) / 2, cn = ch * cw; f32 *th = room((size_t)qh * qw), *td = room((size_t)qh * qw), *sum = room(4 * (size_t)cn);
    if (!sum) return 1;
    down4_u8(cut, fh, fw, th, qh, qw); blur(th, qh, qw, .75f, tmp);
    for (int y = 0; y < qh; y++) for (int x = 0; x < qw; x++) { f32 v = 0; for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) v = mx(v, th[cl(y + j, qh) * qw + cl(x + i, qw)]); td[y * qw + x] = stp(v, .55f, .9f); }

    /* colour of the edge: mean of the sure inside in 10 x 10 px (half size) */
    down2_u8(cut, fh, fw, sum, ch, cw); blur(sum, ch, cw, .6f, tmp);
    for (int y = 0; y < ch; y++) {
        f32 *R k = sum + (size_t)y * cw, *R s1 = k + cn, *R s2 = s1 + cn, *R s3 = s2 + cn;
        split3(P->im2 + 3 * ((size_t)cl(y + iy0 * 8, P->h2) * P->w2 + ix0 * 8), s1, s2, s3, cw);
        for (int x = 0; x < cw; x++) { f32 q = stp(k[x], .85f, .99f); k[x] = q; s1[x] *= q; s2[x] *= q; s3[x] *= q; }
    }
    for (int k = 0; k < 4; k++) box5(sum + k * cn, ch, cw, tmp);

    for (int y = 0; y < fh; y++) {
        f32 *q = hi, *L = hi + 2 * SS; int l = xa[y / 4], k = xb[y / 4] - l;
        if (k <= 0) continue;
        row_up(wh, H, W, 4, y + ry, lo, L); memcpy(pl + 9 * FF, L + rx, fw * 4); row_up(rp, H, W, 4, y + ry, lo, L); memcpy(pl + 10 * FF, L + rx, fw * 4);
        row_up(td, qh, qw, 4, y, q, pl + 11 * FF);
        for (int k = 0; k < 4; k++) row_up(sum + k * cn, ch, cw, 2, y, q, pl + (12 + k) * FF);
        row_up(odd, ph, pw, 2, y, q, pl + 16 * FF);
        u8 *op = P->out + (size_t)(y + Y0) * P->out_s + 3 * (X0 + l);
        split3(P->im + (size_t)(y + Y0) * P->im_s + 3 * (X0 + l), pl, pl + FF, pl + 2 * FF, k); split3(P->res + (size_t)(y + Y0) * P->res_s + 3 * (X0 + l), pl + 3 * FF, pl + 4 * FF, pl + 5 * FF, k); split3(op, pl + 6 * FF, pl + 7 * FF, pl + 8 * FF, k);
        const f32 *g = pl + l;
        hand_full(k, Q->e0, Q->e1, pl, pl + FF, pl + 2 * FF, pl + 3 * FF, pl + 4 * FF, pl + 5 * FF, pl + 6 * FF, pl + 7 * FF, pl + 8 * FF, (const f32 *)((const char *)P->top + (size_t)(y + Y0) * P->top_s) + X0 + l,
                  b1 + (size_t)y * fw + l, b0 + (size_t)y * fw + l, g + 11 * FF, g + 9 * FF, g + 10 * FF, g + 12 * FF, g + 13 * FF, g + 14 * FF, g + 15 * FF, g + 16 * FF);
        put3(op, pl + 6 * FF, pl + 7 * FF, pl + 8 * FF, k);
    }

    if (P->dbg_cut) for (int y = 0; y < fh; y++) for (int x = 0; x < fw; x++) P->dbg_cut[(size_t)(y + Y0) * P->w + x + X0] = cut[(size_t)y * fw + x] / 255.f;
    return 0;
}
"""
FLAGS = ["-O3", "-march=native", "-ffast-math", "-fPIC"]


class _Pic(ctypes.Structure):
    _fields_ = ([(k, ctypes.c_void_p) for k in ("im", "res", "top", "out")]
                + [(k, ctypes.c_long) for k in ("im_s", "res_s", "top_s", "out_s")]
                + [("h", ctypes.c_int), ("w", ctypes.c_int), ("im2", ctypes.c_void_p), ("hands2", ctypes.c_void_p), ("arms2", ctypes.c_void_p),
                   ("h2", ctypes.c_int), ("w2", ctypes.c_int)]
                + [(k, ctypes.c_void_p) for k in ("im4", "rep4", "t4", "head4", "face4", "bg4", "tdil", "tero")]
                + [("h4", ctypes.c_int), ("w4", ctypes.c_int), ("dbg_conf", ctypes.c_void_p), ("dbg_cut", ctypes.c_void_p),
                   ("mem", ctypes.c_void_p), ("mem_size", ctypes.c_size_t)])


class _Par(ctypes.Structure):
    _fields_ = [(k, ctypes.c_float) for k in HAIR]


class _ParH(ctypes.Structure):
    _fields_ = [(k, ctypes.c_float) for k in HAND] + [("steps", ctypes.c_int), ("cell", ctypes.c_int)]


def _open(path):
    lib = ctypes.CDLL(path)
    lib.edges_base.argtypes = [ctypes.c_void_p]
    for f in (lib.edges_hair, lib.edges_hand):
        f.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 4
        f.restype = ctypes.c_int
    return lib


def _load():
    """Compile the C part (once per source, compiler flags and processor) and load it; None if that does not work."""
    try:
        with open("/proc/cpuinfo") as f:
            cpu = [line for line in f if line.startswith("flags")][:1]
    except OSError:
        cpu = []
    key = hashlib.sha256("\n".join([C_SOURCE, " ".join(FLAGS)] + cpu).encode()).hexdigest()[:16]
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "__pycache__", f"live_edges_{key}.so")
    if os.path.exists(path):
        try:
            return _open(path)
        except OSError:  # a broken file: made again
            pass
    try:
        with tempfile.TemporaryDirectory() as tmp:
            c, o, so = (os.path.join(tmp, "live_edges." + x) for x in ("c", "o", "so"))
            with open(c, "w") as f:
                f.write(C_SOURCE)
            # two steps: -ffast-math must not reach the linker (it could change the float mode of the whole process)
            subprocess.run(["gcc", *FLAGS, "-c", c, "-o", o], check=True, capture_output=True, timeout=60)
            subprocess.run(["gcc", "-shared", o, "-o", so, "-lm"], check=True, capture_output=True, timeout=60)
            try:  # kept for the next start; renamed in one step, so that another process never sees half a file
                os.makedirs(os.path.dirname(path), exist_ok=True)
                part = f"{path}.{os.getpid()}"
                shutil.copyfile(so, part)
                os.replace(part, path)
            except OSError:
                pass
            return _open(so)
    except Exception as e:  # no compiler, ...
        detail = (getattr(e, "stderr", b"") or b"").decode(errors="replace")[:300]
        log.warning("live_edges: no C library (%s %s): plain blending is used", e, detail)
        return None


_lib = _load()
_par, _parh = _Par(**HAIR), _ParH(**HAND, steps=HAND_STEPS, cell=HAND_CELL)
_said = set()
_own = threading.local()             # every thread has its own work memory (only the touched part of it really exists)
MEMORY = 96 << 20


def _once(key, text, *args):
    if key not in _said:
        _said.add(key)
        log.warning(text, *args)


# ------------------------------------------------------------------------------------------- the Python part
_K5, _K7, _K13 = (np.ones((n, n), np.uint8) for n in (5, 7, 13))


def _half(x):
    return cv2.resize(x, (x.shape[1] >> 1, x.shape[0] >> 1), interpolation=cv2.INTER_AREA)


def _above(x, t):
    return cv2.threshold(x, t, 255, cv2.THRESH_BINARY)[1]


def _plain(im, res, top):
    return cv2.blendLinear(im, res, top, 1 - top)


def _addr(a):
    return a.ctypes.data


def _joined(boxes):
    """Boxes that overlap become one: every pixel may be changed only once (each box adds its change to the picture)."""
    boxes = list(boxes)
    i = 0
    while i < len(boxes):
        a = boxes[i]
        k = next((j for j in range(len(boxes)) if j != i and boxes[j][0] < a[2] and a[0] < boxes[j][2]
                  and boxes[j][1] < a[3] and a[1] < boxes[j][3]), None)
        if k is None:
            i += 1
            continue
        b = boxes.pop(k)
        i -= k < i
        boxes[i] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
        i = 0
    return boxes


def blend_on_top(im, res, top, hide, masks, x0, y0, x1, y1, debug=None):
    """im: camera picture, res: picture with the robe (both BGR uint8, h x w), top: float32 0..1 (1 = im stays in front),
    hide: not used, masks: the parser's dictionary for the whole frame (this region: x0..x1, y0..y1, even numbers).
    Returns the blended region. debug: give a dict to get the maps (slow)."""
    if _lib is None:
        return _plain(im, res, top)
    try:
        return _blend(im, res, top, masks, x0, y0, x1, y1, debug)
    except Exception as e:  # never stop the live picture for an edge
        _once("error", "live_edges: plain blending is used for a frame: %s: %s", type(e).__name__, e)
        return _plain(im, res, top)


def _blend(im, res, top, masks, x0, y0, x1, y1, debug):
    h, w = top.shape
    if h < 32 or w < 32:
        return _plain(im, res, top)
    if (h | w | x0 | y0) & 1 or w > 1800 or im.shape != (h, w, 3) or res.shape != (h, w, 3):
        raise ValueError(f"region {w}x{h} at {x0},{y0}")
    im, res = (a if a.dtype == np.uint8 and a.strides[1:] == (3, 1) else np.ascontiguousarray(a, np.uint8) for a in (im, res))
    top = top if top.dtype == np.float32 and top.strides[1] == 4 else np.ascontiguousarray(top, np.float32)
    part = np.s_[y0 // 2:y0 // 2 + h // 2, x0 // 2:x0 // 2 + w // 2]
    small = {k: masks[k][part] for k in ("head", "face", "background", "hands")}
    if any(m.shape != (h // 2, w // 2) for m in small.values()):
        raise ValueError("the masks do not cover the region")
    out = np.empty_like(res)
    mem = getattr(_own, "mem", None)
    if mem is None:
        mem = _own.mem = np.empty(MEMORY, np.uint8)
    # small versions, made a multiple of 16 px large (so that all sizes fit)
    py, px = -(h >> 1) % 8, -(w >> 1) % 8

    def pad(z):
        return cv2.copyMakeBorder(z, 0, py, 0, px, cv2.BORDER_REPLICATE)

    im2, res2 = _half(im), _half(res)
    im2, res2, t2 = pad(im2), pad(res2), pad(_half(cv2.convertScaleAbs(top, alpha=255.0)))
    im4, res4, t4 = _half(im2), _half(res2), _half(t2)
    head4, face4, bg4 = (_half(pad(small[k])) for k in ("head", "face", "background"))
    hands2 = pad(small["hands"])
    arms = masks.get("arms")                                   # (an older parser without it: nothing is called an arm)
    arms2 = pad(arms[part]) if arms is not None and arms[part].shape == (h // 2, w // 2) else np.zeros_like(hands2)
    d = cv2.split(cv2.absdiff(im4, res4))
    rep4 = cv2.max(cv2.max(d[0], d[1]), d[2])                  # how much the robe changed the picture here
    H4, W4 = t4.shape
    HC, WC = H4 >> 2, W4 >> 2                                  # cells of 16 px
    tdil, tero = cv2.dilate(t4, _K7), cv2.erode(t4, _K13)
    # where is work to do: eighth-size maps of hair, hands and replaced picture, not farther than 28 px from each other
    replaced = cv2.dilate(_above(_half(cv2.min(cv2.bitwise_not(t4), cv2.convertScaleAbs(rep4, alpha=12))), 50), _K7)
    hair = cv2.dilate(_above(_half(cv2.min(cv2.subtract(head4, face4), t4)), 50), _K7)
    hx, hy, hw, hh = cv2.boundingRect(cv2.bitwise_and(hair, replaced))
    rest8, head8 = _half(cv2.subtract(t4, head4)), _half(head4)          # in front, but not part of the head: hands
    hand = cv2.bitwise_and(_above(rest8, 25), cv2.compare(cv2.blur(rest8, (3, 3)), cv2.blur(head8, (3, 3)), cv2.CMP_GT))
    n, label, stat, _ = cv2.connectedComponentsWithStats(cv2.dilate(hand, _K5), connectivity=8)
    conf = cut = None
    if debug is not None:
        conf, cut = np.zeros((H4, W4), np.float32), np.zeros((h, w), np.float32)
        debug.update(conf4=conf, cut=cut, boxes=[])
    pic = _Pic(_addr(im), _addr(res), _addr(top), _addr(out), im.strides[0], res.strides[0], top.strides[0], out.strides[0], h, w,
               _addr(im2), _addr(hands2), _addr(arms2), im2.shape[0], im2.shape[1], _addr(im4), _addr(rep4), _addr(t4), _addr(head4),
               _addr(face4), _addr(bg4), _addr(tdil), _addr(tero), H4, W4,
               _addr(conf) if conf is not None else None, _addr(cut) if cut is not None else None, _addr(mem), mem.size)
    p = ctypes.byref(pic)
    _lib.edges_base(p)                                         # today's blending ...
    bad = 0
    if hw:                                                     # ... and the differences that hair and hands make
        bad |= _lib.edges_hair(p, ctypes.byref(_par), hx >> 1, hy >> 1, min((hx + hw + 1) >> 1, WC), min((hy + hh + 1) >> 1, HC))
    boxes = []
    for i in range(1, n):
        x, y, bw, bh = (int(v) for v in stat[i, :4])
        mine = cv2.compare(label[y:y + bh, x:x + bw], i, cv2.CMP_EQ)
        if cv2.countNonZero(cv2.bitwise_and(mine, replaced[y:y + bh, x:x + bw])):
            boxes.append((x >> 1, y >> 1, min((x + bw + 1) >> 1, WC), min((y + bh + 1) >> 1, HC)))
    for box in _joined(boxes):
        bad |= _lib.edges_hand(p, ctypes.byref(_parh), *box)
        if debug is not None:
            debug["boxes"].append(box)
    if bad:
        _once("room", "live_edges: not enough room for a region of %dx%d: part of the edges is not cleaned", w, h)
    return out
