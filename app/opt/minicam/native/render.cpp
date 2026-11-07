/*
 * C entry points of librender.so, called from Python with ctypes
 * (minicam.allsky.fastrender). Wrap the Halide pipelines of render_gen.cpp.
 * Images are C-contiguous numpy arrays: (h, w, 3) float32 BGR, (h, w) uint8 /
 * float32 planes, (h/2, w/2, 3) float32, (h, w, 3) uint8 or uint16 output.
 */
#include <cstdint>

#include "HalideBuffer.h"
#include "bgr_to_nv12.h"
#include "render_chroma.h"
#include "render_final16.h"
#include "render_final8.h"
#include "render_mask.h"

using Halide::Runtime::Buffer;

static Buffer<float> bgr(const float *p, int w, int h)
{
	halide_dimension_t d[3] = {{0, 3, 1}, {0, w, 3}, {0, h, 3 * w}};
	return Buffer<float>(const_cast<float *>(p), 3, d);
}

static Buffer<float> vec(const float *p, int n)
{
	return Buffer<float>(const_cast<float *>(p), n);
}

static Buffer<float> plane(const float *p, int w, int h)
{
	return Buffer<float>(const_cast<float *>(p), w, h);
}

extern "C" int render_mask_run(const float *img, int w, int h, const float *srgb_lut, int srgb,
			       float thr, uint8_t *out)
{
	Buffer<uint8_t> o(out, w, h);
	return render_mask(bgr(img, w, h), vec(srgb_lut, 4096), srgb != 0, thr, o);
}

extern "C" int render_chroma_run(const float *img, int w, int h, const float *srgb_lut, int srgb,
				 const float *tmap, int tw, int th, int use_clip, const float *coef,
				 float *out)
{
	Buffer<float> o = bgr(out, w / 2, h / 2);
	return render_chroma(bgr(img, w, h), vec(srgb_lut, 4096), srgb != 0, plane(tmap, tw, th),
			     use_clip != 0, vec(coef, 12), o);
}

/* fp: bg_v, inv12sig, beta, ab, slope0, end_val, end_slope, converge, sat,
 *     contrast, bright ; ip: srgb, use_clip, use_chroma, over_mode, use_cb, out16 */
extern "C" int render_final_run(const float *img, int w, int h, const float *srgb_lut,
				const float *tmap, int tw, int th, const float *coef, const float *cb,
				int cw, int ch, const float *lut, int lut_n, const float *fp,
				const int *ip, void *out)
{
	halide_dimension_t d[3] = {{0, 3, 1}, {0, w, 3}, {0, h, 3 * w}};
	Buffer<float> in = bgr(img, w, h), t = plane(tmap, tw, th), c = bgr(cb, cw, ch);
	if (ip[5]) {
		Buffer<uint16_t> o(static_cast<uint16_t *>(out), 3, d);
		return render_final16(in, vec(srgb_lut, 4096), ip[0] != 0, t, ip[1] != 0, vec(coef, 12), c,
				      ip[2] != 0, fp[0], fp[1], vec(lut, lut_n), ip[3], fp[2], fp[3], fp[4],
				      fp[5], fp[6], fp[7], fp[8], ip[4] != 0, fp[9], fp[10], o);
	}
	Buffer<uint8_t> o(static_cast<uint8_t *>(out), 3, d);
	return render_final8(in, vec(srgb_lut, 4096), ip[0] != 0, t, ip[1] != 0, vec(coef, 12), c,
			     ip[2] != 0, fp[0], fp[1], vec(lut, lut_n), ip[3], fp[2], fp[3], fp[4], fp[5],
			     fp[6], fp[7], fp[8], ip[4] != 0, fp[9], fp[10], o);
}

/* (h, w, 3) uint8 BGR -> NV12 in one buffer of w*h*3/2 bytes (Y, then UV) */
extern "C" int bgr_to_nv12_run(const uint8_t *bgr8, int w, int h, uint8_t *out)
{
	halide_dimension_t d[3] = {{0, 3, 1}, {0, w, 3}, {0, h, 3 * w}};
	Buffer<uint8_t> in(const_cast<uint8_t *>(bgr8), 3, d);
	Buffer<uint8_t> yb(out, w, h);
	halide_dimension_t du[3] = {{0, 2, 1}, {0, w / 2, 2}, {0, h / 2, w}};
	Buffer<uint8_t> uv(out + (size_t)w * h, 3, du);
	return bgr_to_nv12(in, yb, uv);
}
