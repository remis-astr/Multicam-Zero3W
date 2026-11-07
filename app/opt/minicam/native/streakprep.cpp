/*
 * C entry points of libstreakprep.so, called from Python with ctypes
 * (minicam.allsky.streaks). Wrap the Halide pipelines of streakprep_gen.cpp.
 * Arrays are C-contiguous numpy arrays: (h, w, 3) uint16 BGR, (h, w) float32,
 * (3, h, w) uint8.
 */
#include <cstdint>

#include "HalideBuffer.h"
#include "streak_bg.h"
#include "streak_feat.h"
#include "streak_gray.h"

using Halide::Runtime::Buffer;

static Buffer<float> plane(const float *p, int w, int h)
{
	return Buffer<float>(const_cast<float *>(p), w, h);
}

extern "C" int streak_gray_run(const uint16_t *bgr, int width, int height, int scale, float *out)
{
	halide_dimension_t d[3] = {{0, 3, 1}, {0, width, 3}, {0, height, 3 * width}};
	Buffer<uint16_t> in(const_cast<uint16_t *>(bgr), 3, d);
	Buffer<float> o = plane(out, width / scale, height / scale);
	return streak_gray(in, scale, o);
}

extern "C" int streak_bg_run(const float *h0, const float *h1, const float *h2, const float *h3,
			     const float *h4, const float *g, int width, int height, float *bg, float *diff)
{
	Buffer<float> b = plane(bg, width, height), d = plane(diff, width, height);
	return streak_bg(plane(h0, width, height), plane(h1, width, height), plane(h2, width, height),
			 plane(h3, width, height), plane(h4, width, height), plane(g, width, height), b, d);
}

extern "C" int streak_feat_run(const float *diff, const float *diff_prev, const float *bg, int width,
			       int height, float s, float s_prev, float bg_med, float s5, uint8_t *out)
{
	Buffer<uint8_t> o(out, width, height, 3);
	return streak_feat(plane(diff, width, height), plane(diff_prev, width, height),
			   plane(bg, width, height), s, s_prev, bg_med, s5, o);
}
