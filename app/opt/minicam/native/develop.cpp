/*
 * C entry point of libdevelop.so, called from Python with ctypes
 * (minicam.camera.controller). Wraps the Halide pipeline develop_half.
 */
#include <cstdint>

#include "HalideBuffer.h"
#include "develop_half.h"

using Halide::Runtime::Buffer;

extern "C" int develop_half_run(const uint16_t *raw, int width, int height, int stride,
				const uint8_t *lut_r, const uint8_t *lut_g, const uint8_t *lut_b,
				int rx, int ry, uint8_t *out)
{
	halide_dimension_t in_dims[2] = {{0, width, 1}, {0, height, stride}};
	halide_dimension_t out_dims[3] = {{0, 3, 1}, {0, width / 2, 3}, {0, height / 2, 3 * (width / 2)}};
	Buffer<uint16_t> in(const_cast<uint16_t *>(raw), 2, in_dims);
	Buffer<uint8_t> lr(const_cast<uint8_t *>(lut_r), 4096);
	Buffer<uint8_t> lg(const_cast<uint8_t *>(lut_g), 4096);
	Buffer<uint8_t> lb(const_cast<uint8_t *>(lut_b), 4096);
	Buffer<uint8_t> o(out, 3, out_dims);

	return develop_half(in, lr, lg, lb, rx, ry, o);
}
