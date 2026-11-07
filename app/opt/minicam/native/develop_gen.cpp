/*
 * Halide generator for Multicam on the Cubie A7S: Bayer RAW (uint16) ->
 * BGR uint8 at half resolution, for the live preview.
 *
 * Each 2x2 quad gives one pixel (R, mean of the two G, B) — demosaic and 2x
 * downscale in one step, as in tools/preview. Unlike tools/preview, the
 * tone curve is not computed here: the three 4096-entry lookup tables
 * (black level, white balance, brightness/contrast, gamma) come from
 * CameraController._lut_set(), so the preview matches the full-resolution
 * rendering exactly. Output is interleaved BGR (c innermost), as OpenCV
 * expects.
 */
#include "Halide.h"

using namespace Halide;

class DevelopHalf : public Generator<DevelopHalf> {
public:
	Input<Buffer<uint16_t, 2>> raw{"raw"};		/* x, y: sensor pixels */
	Input<Buffer<uint8_t, 1>> lut_r{"lut_r"};	/* 4096 entries each */
	Input<Buffer<uint8_t, 1>> lut_g{"lut_g"};
	Input<Buffer<uint8_t, 1>> lut_b{"lut_b"};
	Input<int> rx{"rx"};				/* position of R in the quad */
	Input<int> ry{"ry"};
	Output<Buffer<uint8_t, 3>> out{"out"};		/* c (B, G, R), x, y */

	void generate()
	{
		Var x("x"), y("y"), c("c");

		Expr r = raw(2 * x + rx, 2 * y + ry);
		Expr b = raw(2 * x + 1 - rx, 2 * y + 1 - ry);
		Expr g = cast<uint16_t>((cast<uint32_t>(raw(2 * x + 1 - rx, 2 * y + ry)) +
					 cast<uint32_t>(raw(2 * x + rx, 2 * y + 1 - ry))) / 2);
		Expr idx_r = clamp(cast<int>(r), 0, 4095);
		Expr idx_g = clamp(cast<int>(g), 0, 4095);
		Expr idx_b = clamp(cast<int>(b), 0, 4095);

		out(c, x, y) = select(c == 0, lut_b(idx_b), c == 1, lut_g(idx_g), lut_r(idx_r));

		lut_r.dim(0).set_bounds(0, 4096);
		lut_g.dim(0).set_bounds(0, 4096);
		lut_b.dim(0).set_bounds(0, 4096);
		out.dim(0).set_bounds(0, 3).set_stride(1);
		out.dim(1).set_stride(3);

		/*
		 * x vectorised, c unrolled, single thread: measured on the A7S, the
		 * Halide thread pool's spinning costs more CPU than it saves on a
		 * half-resolution frame (5.8 ms CPU per frame on 1 thread, 19 ms on
		 * 8), and the preview has no latency need below that.
		 */
		out.bound(c, 0, 3)
			.reorder(c, x, y)
			.unroll(c)
			.vectorize(x, 8, TailStrategy::GuardWithIf);
	}
};

HALIDE_REGISTER_GENERATOR(DevelopHalf, develop_half)
