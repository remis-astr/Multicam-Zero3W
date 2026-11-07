/*
 * Halide generators for the streak detector (minicam.allsky.streaks): the
 * per-pixel work around StreakNet, fused and spread over the cores. Results
 * are those of the numpy code they replace (same integer grey weights as
 * OpenCV, same min/max median, same float32 operations), except asinh, which
 * may differ from numpy's by one ulp (rarely one uint8 level on channel 2).
 *
 * streak_gray: BGR uint16 (c innermost) -> grey float32, mean of each
 *              scale x scale block (cv2.cvtColor BGR2GRAY + INTER_AREA).
 * streak_bg:   median of the 5 previous grey frames, and current - median.
 * streak_feat: network input, uint8 (x, y, 3 planes): diff / s, previous
 *              diff / s_prev, asinh((bg - median(bg)) / 5 s), clipped to
 *              [-8, 24] and quantised as (v / 0.125 + 64).
 */
#include "Halide.h"

using namespace Halide;

namespace {

Var x("x"), y("y"), c("c");

void schedule_rows(Func f, const Target &t)
{
	Var yo("yo"), yi("yi");
	f.split(y, yo, yi, 16).parallel(yo).vectorize(x, t.natural_vector_size<float>() * 2);
}

class StreakGray : public Generator<StreakGray> {
public:
	Input<Buffer<uint16_t, 3>> bgr{"bgr"};	/* c, x, y */
	Input<int> scale{"scale"};
	Output<Buffer<float, 2>> out{"out"};

	void generate()
	{
		/* OpenCV 4.10 BGR2GRAY on uint16: 15-bit weights, rounded (found
		 * exact on random images; the 14-bit weights of the 8-bit path
		 * differ by one level on 0.3 % of the pixels) */
		Func grey("grey");
		grey(x, y) = (cast<uint32_t>(bgr(0, x, y)) * 3735 + cast<uint32_t>(bgr(1, x, y)) * 19235 +
			      cast<uint32_t>(bgr(2, x, y)) * 9798 + 16384) >> 15;
		RDom r(0, scale, 0, scale);
		Func acc("acc");
		acc(x, y) = sum(grey(x * scale + r.x, y * scale + r.y));
		/* integer sum (exact), then 1 / scale^2 (a power of two for 2 and 4) */
		out(x, y) = cast<float>(acc(x, y)) * (1.0f / cast<float>(scale * scale));
		schedule_rows(out, get_target());
	}
};

Expr median5(Expr a, Expr b, Expr c_, Expr d, Expr e)
{
	Expr f = max(min(a, b), min(c_, d));
	Expr g = min(max(a, b), max(c_, d));
	return max(min(e, f), min(max(e, f), g));
}

class StreakBg : public Generator<StreakBg> {
public:
	Input<Buffer<float, 2>> h0{"h0"}, h1{"h1"}, h2{"h2"}, h3{"h3"}, h4{"h4"};
	Input<Buffer<float, 2>> g{"g"};
	Output<Buffer<float, 2>> bg{"bg"};
	Output<Buffer<float, 2>> diff{"diff"};

	void generate()
	{
		Func m("m");
		m(x, y) = median5(h0(x, y), h1(x, y), h2(x, y), h3(x, y), h4(x, y));
		bg(x, y) = m(x, y);
		diff(x, y) = g(x, y) - m(x, y);
		schedule_rows(bg, get_target());
		schedule_rows(diff, get_target());
	}
};

class StreakFeat : public Generator<StreakFeat> {
public:
	Input<Buffer<float, 2>> diff{"diff"};
	Input<Buffer<float, 2>> diff_prev{"diff_prev"};
	Input<Buffer<float, 2>> bg{"bg"};
	Input<float> s{"s"};		/* noise of diff (float32 of numpy's weak scalar) */
	Input<float> s_prev{"s_prev"};
	Input<float> bg_med{"bg_med"};
	Input<float> s5{"s5"};		/* float32(5 * s) */
	Output<Buffer<uint8_t, 3>> out{"out"};	/* x, y, plane */

	void generate()
	{
		Expr lo = -8.0f, hi = 24.0f;
		Func v("v");
		v(x, y, c) = select(c == 0, clamp(diff(x, y) / s, lo, hi),
				    c == 1, clamp(diff_prev(x, y) / s_prev, lo, hi),
				    clamp(asinh((bg(x, y) - bg_med) / s5), lo, hi));
		out(x, y, c) = cast<uint8_t>(clamp(round(v(x, y, c) / 0.125f + 64.0f), 0.0f, 255.0f));
		out.bound(c, 0, 3).reorder(x, y, c).unroll(c);
		schedule_rows(out, get_target());
	}
};

}  // namespace

HALIDE_REGISTER_GENERATOR(StreakGray, streak_gray)
HALIDE_REGISTER_GENERATOR(StreakBg, streak_bg)
HALIDE_REGISTER_GENERATOR(StreakFeat, streak_feat)
