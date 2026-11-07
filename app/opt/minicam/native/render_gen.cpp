/*
 * Halide generators for the night-video render (AllskyStudio's
 * _FrameRenderer.render + _quantize, minicam.allsky.fastrender): the same
 * float32 operations as the numpy code, fused into one pass and spread over
 * the cores. The one blur of the colour-noise reduction stays in OpenCV
 * between render_chroma and render_final, as does the dilate/blur of the
 * clipped-star mask after render_mask.
 *
 * All images are interleaved BGR float32 (c innermost), "sky units" 0..255.
 *
 * render_mask:   max(B, G, R) of the linear input >= thr -> uint8 0/1 (x, y).
 * render_chroma: chrominance (v - I) averaged over 2x2 blocks (INTER_AREA /2).
 * render_final:  the rest: sRGB linearisation, black point / white balance /
 *                white (+ neutral blend where clipped), colour-noise blend,
 *                arcsinh or curve tone map on the 3x3-boxed luminance,
 *                colour convergence, gamut, saturation, contrast, quantise.
 */
#include "Halide.h"

using namespace Halide;

namespace {

Var x("x"), y("y"), c("c");

/* interleaved (c, x, y) float32 image of 3 channels */
void interleaved(GeneratorInput<Buffer<float, 3>> &b)
{
	b.dim(0).set_bounds(0, 3).set_stride(1);
	b.dim(1).set_stride(3);
}

/* sRGB-encoded 0..255 -> linear 0..255 through the 4096 table, as numpy:
 * idx = img * (4095/255) + 0.5, clipped to [0, 4095], truncated */
Expr linear(GeneratorInput<Buffer<float, 1>> &lut, Expr srgb, Expr v)
{
	Expr idx = cast<int>(clamp(v * (4095.0f / 255.0f) + 0.5f, 0.0f, 4095.0f));
	return select(srgb, lut(idx), v);
}

/* channels after black point, white balance and white: v = x * a + b,
 * then where the sensor clipped v += (x * an + bn - v) * t */
struct Stretch {
	Expr v[3];
};

Stretch stretch_input(Expr xl[3], GeneratorInput<Buffer<float, 1>> &coef, Expr use_clip, Expr t)
{
	Stretch s;
	for (int k = 0; k < 3; k++) {
		Expr v = xl[k] * coef(k) + coef(3 + k);
		Expr vn = xl[k] * coef(6 + k) + coef(9 + k);
		s.v[k] = select(use_clip, v + (vn - v) * t, v);
	}
	return s;
}

/* cv2.transform with [[1/3, 1/3, 1/3]] */
Expr luma(const Stretch &s)
{
	const float m = 1.0f / 3.0f;
	return s.v[0] * m + s.v[1] * m + s.v[2] * m;
}

void schedule_rows(Func f, const Target &t, int rows = 16)
{
	Var yo("yo"), yi("yi");
	f.split(y, yo, yi, rows).parallel(yo).vectorize(x, t.natural_vector_size<float>() * 2);
}

class RenderMask : public Generator<RenderMask> {
public:
	Input<Buffer<float, 3>> img{"img"};
	Input<Buffer<float, 1>> srgb_lut{"srgb_lut"};
	Input<bool> srgb{"srgb"};
	Input<float> thr{"thr"};
	Output<Buffer<uint8_t, 2>> out{"out"};

	void generate()
	{
		interleaved(img);
		Expr b = linear(srgb_lut, srgb, img(0, x, y));
		Expr g = linear(srgb_lut, srgb, img(1, x, y));
		Expr r = linear(srgb_lut, srgb, img(2, x, y));
		out(x, y) = cast<uint8_t>(select(max(max(b, g), r) >= thr, 1, 0));
		schedule_rows(out, get_target());
	}
};

/* per-pixel stretched channels and luminance, shared by the two pipelines */
struct Pixel {
	Func v{"v"};	/* (x, y) -> Tuple(B, G, R) */
	Func I{"I"};
};

Pixel pixel(GeneratorInput<Buffer<float, 3>> &img, GeneratorInput<Buffer<float, 1>> &srgb_lut, Expr srgb,
	    GeneratorInput<Buffer<float, 2>> &tmap, Expr use_clip, GeneratorInput<Buffer<float, 1>> &coef)
{
	Pixel p;
	Expr xl[3];
	for (int k = 0; k < 3; k++)
		xl[k] = linear(srgb_lut, srgb, img(k, x, y));
	Expr t = tmap(clamp(x, tmap.dim(0).min(), tmap.dim(0).max()),
		      clamp(y, tmap.dim(1).min(), tmap.dim(1).max()));
	Stretch s = stretch_input(xl, coef, use_clip, t);
	p.v(x, y) = Tuple(s.v[0], s.v[1], s.v[2]);
	p.I(x, y) = luma(s);
	return p;
}

class RenderChroma : public Generator<RenderChroma> {
public:
	Input<Buffer<float, 3>> img{"img"};
	Input<Buffer<float, 1>> srgb_lut{"srgb_lut"};
	Input<bool> srgb{"srgb"};
	Input<Buffer<float, 2>> tmap{"tmap"};
	Input<bool> use_clip{"use_clip"};
	Input<Buffer<float, 1>> coef{"coef"};	/* a[3], b[3], an[3], bn[3], BGR */
	Output<Buffer<float, 3>> out{"out"};	/* (c, x/2, y/2) interleaved */

	void generate()
	{
		interleaved(img);
		Pixel p = pixel(img, srgb_lut, srgb, tmap, use_clip, coef);
		Func ch("ch");
		ch(x, y) = Tuple(p.v(x, y)[0] - p.I(x, y), p.v(x, y)[1] - p.I(x, y),
				 p.v(x, y)[2] - p.I(x, y));
		/* INTER_AREA by 2 (resizeAreaFast): ((a + b) + c + d) * 0.25 */
		Expr xs = 2 * x, ys = 2 * y;
		Expr v[3];
		for (int k = 0; k < 3; k++)
			v[k] = (ch(xs, ys)[k] + ch(xs + 1, ys)[k] + ch(xs, ys + 1)[k] +
				ch(xs + 1, ys + 1)[k]) * 0.25f;
		out(c, x, y) = mux(c, {v[0], v[1], v[2]});
		out.dim(0).set_bounds(0, 3).set_stride(1);
		out.dim(1).set_stride(3);
		out.reorder(c, x, y).bound(c, 0, 3).unroll(c);
		Var yo("yo"), yi("yi");
		out.split(y, yo, yi, 8).parallel(yo).vectorize(x, get_target().natural_vector_size<float>());
	}
};

class RenderFinal : public Generator<RenderFinal> {
public:
	GeneratorParam<bool> out16{"out16", false};

	Input<Buffer<float, 3>> img{"img"};
	Input<Buffer<float, 1>> srgb_lut{"srgb_lut"};
	Input<bool> srgb{"srgb"};
	Input<Buffer<float, 2>> tmap{"tmap"};
	Input<bool> use_clip{"use_clip"};
	Input<Buffer<float, 1>> coef{"coef"};
	Input<Buffer<float, 3>> cb{"cb"};		/* blurred half-res chrominance */
	Input<bool> use_chroma{"use_chroma"};
	Input<float> bg_v{"bg_v"};
	Input<float> inv12sig{"inv12sig"};		/* float32(1 / (12 sig_v)) */
	Input<Buffer<float, 1>> lut{"lut"};		/* tone curve on [0, 1], N entries */
	Input<int> over_mode{"over_mode"};		/* 0: asinh above white, 1: end slope */
	Input<float> beta{"beta"};
	Input<float> ab{"ab"};
	Input<float> slope0{"slope0"};
	Input<float> end_val{"end_val"};
	Input<float> end_slope{"end_slope"};
	Input<float> converge{"converge"};
	Input<float> sat{"sat"};			/* <= 0: no saturation step */
	Input<bool> use_cb{"use_cb"};
	Input<float> contrast{"contrast"};
	Input<float> bright{"bright"};			/* float32(0.5 + b / 255) */
	Output<Buffer<>> out{"out", 3};			/* (c, x, y) interleaved */

	void generate()
	{
		interleaved(img);
		cb.dim(0).set_bounds(0, 3).set_stride(1);
		cb.dim(1).set_stride(3);
		Pixel p = pixel(img, srgb_lut, srgb, tmap, use_clip, coef);

		/* Ig = cv2.blur(I, (3, 3), BORDER_REPLICATE) */
		Func Ic("Ic");
		Ic(x, y) = p.I(clamp(x, 0, img.dim(1).extent() - 1), clamp(y, 0, img.dim(2).extent() - 1));
		Func Ig("Ig");
		Expr s3 = 0.0f;
		for (int j = -1; j <= 1; j++)
			for (int i = -1; i <= 1; i++)
				s3 = s3 + Ic(x + i, y + j);
		Ig(x, y) = s3 * (1.0f / 9.0f);

		/* cb upsampled x2 by cv2.resize INTER_LINEAR (float weights 0.25 / 0.75,
		 * edges replicated) */
		Expr sw = cb.dim(1).extent(), sh = cb.dim(2).extent();
		Expr fx = (cast<float>(x) + 0.5f) * 0.5f - 0.5f;
		Expr fy = (cast<float>(y) + 0.5f) * 0.5f - 0.5f;
		Expr sx = cast<int>(floor(fx)), sy = cast<int>(floor(fy));
		Expr ax = fx - floor(fx), ay = fy - floor(fy);
		ax = select(sx < 0 || sx >= sw - 1, 0.0f, ax);
		ay = select(sy < 0 || sy >= sh - 1, 0.0f, ay);
		sx = clamp(sx, 0, sw - 1);
		sy = clamp(sy, 0, sh - 1);
		Expr sx1 = min(sx + 1, sw - 1), sy1 = min(sy + 1, sh - 1);

		Func vk("vk");	/* stretched channels after the colour-noise blend */
		Expr I = p.I(x, y);
		Expr keep = clamp((I - bg_v) * inv12sig, 0.0f, 1.0f);
		Expr vv[3];
		for (int k = 0; k < 3; k++) {
			Expr h0 = cb(k, sx, sy) * (1.0f - ax) + cb(k, sx1, sy) * ax;
			Expr h1 = cb(k, sx, sy1) * (1.0f - ax) + cb(k, sx1, sy1) * ax;
			Expr up = h0 * (1.0f - ay) + h1 * ay;
			Expr ch = p.v(x, y)[k] - I;
			vv[k] = select(use_chroma, (ch - up) * keep + up + I, p.v(x, y)[k]);
		}
		vk(x, y) = Tuple(vv[0], vv[1], vv[2]);

		/* tone map of the boxed luminance */
		Expr ig = Ig(x, y);
		Expr n1 = cast<float>(lut.dim(0).extent() - 1);
		Expr idx = cast<int>(clamp(ig * n1 + 0.5f, 0.0f, n1));
		Expr fI = select(ig <= 0.0f, 0.0f, lut(idx));
		fI = select(ig >= 1.0f,
			    select(over_mode == 0, asinh(beta * ig) / ab, end_val + (ig - 1.0f) * end_slope), fI);
		Expr kf = select(ig > 1e-7f, fI / max(ig, 1e-7f), slope0);
		Expr q = pow(clamp(fI, 0.0f, 1.0f), converge);
		Func tone("tone");
		tone(x, y) = Tuple(kf, select(converge > 0.0f, 1.0f - q, 1.0f), select(converge > 0.0f, fI * q, 0.0f));

		/* out = v * k, *= (1 - q), += fI q ; then finish() */
		Expr o[3];
		for (int k = 0; k < 3; k++)
			o[k] = vk(x, y)[k] * tone(x, y)[0] * tone(x, y)[1] + tone(x, y)[2];
		Expr mx = max(max(o[0], o[1]), o[2]);
		Expr inv = 1.0f / max(mx, 1.0f);
		for (int k = 0; k < 3; k++)
			o[k] = clamp(o[k] * inv, 0.0f, 1.0f);
		/* _saturation_f: luminance kept, gain limited per pixel */
		Expr yl = o[0] * 0.114f + o[1] * 0.587f + o[2] * 0.299f;
		Expr d[3];
		for (int k = 0; k < 3; k++)
			d[k] = o[k] - yl;
		Expr dmax = max(max(d[0], d[1]), d[2]);
		Expr dmin = min(min(d[0], d[1]), d[2]);
		Expr ks = sat;
		ks = select(dmax > 1e-6f, min(ks, (1.0f - yl) / max(dmax, 1e-6f)), ks);
		ks = select(dmin < -1e-6f, min(ks, yl / max(-dmin, 1e-6f)), ks);
		for (int k = 0; k < 3; k++) {
			Expr s = select(sat > 0.0f, d[k] * ks + yl, o[k]);
			s = select(use_cb, (s - 0.5f) * contrast + bright, s);
			o[k] = clamp(s, 0.0f, 1.0f);
		}
		Func fin("fin");
		fin(x, y) = Tuple(o[0], o[1], o[2]);
		Expr scale = out16 ? 65535.0f : 255.0f;
		Type t = out16 ? UInt(16) : UInt(8);
		Expr val = mux(c, {fin(x, y)[0], fin(x, y)[1], fin(x, y)[2]});
		out(c, x, y) = cast(t, clamp(val * scale + 0.5f, 0.0f, scale));

		/* schedule: strips of rows over the cores; the boxed luminance and the
		 * per-pixel colour work computed once per pixel, vectorised */
		const int vec = get_target().natural_vector_size<float>();
		out.dim(0).set_bounds(0, 3).set_stride(1);
		out.dim(1).set_stride(3);
		Var yo("yo"), yi("yi");
		out.reorder(c, x, y).bound(c, 0, 3).unroll(c);
		out.split(y, yo, yi, 16).parallel(yo).vectorize(x, vec);
		Ic.compute_at(out, yo).vectorize(x, vec);
		fin.compute_at(out, yi).vectorize(x, vec);
	}
};


/* bgr_to_nv12: BGR uint8 -> NV12, BT.709 limited range (what the x264 path
 * got from ffmpeg's scale=out_color_matrix=bt709:out_range=tv), chroma from
 * the 2x2 mean of R, G, B; input of the hardware encoder (aw_venc) */
class BgrToNv12 : public Generator<BgrToNv12> {
public:
	Input<Buffer<uint8_t, 3>> bgr{"bgr"};		/* c, x, y */
	Output<Buffer<uint8_t, 2>> y_out{"y_out"};	/* x, y */
	Output<Buffer<uint8_t, 3>> uv_out{"uv_out"};	/* c (u, v), x/2, y/2 */

	void generate()
	{
		bgr.dim(0).set_bounds(0, 3).set_stride(1);
		bgr.dim(1).set_stride(3);
		Func f("f");
		f(c, x, y) = cast<float>(bgr(c, x, y));
		Expr b = f(0, x, y), g = f(1, x, y), r = f(2, x, y);
		y_out(x, y) = cast<uint8_t>(clamp(16.0f + (219.0f / 255.0f) * (0.2126f * r + 0.7152f * g + 0.0722f * b) + 0.5f, 0.0f, 255.0f));
		Expr mb = (f(0, 2 * x, 2 * y) + f(0, 2 * x + 1, 2 * y) + f(0, 2 * x, 2 * y + 1) + f(0, 2 * x + 1, 2 * y + 1)) * 0.25f;
		Expr mg = (f(1, 2 * x, 2 * y) + f(1, 2 * x + 1, 2 * y) + f(1, 2 * x, 2 * y + 1) + f(1, 2 * x + 1, 2 * y + 1)) * 0.25f;
		Expr mr = (f(2, 2 * x, 2 * y) + f(2, 2 * x + 1, 2 * y) + f(2, 2 * x, 2 * y + 1) + f(2, 2 * x + 1, 2 * y + 1)) * 0.25f;
		Expr k = 224.0f / 255.0f;
		Expr u = 128.0f + k * (-0.114572f * mr - 0.385428f * mg + 0.5f * mb);
		Expr v = 128.0f + k * (0.5f * mr - 0.454153f * mg - 0.045847f * mb);
		uv_out(c, x, y) = cast<uint8_t>(clamp(select(c == 0, u, v) + 0.5f, 0.0f, 255.0f));
		uv_out.dim(0).set_bounds(0, 2).set_stride(1);
		uv_out.dim(1).set_stride(2);
		const int vec = get_target().natural_vector_size<float>();
		Var yo("yo"), yi("yi");
		y_out.split(y, yo, yi, 16).parallel(yo).vectorize(x, vec * 2);
		uv_out.reorder(c, x, y).bound(c, 0, 2).unroll(c);
		uv_out.split(y, yo, yi, 8).parallel(yo).vectorize(x, vec);
	}
};

}  // namespace

HALIDE_REGISTER_GENERATOR(RenderMask, render_mask)
HALIDE_REGISTER_GENERATOR(RenderChroma, render_chroma)
HALIDE_REGISTER_GENERATOR(RenderFinal, render_final)
HALIDE_REGISTER_GENERATOR(BgrToNv12, bgr_to_nv12)
