/* SPDX-License-Identifier: GPL-2.0 */
/*
 * Multicam Zero 3W: compatibility layer to build the Raspberry Pi sensor
 * drivers of Multicam (rpi-6.12 API) on the Rockchip vendor kernel 6.1, plus
 * the two subdev ops the Rockchip chain (csi2-dphy, mipi-csi2, rkcif) needs.
 */
#ifndef MULTICAM_RK_COMPAT_H
#define MULTICAM_RK_COMPAT_H

#include <media/v4l2-ctrls.h>
#include <media/v4l2-subdev.h>

/* Bus formats / control bases of newer kernels (values from mainline / rpi) */
#ifndef MEDIA_BUS_FMT_SENSOR_DATA
#define MEDIA_BUS_FMT_SENSOR_DATA		0x7002
/*
 * The Rockchip csi2-dphy asks the sensor for the format of its own source
 * pad number (1), which is the embedded-data pad on the Pi drivers: answer
 * with the image pad (0) for every pad.
 */
#define MC_PAD0_WRAPPER(orig)						\
static int orig##_mc(struct v4l2_subdev *sd,				\
		     struct v4l2_subdev_state *st,			\
		     struct v4l2_subdev_format *fmt)			\
{									\
	u32 pad = fmt->pad;						\
	int ret;							\
									\
	fmt->pad = 0;							\
	ret = orig(sd, st, fmt);					\
	fmt->pad = pad;							\
	return ret;							\
}

#endif
#ifndef MEDIA_BUS_FMT_Y16_1X16
#define MEDIA_BUS_FMT_Y16_1X16			0x202e
/*
 * The Rockchip csi2-dphy asks the sensor for the format of its own source
 * pad number (1), which is the embedded-data pad on the Pi drivers: answer
 * with the image pad (0) for every pad.
 */
#define MC_PAD0_WRAPPER(orig)						\
static int orig##_mc(struct v4l2_subdev *sd,				\
		     struct v4l2_subdev_state *st,			\
		     struct v4l2_subdev_format *fmt)			\
{									\
	u32 pad = fmt->pad;						\
	int ret;							\
									\
	fmt->pad = 0;							\
	ret = orig(sd, st, fmt);					\
	fmt->pad = pad;							\
	return ret;							\
}

#endif
#ifndef V4L2_CID_USER_ASPEED_BASE
#define V4L2_CID_USER_ASPEED_BASE		(V4L2_CID_USER_BASE + 0x11a0)
/*
 * The Rockchip csi2-dphy asks the sensor for the format of its own source
 * pad number (1), which is the embedded-data pad on the Pi drivers: answer
 * with the image pad (0) for every pad.
 */
#define MC_PAD0_WRAPPER(orig)						\
static int orig##_mc(struct v4l2_subdev *sd,				\
		     struct v4l2_subdev_state *st,			\
		     struct v4l2_subdev_format *fmt)			\
{									\
	u32 pad = fmt->pad;						\
	int ret;							\
									\
	fmt->pad = 0;							\
	ret = orig(sd, st, fmt);					\
	fmt->pad = pad;							\
	return ret;							\
}

#endif
/* 6.12 pm_runtime_get_if_active(dev) = 6.1 (dev, ign_usage_count true) */
#define pm_runtime_get_if_active(dev, ...) pm_runtime_get_if_active(dev, true)

/* 6.1: a subdev state keeps its pad formats in pads[].try_fmt/try_crop */
#define v4l2_subdev_state_get_format(st, pad, ...) (&(st)->pads[pad].try_fmt)
#define v4l2_subdev_state_get_crop(st, pad, ...) (&(st)->pads[pad].try_crop)

static inline int mc_active_size(struct v4l2_subdev *sd, u32 *w, u32 *h)
{
	struct v4l2_subdev_format f = {
		.which = V4L2_SUBDEV_FORMAT_ACTIVE,
		.pad = 0,
	};
	int ret = sd->ops->pad->get_fmt(sd, sd->active_state, &f);

	if (ret)
		return ret;
	*w = f.format.width;
	*h = f.format.height;
	return 0;
}

/* rkcif refuses to open the video node without g_frame_interval */
static inline int mc_g_frame_interval(struct v4l2_subdev *sd,
				      struct v4l2_subdev_frame_interval *fi)
{
	struct v4l2_ctrl *hb = v4l2_ctrl_find(sd->ctrl_handler, V4L2_CID_HBLANK);
	struct v4l2_ctrl *vb = v4l2_ctrl_find(sd->ctrl_handler, V4L2_CID_VBLANK);
	struct v4l2_ctrl *pr = v4l2_ctrl_find(sd->ctrl_handler, V4L2_CID_PIXEL_RATE);
	u32 w = 1920, h = 1080;
	u64 num, rate;

	mc_active_size(sd, &w, &h);
	num = (u64)(w + (hb ? hb->val : 0)) * (h + (vb ? vb->val : 0));
	rate = pr ? *pr->p_cur.p_s64 : 0;
	if (!rate) {
		fi->interval.numerator = 1;
		fi->interval.denominator = 30;
		return 0;
	}
	fi->interval.numerator = div_u64(num, 1000);
	fi->interval.denominator = div_u64(rate, 1000);
	return 0;
}

/* csi2-dphy / mipi-csi2 / rkcif read the bus from the sensor */
static inline int mc_mbus_config(struct v4l2_mbus_config *config,
				 unsigned int lanes)
{
	memset(config, 0, sizeof(*config));
	config->type = V4L2_MBUS_CSI2_DPHY;
	config->bus.mipi_csi2.num_data_lanes = lanes;
	return 0;
}

/*
 * Rockchip convention: rkcif uses CROP_BOUNDS as the crop it applies inside
 * the sensor output (called with a NULL state): report the output frame.
 */
#define MC_SELECTION_WRAPPER(orig)					\
static int orig##_mc(struct v4l2_subdev *sd,				\
		     struct v4l2_subdev_state *st,			\
		     struct v4l2_subdev_selection *sel)			\
{									\
	if (sel->target == V4L2_SEL_TGT_CROP_BOUNDS) {			\
		u32 w, h;						\
		int ret = mc_active_size(sd, &w, &h);			\
		if (ret)						\
			return ret;					\
		sel->r.left = 0;					\
		sel->r.top = 0;						\
		sel->r.width = w;					\
		sel->r.height = h;					\
		return 0;						\
	}								\
	return orig(sd, st, sel);					\
}

/*
 * The Rockchip csi2-dphy asks the sensor for the format of its own source
 * pad number (1), which is the embedded-data pad on the Pi drivers: answer
 * with the image pad (0) for every pad.
 */
#define MC_PAD0_WRAPPER(orig)						\
static int orig##_mc(struct v4l2_subdev *sd,				\
		     struct v4l2_subdev_state *st,			\
		     struct v4l2_subdev_format *fmt)			\
{									\
	u32 pad = fmt->pad;						\
	int ret;							\
									\
	fmt->pad = 0;							\
	ret = orig(sd, st, fmt);					\
	fmt->pad = pad;							\
	return ret;							\
}

#endif
