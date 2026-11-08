/*
 * rk_venc: H.264 on the RK3566 hardware encoder (rkvenc, Rockchip MPP), for
 * the night videos of minicam (allsky_app._AsyncWriter, codec "h264_hw").
 * Same interface as aw_venc (Multicam A7S, Allwinner A733), so the rest of
 * the pipeline is unchanged:
 *
 *   stdin  : NV12 frames, tightly packed (width x height Y, then UV)
 *   stdout : H.264 Annex-B (SPS/PPS before every IDR), muxed by ffmpeg -c copy
 *   stderr : diagnostics
 *
 * Fixed QP (MPP_ENC_RC_MODE_FIXQP), High profile, CABAC, 8x8 transform: a
 * still night sky must not turn into blocks (same choice as aw_venc).
 *
 * Needs Rockchip MPP (librockchip_mpp, built from rockchip-linux/mpp) and
 * read/write access to /dev/mpp_service and /dev/dma_heap/system (udev rule
 * zero3w/99-minicam-mpp.rules, group video).
 *
 * Call sequence after test/mpi_enc_test.c of rockchip-linux/mpp (Apache-2.0).
 */
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <getopt.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <rockchip/rk_mpi.h>
#include <rockchip/mpp_buffer.h>
#include <rockchip/mpp_frame.h>
#include <rockchip/mpp_packet.h>
#include <rockchip/mpp_meta.h>
#include <rockchip/rk_venc_cfg.h>

#define NAME "rk_venc"

typedef struct {
	unsigned width, height, fps, gop;
	int qp_i, qp_p;
} Options;

static volatile sig_atomic_t g_stop;

static void on_signal(int s)
{
	(void)s;
	g_stop = 1;
}

static unsigned align16(unsigned v)
{
	return (v + 15u) & ~15u;
}

static int write_all(int fd, const void *p, size_t n)
{
	const unsigned char *b = p;
	while (n > 0) {
		ssize_t w = write(fd, b, n);
		if (w < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		b += w;
		n -= (size_t)w;
	}
	return 0;
}

/* 1: full read, 0: EOF before any byte, -1: error or truncated */
static int read_all(int fd, void *p, size_t n, int started)
{
	unsigned char *b = p;
	size_t got = 0;
	while (got < n) {
		ssize_t r = read(fd, b + got, n - got);
		if (r < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		if (r == 0)
			return (got == 0 && !started) ? 0 : -1;
		got += (size_t)r;
	}
	return 1;
}

/* rows of `width` bytes into a buffer of stride `stride` */
static int read_plane(unsigned char *dst, unsigned width, unsigned rows, unsigned stride, int started)
{
	for (unsigned y = 0; y < rows; y++) {
		int r = read_all(STDIN_FILENO, dst + (size_t)y * stride, width, started || y > 0);
		if (r != 1)
			return r;
	}
	return 1;
}

static void usage(void)
{
	fprintf(stderr, "usage: " NAME " --width W --height H [--fps 25] [--qp 22] [--qp-p QP]\n"
			"        [--gop 25] < nv12 > h264\n");
}

static int parse(int argc, char **argv, Options *o)
{
	static const struct option lo[] = {
		{"width", 1, 0, 'w'}, {"height", 1, 0, 'h'}, {"fps", 1, 0, 'f'}, {"qp", 1, 0, 'q'},
		{"qp-p", 1, 0, 'p'},  {"gop", 1, 0, 'g'},
		/* accepted for aw_venc compatibility, unused */
		{"vbv", 1, 0, 'v'}, {"pskip", 1, 0, 's'}, {"product", 1, 0, 'c'}, {0, 0, 0, 0}};
	*o = (Options){0, 0, 25, 25, 22, -1};
	int c;
	while ((c = getopt_long(argc, argv, "", lo, NULL)) != -1) {
		long v = strtol(optarg, NULL, 10);
		switch (c) {
		case 'w': o->width = (unsigned)v; break;
		case 'h': o->height = (unsigned)v; break;
		case 'f': o->fps = (unsigned)v; break;
		case 'q': o->qp_i = (int)v; break;
		case 'p': o->qp_p = (int)v; break;
		case 'g': o->gop = (unsigned)v; break;
		case 'v': case 's': case 'c': break;
		default: return -1;
		}
	}
	if (o->qp_p < 0)
		o->qp_p = o->qp_i;
	if (o->width < 16 || o->height < 16 || (o->width & 1) || (o->height & 1) || o->fps == 0 ||
	    o->qp_i < 1 || o->qp_i > 51 || o->qp_p < 1 || o->qp_p > 51 || o->gop == 0)
		return -1;
	return 0;
}

#define CHECK(call, what)                                                  \
	do {                                                               \
		MPP_RET r_ = (call);                                       \
		if (r_ != MPP_OK) {                                        \
			fprintf(stderr, NAME ": %s failed (%d)\n", what, r_); \
			goto out;                                          \
		}                                                          \
	} while (0)

int main(int argc, char **argv)
{
	Options o;
	if (parse(argc, argv, &o)) {
		usage();
		return 2;
	}
	signal(SIGINT, on_signal);
	signal(SIGTERM, on_signal);
	signal(SIGPIPE, SIG_IGN);

	const unsigned hs = align16(o.width), vs = align16(o.height);
	const size_t frame_size = (size_t)hs * vs * 3 / 2;
	int ret = 1, frames = 0;

	MppCtx ctx = NULL;
	MppApi *mpi = NULL;
	MppEncCfg cfg = NULL;
	MppBufferGroup grp = NULL;
	MppBuffer frm_buf = NULL, pkt_buf = NULL;

	CHECK(mpp_create(&ctx, &mpi), "mpp_create");
	CHECK(mpp_init(ctx, MPP_CTX_ENC, MPP_VIDEO_CodingAVC), "mpp_init");
	CHECK(mpp_enc_cfg_init(&cfg), "mpp_enc_cfg_init");
	CHECK(mpi->control(ctx, MPP_ENC_GET_CFG, cfg), "MPP_ENC_GET_CFG");

	mpp_enc_cfg_set_s32(cfg, "prep:width", (RK_S32)o.width);
	mpp_enc_cfg_set_s32(cfg, "prep:height", (RK_S32)o.height);
	mpp_enc_cfg_set_s32(cfg, "prep:hor_stride", (RK_S32)hs);
	mpp_enc_cfg_set_s32(cfg, "prep:ver_stride", (RK_S32)vs);
	mpp_enc_cfg_set_s32(cfg, "prep:format", MPP_FMT_YUV420SP);
	mpp_enc_cfg_set_s32(cfg, "prep:range", MPP_FRAME_RANGE_MPEG);

	mpp_enc_cfg_set_s32(cfg, "rc:mode", MPP_ENC_RC_MODE_FIXQP);
	mpp_enc_cfg_set_s32(cfg, "rc:fps_in_flex", 0);
	mpp_enc_cfg_set_s32(cfg, "rc:fps_in_num", (RK_S32)o.fps);
	mpp_enc_cfg_set_s32(cfg, "rc:fps_in_denom", 1);
	mpp_enc_cfg_set_s32(cfg, "rc:fps_out_flex", 0);
	mpp_enc_cfg_set_s32(cfg, "rc:fps_out_num", (RK_S32)o.fps);
	mpp_enc_cfg_set_s32(cfg, "rc:fps_out_denom", 1);
	mpp_enc_cfg_set_s32(cfg, "rc:gop", (RK_S32)o.gop);
	mpp_enc_cfg_set_s32(cfg, "rc:qp_init", o.qp_p);
	mpp_enc_cfg_set_s32(cfg, "rc:qp_min", o.qp_p);
	mpp_enc_cfg_set_s32(cfg, "rc:qp_max", o.qp_p);
	mpp_enc_cfg_set_s32(cfg, "rc:qp_min_i", o.qp_i);
	mpp_enc_cfg_set_s32(cfg, "rc:qp_max_i", o.qp_i);
	mpp_enc_cfg_set_s32(cfg, "rc:qp_ip", o.qp_p - o.qp_i);

	mpp_enc_cfg_set_s32(cfg, "codec:type", MPP_VIDEO_CodingAVC);
	mpp_enc_cfg_set_s32(cfg, "h264:profile", 100);	/* High */
	mpp_enc_cfg_set_s32(cfg, "h264:level", o.width * o.height > 2088960 ? 51 : 41);
	mpp_enc_cfg_set_s32(cfg, "h264:cabac_en", 1);
	mpp_enc_cfg_set_s32(cfg, "h264:cabac_idc", 0);
	mpp_enc_cfg_set_s32(cfg, "h264:trans8x8", 1);
	CHECK(mpi->control(ctx, MPP_ENC_SET_CFG, cfg), "MPP_ENC_SET_CFG");

	MppEncHeaderMode hdr = MPP_ENC_HEADER_MODE_EACH_IDR;
	CHECK(mpi->control(ctx, MPP_ENC_SET_HEADER_MODE, &hdr), "MPP_ENC_SET_HEADER_MODE");
	MppEncSeiMode sei = MPP_ENC_SEI_MODE_DISABLE;
	CHECK(mpi->control(ctx, MPP_ENC_SET_SEI_CFG, &sei), "MPP_ENC_SET_SEI_CFG");

	CHECK(mpp_buffer_group_get_internal(&grp, MPP_BUFFER_TYPE_DRM | MPP_BUFFER_FLAGS_CACHABLE),
	      "buffer group");
	CHECK(mpp_buffer_get(grp, &frm_buf, frame_size), "frame buffer");
	CHECK(mpp_buffer_get(grp, &pkt_buf, frame_size), "packet buffer");

	unsigned char *y = mpp_buffer_get_ptr(frm_buf);
	unsigned char *uv = y + (size_t)hs * vs;

	while (!g_stop) {
		int r = read_plane(y, o.width, o.height, hs, 0);
		if (r == 1)
			r = read_plane(uv, o.width, o.height / 2, hs, 1);
		if (r == 0)
			break;	/* clean EOF */
		if (r < 0) {
			fprintf(stderr, NAME ": truncated input after %d frames\n", frames);
			goto out;
		}
		mpp_buffer_sync_end(frm_buf);

		MppFrame frame = NULL;
		MppPacket packet = NULL;
		CHECK(mpp_frame_init(&frame), "mpp_frame_init");
		mpp_frame_set_width(frame, o.width);
		mpp_frame_set_height(frame, o.height);
		mpp_frame_set_hor_stride(frame, hs);
		mpp_frame_set_ver_stride(frame, vs);
		mpp_frame_set_fmt(frame, MPP_FMT_YUV420SP);
		mpp_frame_set_buffer(frame, frm_buf);
		mpp_frame_set_eos(frame, 0);

		mpp_packet_init_with_buffer(&packet, pkt_buf);
		mpp_packet_set_length(packet, 0);
		mpp_meta_set_packet(mpp_frame_get_meta(frame), KEY_OUTPUT_PACKET, packet);

		MPP_RET e = mpi->encode_put_frame(ctx, frame);
		mpp_frame_deinit(&frame);
		if (e != MPP_OK) {
			fprintf(stderr, NAME ": encode_put_frame failed (%d)\n", e);
			mpp_packet_deinit(&packet);
			goto out;
		}
		MppPacket out_pkt = NULL;
		e = mpi->encode_get_packet(ctx, &out_pkt);
		if (e != MPP_OK || !out_pkt) {
			fprintf(stderr, NAME ": encode_get_packet failed (%d)\n", e);
			mpp_packet_deinit(&packet);
			goto out;
		}
		if (write_all(STDOUT_FILENO, mpp_packet_get_pos(out_pkt), mpp_packet_get_length(out_pkt))) {
			mpp_packet_deinit(&out_pkt);
			fprintf(stderr, NAME ": write failed after %d frames\n", frames);
			goto out;
		}
		mpp_packet_deinit(&out_pkt);
		frames++;
	}
	ret = 0;
	fprintf(stderr, NAME ": %d frames %ux%u, QP %d/%d\n", frames, o.width, o.height, o.qp_i, o.qp_p);
out:
	if (pkt_buf)
		mpp_buffer_put(pkt_buf);
	if (frm_buf)
		mpp_buffer_put(frm_buf);
	if (grp)
		mpp_buffer_group_put(grp);
	if (cfg)
		mpp_enc_cfg_deinit(cfg);
	if (ctx)
		mpp_destroy(ctx);
	return ret;
}
