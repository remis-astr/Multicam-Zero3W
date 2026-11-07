/* Test du NPU RK3566 : charge un modèle .rknn, entrée nulle, N inférences chronométrées. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "rknn_api.h"

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

int main(int argc, char **argv) {
	if (argc < 2) { fprintf(stderr, "usage: %s model.rknn [n]\n", argv[0]); return 1; }
	int n = argc > 2 ? atoi(argv[2]) : 50;
	FILE *f = fopen(argv[1], "rb"); if (!f) { perror(argv[1]); return 1; }
	fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
	void *buf = malloc(sz); if (fread(buf, 1, sz, f) != (size_t)sz) return 1; fclose(f);

	rknn_context ctx; int r = rknn_init(&ctx, buf, sz, 0, NULL);
	if (r) { fprintf(stderr, "rknn_init: %d\n", r); return 1; }
	rknn_sdk_version v; rknn_query(ctx, RKNN_QUERY_SDK_VERSION, &v, sizeof v);
	printf("api %s, driver %s\n", v.api_version, v.drv_version);
	rknn_input_output_num io; rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io, sizeof io);
	rknn_tensor_attr a = { .index = 0 }; rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &a, sizeof a);
	printf("entrée %s %ux%ux%ux%u, %u sorties\n", a.name, a.dims[0], a.dims[1], a.dims[2], a.dims[3], io.n_output);

	rknn_input in = { .index = 0, .type = RKNN_TENSOR_UINT8, .fmt = RKNN_TENSOR_NHWC, .size = a.n_elems };
	in.buf = calloc(1, in.size);
	rknn_output *out = calloc(io.n_output, sizeof *out);
	for (unsigned i = 0; i < io.n_output; i++) out[i].want_float = 1;

	double best = 1e9, sum = 0;
	for (int i = 0; i < n + 3; i++) {
		double t0 = now_ms();
		if ((r = rknn_inputs_set(ctx, 1, &in)) || (r = rknn_run(ctx, NULL)) ||
		    (r = rknn_outputs_get(ctx, io.n_output, out, NULL))) { fprintf(stderr, "échec %d à l'itération %d\n", r, i); return 1; }
		double dt = now_ms() - t0;
		rknn_outputs_release(ctx, io.n_output, out);
		if (i >= 3) { sum += dt; if (dt < best) best = dt; }
	}
	rknn_perf_run p; rknn_query(ctx, RKNN_QUERY_PERF_RUN, &p, sizeof p);
	printf("%d inférences : moyenne %.2f ms, meilleure %.2f ms (NPU seul %.2f ms)\n", n, sum / n, best, p.run_duration / 1e3);
	rknn_destroy(ctx); return 0;
}
