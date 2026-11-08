#!/bin/sh
# Build libdevelop.so (Halide preview rendering) and libstreakprep.so
# (per-pixel work of the streak detector) on the board.
# Needs Debian libhalide19-dev. Without it, Multicam falls back to numpy.
set -e
cd "$(dirname "$0")"
inc=/usr/include/halide19
lib=/usr/lib/aarch64-linux-gnu
tmp=$(mktemp -d)
g++ -O2 -std=c++17 -I$inc develop_gen.cpp -o "$tmp/develop_gen" \
	-Wl,--whole-archive $lib/libHalide_GenGen19.a -Wl,--no-whole-archive \
	-lHalide19 -lpthread -ldl
"$tmp/develop_gen" -g develop_half -o "$tmp" -e static_library,h target=host
g++ -O2 -std=c++17 -shared -fPIC -I$inc -I"$tmp" develop.cpp "$tmp/develop_half.a" \
	-o libdevelop.so -lpthread -ldl
g++ -O2 -std=c++17 -I$inc streakprep_gen.cpp -o "$tmp/streakprep_gen" \
	-Wl,--whole-archive $lib/libHalide_GenGen19.a -Wl,--no-whole-archive \
	-lHalide19 -lpthread -ldl
# three pipelines, one shared Halide runtime
for g in streak_gray streak_bg streak_feat; do
	"$tmp/streakprep_gen" -g $g -o "$tmp" -e static_library,h target=host-no_runtime
done
"$tmp/streakprep_gen" -r halide_runtime -o "$tmp" target=host
g++ -O2 -std=c++17 -shared -fPIC -I$inc -I"$tmp" streakprep.cpp "$tmp/streak_gray.a" \
	"$tmp/streak_bg.a" "$tmp/streak_feat.a" "$tmp/halide_runtime.a" \
	-o libstreakprep.so -lpthread -ldl
# night-video render (minicam.allsky.fastrender)
g++ -O2 -std=c++17 -I$inc render_gen.cpp -o "$tmp/render_gen" \
	-Wl,--whole-archive $lib/libHalide_GenGen19.a -Wl,--no-whole-archive \
	-lHalide19 -lpthread -ldl
"$tmp/render_gen" -g render_mask -o "$tmp" -e static_library,h target=host-no_runtime
"$tmp/render_gen" -g render_chroma -o "$tmp" -e static_library,h target=host-no_runtime
"$tmp/render_gen" -g bgr_to_nv12 -o "$tmp" -e static_library,h target=host-no_runtime
"$tmp/render_gen" -g render_final -f render_final8 -o "$tmp" -e static_library,h \
	target=host-no_runtime out16=false out.type=uint8
"$tmp/render_gen" -g render_final -f render_final16 -o "$tmp" -e static_library,h \
	target=host-no_runtime out16=true out.type=uint16
mkdir -p "$tmp/rt"
"$tmp/render_gen" -r halide_runtime -o "$tmp/rt" target=host
g++ -O2 -std=c++17 -shared -fPIC -I$inc -I"$tmp" render.cpp "$tmp/render_mask.a" \
	"$tmp/render_chroma.a" "$tmp/bgr_to_nv12.a" "$tmp/render_final8.a" "$tmp/render_final16.a" \
	"$tmp/rt/halide_runtime.a" -o librender.so -lpthread -ldl
rm -r "${tmp:?}"
# hardware H.264 encoder of the A733 (needs libcedarc-dev-2.0.0-arm64)
if [ -f /usr/include/vencoder.h ]; then
	gcc -O2 -std=c11 -Wall -o aw_venc aw_venc.c -lvencoder -lMemAdapter -lpthread -lm -lrt -ldl
	echo built aw_venc
fi
# hardware H.264 encoder of the RK3566 (rkvenc; needs Rockchip MPP,
# zero3w/build-mpp.sh, headers in /usr/local/include/rockchip)
if [ -f /usr/local/include/rockchip/rk_mpi.h ]; then
	gcc -O2 -std=c11 -Wall -I/usr/local/include -o rk_venc rk_venc.c \
		-L/usr/local/lib -Wl,-rpath,/usr/local/lib -lrockchip_mpp -lpthread
	echo built rk_venc
fi
echo built libdevelop.so libstreakprep.so librender.so
