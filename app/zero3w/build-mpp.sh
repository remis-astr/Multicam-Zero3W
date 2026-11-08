#!/bin/sh
# Rockchip MPP (librockchip_mpp) pour l'encodeur vidéo matériel rk_venc :
# pas de paquet Debian/Armbian, compilé depuis les sources officielles
# (https://github.com/rockchip-linux/mpp, Apache-2.0), version figée.
# Le dépôt GitHub n'a pas les sources de certains décodeurs (h265d_parser.c,
# vp9d_parser.c, av1d_parser2_syntax.c) : décodeurs H.265/VP9/AV1 coupés,
# inutiles ici (seul l'encodeur H.264 sert).
# Installé dans /usr/local (en-têtes include/rockchip, lib/librockchip_mpp.so).
# À lancer en root sur la carte, ~5-10 min ; relancer ensuite install.sh.
set -e
TAG=1.0.10
dir=$(mktemp -d)
git -c advice.detachedHead=false clone -q --depth 1 --branch "$TAG" \
	https://github.com/rockchip-linux/mpp.git "$dir/mpp"
# hal/common/av1 est ajouté même sans décodeur AV1 (lien vers hal_av1d_rkv)
sed -i 's/^add_subdirectory(av1)$/if(HAVE_AV1D)\n    add_subdirectory(av1)\nendif()/' \
	"$dir/mpp/mpp/hal/common/CMakeLists.txt"
cmake -S "$dir/mpp" -B "$dir/b" -DCMAKE_BUILD_TYPE=Release \
	-DCMAKE_INSTALL_PREFIX=/usr/local -DBUILD_TEST=OFF \
	-DENABLE_H265D=OFF -DENABLE_VP9D=OFF -DENABLE_AV1D=OFF
nice make -C "$dir/b" -j4
make -C "$dir/b" install
ldconfig
rm -rf "$dir"
echo "MPP $TAG installé dans /usr/local"
