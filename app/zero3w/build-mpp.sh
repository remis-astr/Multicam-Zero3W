#!/bin/sh
# Rockchip MPP (librockchip_mpp) pour l'encodeur vidéo matériel rk_venc :
# pas de paquet Debian/Armbian, compilé depuis les sources officielles
# (https://github.com/rockchip-linux/mpp, Apache-2.0), version figée.
# 1.0.11 : sources incomplètes (av1d_parser2_syntax.c manquant), d'où 1.0.10.
# Installé dans /usr/local (en-têtes include/rockchip, lib/librockchip_mpp.so).
# À lancer en root sur la carte, ~5-10 min ; relancer ensuite install.sh.
set -e
TAG=1.0.10
dir=$(mktemp -d)
git -c advice.detachedHead=false clone -q --depth 1 --branch "$TAG" \
	https://github.com/rockchip-linux/mpp.git "$dir/mpp"
cmake -S "$dir/mpp" -B "$dir/b" -DCMAKE_BUILD_TYPE=Release \
	-DCMAKE_INSTALL_PREFIX=/usr/local -DBUILD_TEST=OFF
nice make -C "$dir/b" -j4
make -C "$dir/b" install
ldconfig
rm -rf "$dir"
echo "MPP $TAG installé dans /usr/local"
