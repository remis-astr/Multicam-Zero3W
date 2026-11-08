#!/bin/sh
# Installation de l'application sur la Zero 3W (à lancer en root sur la carte,
# depuis la copie de app/ : sh zero3w/install.sh). Ne touche pas au client
# Wi-Fi (netplan) ; ajoute la liaison USB et le point d'accès MULTICAM.
set -e
cd "$(dirname "$0")/.."
DEBIAN_FRONTEND=noninteractive apt-get install -y -q \
    python3-numpy python3-opencv python3-fastapi python3-uvicorn \
    python3-websockets python3-multipart libzstd1 ffmpeg python3-pil nftables \
    libhalide19-dev g++
mkdir -p /opt/minicam
rm -rf /opt/minicam/src /opt/minicam/web
rm -rf /opt/minicam/allsky
cp -r opt/minicam/src opt/minicam/web opt/minicam/allsky /opt/minicam/
find /opt/minicam -name __pycache__ -prune -exec rm -rf {} +
# Rendus Halide (aperçu, vidéo de nuit, traînées) : compilés sur la carte
# (~2 min), refaits seulement quand les sources changent
mkdir -p /opt/minicam/native
cp opt/minicam/native/*.cpp opt/minicam/native/*.c opt/minicam/native/build.sh /opt/minicam/native/
# l'encodeur matériel (rk_venc) dépend aussi de la présence de MPP
sum=$( (cat /opt/minicam/native/*.cpp /opt/minicam/native/*.c /opt/minicam/native/build.sh; \
	ls /usr/local/include/rockchip/rk_mpi.h 2>/dev/null) | sha256sum | cut -d' ' -f1)
if [ "$(cat /opt/minicam/native/.built 2>/dev/null)" != "$sum" ] || [ ! -f /opt/minicam/native/librender.so ]; then
    (cd /opt/minicam/native && sh build.sh) && echo "$sum" > /opt/minicam/native/.built
fi
mkdir -p /etc/minicam
[ -f /etc/minicam/config.toml ] || cp zero3w/config.toml /etc/minicam/config.toml
install -d -o radxa -g radxa /var/lib/minicam /photos /timelapse
install -m 755 zero3w/sbin/minicam-select-sensor zero3w/sbin/minicam-settime zero3w/sbin/minicam-led zero3w/sbin/minicam-guide-relay /usr/local/sbin/
install -m 440 zero3w/minicam.sudoers /etc/sudoers.d/minicam
visudo -cf /etc/sudoers.d/minicam
install -m 644 zero3w/minicam-api.service /etc/systemd/system/minicam-api.service
# encodeur vidéo matériel (rk_venc) utilisable par le service (groupe video)
install -m 644 zero3w/99-minicam-mpp.rules /etc/udev/rules.d/
udevadm control --reload && udevadm trigger --subsystem-match=dma_heap --subsystem-match=mpp_class 2>/dev/null || true
chgrp video /dev/mpp_service /dev/dma_heap/system 2>/dev/null && chmod 660 /dev/mpp_service /dev/dma_heap/system || true
# Liaison USB Ethernet (port OTG) : gadget + networkd, sans toucher au Wi-Fi
install -m 644 zero3w/net/minicam-net-usb.service /etc/systemd/system/
install -m 644 zero3w/net/40-minicam-usb.network /etc/systemd/network/
# Point d'accès MULTICAM (5 GHz canal 36, ap0 à côté du client wlan0)
DEBIAN_FRONTEND=noninteractive apt-get install -y -q hostapd
systemctl mask hostapd.service
install -m 644 zero3w/net/hostapd-multicam.conf /etc/minicam/hostapd-multicam.conf
install -m 755 zero3w/net/minicam-ap-up /usr/local/sbin/
install -m 644 zero3w/net/minicam-ap.service /etc/systemd/system/
install -m 644 zero3w/net/30-minicam-ap.network /etc/systemd/network/
systemctl daemon-reload
systemctl enable minicam-net-usb.service minicam-ap.service
systemctl start minicam-net-usb.service
networkctl reload
systemctl enable minicam-api.service
systemctl restart minicam-api.service
