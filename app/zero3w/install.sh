#!/bin/sh
# Installation de l'application sur la Zero 3W (à lancer en root sur la carte,
# depuis la copie de app/ : sh zero3w/install.sh). Ne touche pas au réseau.
set -e
cd "$(dirname "$0")/.."
DEBIAN_FRONTEND=noninteractive apt-get install -y -q \
    python3-numpy python3-opencv python3-fastapi python3-uvicorn \
    python3-websockets python3-multipart libzstd1
mkdir -p /opt/minicam
rm -rf /opt/minicam/src /opt/minicam/web
cp -r opt/minicam/src opt/minicam/web /opt/minicam/
find /opt/minicam -name __pycache__ -prune -exec rm -rf {} +
mkdir -p /etc/minicam
[ -f /etc/minicam/config.toml ] || cp zero3w/config.toml /etc/minicam/config.toml
install -d -o radxa -g radxa /var/lib/minicam /photos /timelapse
install -m 644 zero3w/minicam-api.service /etc/systemd/system/minicam-api.service
systemctl daemon-reload
systemctl enable minicam-api.service
systemctl restart minicam-api.service
