#!/bin/sh
set -eu

NETWORK=cry-monitor-local
SUBNET=192.0.2.0/24

for path in \
    /srv/homeassistant/config \
    /srv/cry-monitor/mosquitto/config/mosquitto.conf \
    /srv/cry-monitor/mosquitto/config/acl \
    /srv/cry-monitor/mosquitto/config/passwords \
    /srv/cry-monitor/mosquitto/data
do
    if [ ! -e "$path" ]; then
        echo "Missing required runtime path: $path" >&2
        exit 1
    fi
done

if ! docker network inspect "$NETWORK" >/dev/null 2>&1; then
    docker network create --driver bridge --subnet "$SUBNET" "$NETWORK" >/dev/null
fi

docker rm -f homeassistant mosquitto >/dev/null 2>&1 || true

docker run -d \
    --name mosquitto \
    --restart unless-stopped \
    --network "$NETWORK" \
    -p 127.0.0.1:1883:1883 \
    -v /srv/cry-monitor/mosquitto/config/mosquitto.conf:/mosquitto/config/mosquitto.conf \
    -v /srv/cry-monitor/mosquitto/config/acl:/mosquitto/config/acl \
    -v /srv/cry-monitor/mosquitto/config/passwords:/mosquitto/config/passwords \
    -v /srv/cry-monitor/mosquitto/data:/mosquitto/data \
    eclipse-mosquitto:2.0 >/dev/null

docker run -d \
    --name homeassistant \
    --privileged \
    --restart unless-stopped \
    --network "$NETWORK" \
    -p 8123:8123 \
    -e TZ=UTC \
    -v /srv/homeassistant/config:/config \
    ghcr.io/home-assistant/home-assistant:stable >/dev/null

/usr/local/sbin/cry-monitor-firewall

docker ps --filter name=homeassistant --filter name=mosquitto \
    --format '{{.Names}} {{.Status}} {{.Ports}}'
