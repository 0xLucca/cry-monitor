#!/bin/sh
set -eu
umask 077

exec python receive_esp32_clips.py \
    --host receiver-ingest \
    --port "${CRY_RECEIVER_PORT:-3333}" \
    --sensitivity "${CRY_SENSITIVITY:-balanced}" \
    --event-db /var/lib/cry-monitor/events.sqlite3 \
    --episode-gap-seconds "${CRY_EPISODE_GAP_SECONDS:-15}" \
    --mqtt-host mosquitto \
    --mqtt-port 1883 \
    --room-id "${CRY_ROOM_ID:-nursery}" \
    --sensor-node "${CRY_SENSOR_NODE:-nursery-esp32-01}" \
    --processing-node "${CRY_PROCESSING_NODE:-raspberry-pi-01}"
