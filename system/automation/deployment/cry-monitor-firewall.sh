#!/bin/sh
set -eu

CHAIN=CRY-MONITOR-EGRESS
SUBNET=192.0.2.0/24

iptables -N "$CHAIN" 2>/dev/null || true
iptables -F "$CHAIN"
iptables -A "$CHAIN" -s "$SUBNET" -d 192.0.2.0/24 -j ACCEPT
iptables -A "$CHAIN" -s "$SUBNET" -d 192.168.0.0/16 -j ACCEPT
iptables -A "$CHAIN" -s "$SUBNET" -d 10.0.0.0/8 -j ACCEPT
iptables -A "$CHAIN" -s "$SUBNET" -d 172.16.0.0/12 -j ACCEPT
iptables -A "$CHAIN" -s "$SUBNET" -j REJECT
iptables -A "$CHAIN" -j RETURN

iptables -C DOCKER-USER -j "$CHAIN" 2>/dev/null || \
    iptables -I DOCKER-USER 1 -j "$CHAIN"
