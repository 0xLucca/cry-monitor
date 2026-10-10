FROM alpine:3.22

RUN apk add --no-cache stunnel python3 \
    && mkdir -p /var/run/stunnel

COPY system/automation/deployment/docker/tls-gateway/stunnel.conf /etc/stunnel/stunnel.conf
COPY system/automation/deployment/docker/tls-gateway/homeassistant.conf /etc/stunnel/homeassistant.conf
COPY system/automation/deployment/docker/init/pairing.py /opt/pairing.py

CMD ["sh", "-c", "python3 /opt/pairing.py sync && exec stunnel /etc/stunnel/stunnel.conf"]
