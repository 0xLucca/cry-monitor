FROM alpine:3.22

RUN apk add --no-cache stunnel \
    && mkdir -p /var/run/stunnel

COPY system/automation/deployment/docker/tls-gateway/stunnel.conf /etc/stunnel/stunnel.conf
COPY system/automation/deployment/docker/tls-gateway/homeassistant.conf /etc/stunnel/homeassistant.conf

CMD ["stunnel", "/etc/stunnel/stunnel.conf"]
