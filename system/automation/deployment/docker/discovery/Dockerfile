FROM python:3.11-alpine

RUN python -m pip install --no-cache-dir zeroconf==0.147.2 ifaddr==0.2.0 \
    && adduser -D -u 10002 discovery

COPY system/automation/deployment/docker/discovery/advertise.py /usr/local/bin/advertise-cry-monitor

USER 10002:10002
ENTRYPOINT ["python", "/usr/local/bin/advertise-cry-monitor"]
