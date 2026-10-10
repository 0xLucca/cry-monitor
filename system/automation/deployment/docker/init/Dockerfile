FROM python:3.11-alpine3.21

RUN apk add --no-cache mosquitto

COPY system/automation/deployment/docker/init/init.py /usr/local/bin/cry-monitor-init
COPY system/automation/deployment/docker/init/pairing.py /usr/local/bin/pairing.py

ENTRYPOINT ["python", "/usr/local/bin/cry-monitor-init"]
