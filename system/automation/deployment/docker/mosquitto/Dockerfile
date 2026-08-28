FROM eclipse-mosquitto:2.0

COPY system/automation/deployment/mosquitto.conf /mosquitto/config/mosquitto.conf
COPY system/automation/deployment/mosquitto.acl /mosquitto/config/acl

RUN chmod 0600 /mosquitto/config/mosquitto.conf /mosquitto/config/acl
