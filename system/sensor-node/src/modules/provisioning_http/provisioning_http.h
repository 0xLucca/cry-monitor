#ifndef SENSOR_NODE_PROVISIONING_HTTP_H
#define SENSOR_NODE_PROVISIONING_HTTP_H

#include "esp_err.h"
#include "esp_http_server.h"

struct wifi_provisioning;

typedef struct {
    httpd_handle_t handle;
    struct wifi_provisioning *owner;
} provisioning_http_server_t;

esp_err_t provisioning_http_start(provisioning_http_server_t *server, struct wifi_provisioning *owner);
void provisioning_http_stop(provisioning_http_server_t *server);

#endif  /* SENSOR_NODE_PROVISIONING_HTTP_H */
