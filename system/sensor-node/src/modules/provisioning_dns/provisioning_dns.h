#ifndef SENSOR_NODE_PROVISIONING_DNS_H
#define SENSOR_NODE_PROVISIONING_DNS_H

#include <stdbool.h>

#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

typedef struct {
    TaskHandle_t task_handle;
    int socket_fd;
    bool running;
} provisioning_dns_server_t;

esp_err_t provisioning_dns_start(provisioning_dns_server_t *server);
void provisioning_dns_stop(provisioning_dns_server_t *server);

#endif  /* SENSOR_NODE_PROVISIONING_DNS_H */
