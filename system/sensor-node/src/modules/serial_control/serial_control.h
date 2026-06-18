#ifndef SENSOR_NODE_SERIAL_CONTROL_H
#define SENSOR_NODE_SERIAL_CONTROL_H

#include <stdbool.h>

#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

typedef void (*serial_control_command_handler_t)(void *context, const char *line);

typedef struct {
    TaskHandle_t task_handle;
    bool running;
    void *context;
    serial_control_command_handler_t handler;
} serial_control_t;

esp_err_t serial_control_start(
    serial_control_t *control,
    void *context,
    serial_control_command_handler_t handler);
void serial_control_stop(serial_control_t *control);

#endif  /* SENSOR_NODE_SERIAL_CONTROL_H */
