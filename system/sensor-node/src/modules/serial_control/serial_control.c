#include "modules/serial_control/serial_control.h"

#include <stdio.h>
#include <string.h>

#include "esp_log.h"

static const char *TAG = "serial_control";

static void serial_control_trim_line(char *line)
{
    size_t length = 0;

    if (line == NULL) {
        return;
    }

    length = strcspn(line, "\r\n");
    line[length] = '\0';
}

static void serial_control_task(void *arg)
{
    serial_control_t *control = (serial_control_t *) arg;
    char line[96];

    setvbuf(stdin, NULL, _IONBF, 0);
    ESP_LOGI(TAG, "Serial command task ready; use 'wifi-reset' to wipe credentials and reprovision");

    while (control->running) {
        if (fgets(line, sizeof(line), stdin) == NULL) {
            vTaskDelay(pdMS_TO_TICKS(100));
            continue;
        }

        serial_control_trim_line(line);
        if (line[0] == '\0') {
            continue;
        }

        if (control->handler != NULL) {
            control->handler(control->context, line);
        }
    }

    control->task_handle = NULL;
    vTaskDelete(NULL);
}

esp_err_t serial_control_start(
    serial_control_t *control,
    void *context,
    serial_control_command_handler_t handler)
{
    if (control == NULL || handler == NULL) {
        return ESP_ERR_INVALID_ARG;
    }

    if (control->running) {
        return ESP_OK;
    }

    memset(control, 0, sizeof(*control));
    control->context = context;
    control->handler = handler;
    control->running = true;
    if (xTaskCreate(serial_control_task, "serial_ctrl", 4096, control, 1, &control->task_handle) != pdPASS) {
        control->running = false;
        return ESP_ERR_NO_MEM;
    }

    return ESP_OK;
}

void serial_control_stop(serial_control_t *control)
{
    if (control == NULL) {
        return;
    }

    control->running = false;
}
