#include <stdbool.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#include "driver/gpio.h"
#include "esp_check.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#ifndef SOUND_TRIGGER_GPIO
#define SOUND_TRIGGER_GPIO 8
#endif

#ifndef SOUND_TRIGGER_REPORT_INTERVAL_MS
#define SOUND_TRIGGER_REPORT_INTERVAL_MS 100
#endif

static const char *TAG = "sound_trigger_monitor";
static portMUX_TYPE s_edge_counter_lock = portMUX_INITIALIZER_UNLOCKED;
static volatile uint32_t s_rising_edges = 0;
static volatile uint32_t s_falling_edges = 0;

static void IRAM_ATTR trigger_edge_isr(void *argument)
{
    const gpio_num_t gpio = (gpio_num_t) (uintptr_t) argument;
    const bool level = gpio_get_level(gpio) != 0;

    portENTER_CRITICAL_ISR(&s_edge_counter_lock);
    if (level) {
        s_rising_edges++;
    } else {
        s_falling_edges++;
    }
    portEXIT_CRITICAL_ISR(&s_edge_counter_lock);
}

static esp_err_t configure_trigger_input(void)
{
    const gpio_config_t config = {
        .pin_bit_mask = 1ULL << SOUND_TRIGGER_GPIO,
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_ANYEDGE,
    };

    ESP_RETURN_ON_ERROR(gpio_config(&config), TAG, "Failed to configure trigger GPIO");
    ESP_RETURN_ON_ERROR(gpio_install_isr_service(0), TAG, "Failed to install GPIO ISR service");
    ESP_RETURN_ON_ERROR(
        gpio_isr_handler_add(
            (gpio_num_t) SOUND_TRIGGER_GPIO,
            trigger_edge_isr,
            (void *) (uintptr_t) SOUND_TRIGGER_GPIO),
        TAG,
        "Failed to add trigger GPIO ISR");

    return ESP_OK;
}

void app_main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);

    ESP_ERROR_CHECK(configure_trigger_input());

    printf("STATUS:READY GPIO:%d REPORT_INTERVAL_MS:%d\n",
           SOUND_TRIGGER_GPIO,
           SOUND_TRIGGER_REPORT_INTERVAL_MS);
    printf("Connect the sound module DO/OUT pin to GPIO%d. Values are raw electrical levels.\n",
           SOUND_TRIGGER_GPIO);

    const TickType_t report_delay = pdMS_TO_TICKS(SOUND_TRIGGER_REPORT_INTERVAL_MS);
    if (report_delay == 0) {
        ESP_LOGE(TAG, "Report interval must be at least one RTOS tick");
        return;
    }

    TickType_t last_wake_time = xTaskGetTickCount();

    while (true) {
        vTaskDelayUntil(&last_wake_time, report_delay);

        const bool current_level =
            gpio_get_level((gpio_num_t) SOUND_TRIGGER_GPIO) != 0;
        uint32_t rising_edges = 0;
        uint32_t falling_edges = 0;

        portENTER_CRITICAL(&s_edge_counter_lock);
        rising_edges = s_rising_edges;
        falling_edges = s_falling_edges;
        s_rising_edges = 0;
        s_falling_edges = 0;
        portEXIT_CRITICAL(&s_edge_counter_lock);

        const bool detected = !current_level || falling_edges > 0;

        printf("OUTPUT:%s DETECTED:%s PULSES:%" PRIu32
               " RISING_EDGES:%" PRIu32 " FALLING_EDGES:%" PRIu32 "\n",
               current_level ? "true" : "false",
               detected ? "true" : "false",
               falling_edges,
               rising_edges,
               falling_edges);
    }
}
