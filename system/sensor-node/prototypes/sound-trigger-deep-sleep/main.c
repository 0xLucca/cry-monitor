#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "driver/gpio.h"
#include "esp_check.h"
#include "esp_log.h"
#include "esp_sleep.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#ifndef SOUND_TRIGGER_GPIO
#define SOUND_TRIGGER_GPIO 8
#endif

#ifndef SOUND_TRIGGER_QUIET_TIMEOUT_MS
#define SOUND_TRIGGER_QUIET_TIMEOUT_MS 10000
#endif

#ifndef SOUND_TRIGGER_STATUS_INTERVAL_MS
#define SOUND_TRIGGER_STATUS_INTERVAL_MS 1000
#endif

static const char *TAG = "sound_trigger_sleep";
static portMUX_TYPE s_pulse_lock = portMUX_INITIALIZER_UNLOCKED;
static volatile uint32_t s_pending_pulses = 0;
static TaskHandle_t s_main_task = NULL;

static void IRAM_ATTR trigger_falling_edge_isr(void *argument)
{
    (void) argument;

    portENTER_CRITICAL_ISR(&s_pulse_lock);
    s_pending_pulses++;
    portEXIT_CRITICAL_ISR(&s_pulse_lock);

    BaseType_t higher_priority_task_woken = pdFALSE;
    vTaskNotifyGiveFromISR(s_main_task, &higher_priority_task_woken);
    portYIELD_FROM_ISR(higher_priority_task_woken);
}

static esp_err_t configure_active_monitoring(void)
{
    const gpio_config_t config = {
        .pin_bit_mask = 1ULL << SOUND_TRIGGER_GPIO,
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_NEGEDGE,
    };

    ESP_RETURN_ON_ERROR(gpio_config(&config), TAG, "Failed to configure trigger GPIO");
    ESP_RETURN_ON_ERROR(gpio_install_isr_service(0), TAG, "Failed to install GPIO ISR service");
    ESP_RETURN_ON_ERROR(
        gpio_isr_handler_add(
            (gpio_num_t) SOUND_TRIGGER_GPIO,
            trigger_falling_edge_isr,
            NULL),
        TAG,
        "Failed to add trigger GPIO ISR");

    return ESP_OK;
}

static uint32_t take_pending_pulses(void)
{
    uint32_t pulses = 0;

    portENTER_CRITICAL(&s_pulse_lock);
    pulses = s_pending_pulses;
    s_pending_pulses = 0;
    portEXIT_CRITICAL(&s_pulse_lock);

    return pulses;
}

static void print_boot_reason(void)
{
    const uint32_t wake_causes = esp_sleep_get_wakeup_causes();
    const uint32_t ext1_mask = 1UL << ESP_SLEEP_WAKEUP_EXT1;

    if ((wake_causes & ext1_mask) != 0) {
        printf("STATUS:WAKE SOURCE:SOUND_TRIGGER GPIO:%d WAKE_GPIO_MASK:0x%016" PRIx64 "\n",
               SOUND_TRIGGER_GPIO,
               esp_sleep_get_ext1_wakeup_status());
    } else {
        printf("STATUS:BOOT SOURCE:POWER_ON_OR_RESET GPIO:%d WAKE_CAUSES:0x%08" PRIx32 "\n",
               SOUND_TRIGGER_GPIO,
               wake_causes);
    }
}

static bool try_enter_deep_sleep(void)
{
    ESP_ERROR_CHECK(esp_sleep_enable_ext1_wakeup_io(
        1ULL << SOUND_TRIGGER_GPIO,
        ESP_EXT1_WAKEUP_ANY_LOW));

    printf("STATUS:PREPARING_SLEEP REASON:NO_ACTIVITY_FOR_%d_MS WAKE_ON:GPIO%d_LOW\n",
           SOUND_TRIGGER_QUIET_TIMEOUT_MS,
           SOUND_TRIGGER_GPIO);
    fflush(stdout);

    // Give the UART bridge time to transmit, then close the race between the
    // inactivity check and entering deep sleep.
    vTaskDelay(pdMS_TO_TICKS(100));

    const uint32_t pulses = take_pending_pulses();
    const bool output_high =
        gpio_get_level((gpio_num_t) SOUND_TRIGGER_GPIO) != 0;
    if (pulses > 0 || !output_high) {
        printf("STATUS:SLEEP_CANCELLED REASON:NEW_ACTIVITY PULSES:%" PRIu32
               " OUTPUT:%s\n",
               pulses,
               output_high ? "true" : "false");
        return false;
    }

    printf("STATUS:SLEEP REASON:NO_ACTIVITY_FOR_%d_MS WAKE_ON:GPIO%d_LOW\n",
           SOUND_TRIGGER_QUIET_TIMEOUT_MS,
           SOUND_TRIGGER_GPIO);
    fflush(stdout);
    vTaskDelay(pdMS_TO_TICKS(20));
    esp_deep_sleep_start();

    return true;
}

void app_main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    s_main_task = xTaskGetCurrentTaskHandle();

    ESP_ERROR_CHECK(configure_active_monitoring());
    print_boot_reason();
    printf("STATUS:AWAKE QUIET_TIMEOUT_MS:%d GPIO:%d ACTIVE_LEVEL:LOW\n",
           SOUND_TRIGGER_QUIET_TIMEOUT_MS,
           SOUND_TRIGGER_GPIO);

    const TickType_t quiet_timeout = pdMS_TO_TICKS(SOUND_TRIGGER_QUIET_TIMEOUT_MS);
    const TickType_t status_interval = pdMS_TO_TICKS(SOUND_TRIGGER_STATUS_INTERVAL_MS);
    TickType_t last_activity_tick = xTaskGetTickCount();
    TickType_t last_status_tick = last_activity_tick;

    while (true) {
        (void) ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(100));

        const TickType_t now = xTaskGetTickCount();
        const bool output_high =
            gpio_get_level((gpio_num_t) SOUND_TRIGGER_GPIO) != 0;
        const uint32_t pulses = take_pending_pulses();

        if (pulses > 0 || !output_high) {
            last_activity_tick = now;
        }

        if (pulses > 0) {
            printf("STATUS:ACTIVITY DETECTED:true PULSES:%" PRIu32
                   " OUTPUT:%s TIMER_EXTENDED_MS:%d\n",
                   pulses,
                   output_high ? "true" : "false",
                   SOUND_TRIGGER_QUIET_TIMEOUT_MS);
        }

        const TickType_t quiet_ticks = now - last_activity_tick;
        if ((now - last_status_tick) >= status_interval) {
            const uint32_t quiet_ms = quiet_ticks * portTICK_PERIOD_MS;
            const uint32_t sleep_in_ms = quiet_ticks >= quiet_timeout
                ? 0
                : (quiet_timeout - quiet_ticks) * portTICK_PERIOD_MS;

            printf("STATUS:AWAKE OUTPUT:%s QUIET_MS:%" PRIu32 " SLEEP_IN_MS:%" PRIu32 "\n",
                   output_high ? "true" : "false",
                   quiet_ms,
                   sleep_in_ms);
            last_status_tick = now;
        }

        if (output_high && quiet_ticks >= quiet_timeout) {
            if (!try_enter_deep_sleep()) {
                last_activity_tick = xTaskGetTickCount();
                last_status_tick = last_activity_tick;
            }
        }
    }
}
