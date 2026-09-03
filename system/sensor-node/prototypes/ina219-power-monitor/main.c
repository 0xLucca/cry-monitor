#include <ctype.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "driver/i2c_master.h"
#include "esp_check.h"
#include "esp_err.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#ifndef POWER_MONITOR_I2C_PORT
#define POWER_MONITOR_I2C_PORT I2C_NUM_0
#endif

#ifndef POWER_MONITOR_I2C_SDA_GPIO
#define POWER_MONITOR_I2C_SDA_GPIO 21
#endif

#ifndef POWER_MONITOR_I2C_SCL_GPIO
#define POWER_MONITOR_I2C_SCL_GPIO 22
#endif

#ifndef POWER_MONITOR_INA219_ADDRESS
#define POWER_MONITOR_INA219_ADDRESS 0x40
#endif

#ifndef POWER_MONITOR_SAMPLE_INTERVAL_MS
#define POWER_MONITOR_SAMPLE_INTERVAL_MS 20
#endif

#ifndef POWER_MONITOR_SHUNT_OHMS
#define POWER_MONITOR_SHUNT_OHMS 0.1
#endif

#ifndef POWER_MONITOR_CURRENT_LSB_A
#define POWER_MONITOR_CURRENT_LSB_A 0.0001
#endif

#if POWER_MONITOR_SAMPLE_INTERVAL_MS < 2
#error "POWER_MONITOR_SAMPLE_INTERVAL_MS must be at least 2 ms"
#endif

#define POWER_MONITOR_PROTOCOL_VERSION 1
#define POWER_MONITOR_RUN_ID_LENGTH 32
#define POWER_MONITOR_HASH_LENGTH 64
#define POWER_MONITOR_I2C_TIMEOUT_MS 100

#define INA219_REG_CONFIG 0x00
#define INA219_REG_SHUNT_VOLTAGE 0x01
#define INA219_REG_BUS_VOLTAGE 0x02
#define INA219_REG_POWER 0x03
#define INA219_REG_CURRENT 0x04
#define INA219_REG_CALIBRATION 0x05

// 32 V bus range, +/-320 mV shunt range, 12-bit bus and shunt ADC, continuous
// shunt-plus-bus conversion. The default 0.1-ohm breakout and 100-uA current
// LSB produce calibration register 4096 and a 2-mW power LSB.
#define INA219_CONFIG_32V_320MV_12BIT_CONTINUOUS 0x399F

typedef struct {
    float bus_mv;
    float shunt_uv;
    float current_ma;
    float power_mw;
    float supply_mv;
    bool conversion_ready;
    bool overflow;
} ina219_sample_t;

typedef struct {
    bool active;
    char run_id[POWER_MONITOR_RUN_ID_LENGTH + 1];
    char scenario_sha256[POWER_MONITOR_HASH_LENGTH + 1];
    int64_t start_us;
    int64_t last_sample_us;
    float last_current_ma;
    float last_power_mw;
    uint64_t sample_count;
    uint32_t error_count;
    double charge_mc;
    double energy_mj;
} measurement_state_t;

static const char *TAG = "ina219_power_monitor";
static measurement_state_t s_measurement = {};
static portMUX_TYPE s_measurement_mux = portMUX_INITIALIZER_UNLOCKED;
static i2c_master_bus_handle_t s_i2c_bus = NULL;
static i2c_master_dev_handle_t s_ina219 = NULL;
static uint16_t s_calibration_value = 0;

static esp_err_t ina219_write_register(uint8_t register_address, uint16_t value)
{
    const uint8_t payload[] = {
        register_address,
        (uint8_t) (value >> 8),
        (uint8_t) (value & 0xFF),
    };
    return i2c_master_transmit(
        s_ina219,
        payload,
        sizeof(payload),
        POWER_MONITOR_I2C_TIMEOUT_MS);
}

static esp_err_t ina219_read_register(uint8_t register_address, uint16_t *value)
{
    uint8_t payload[2] = {};
    ESP_RETURN_ON_FALSE(value != NULL, ESP_ERR_INVALID_ARG, TAG, "Missing output pointer");
    ESP_RETURN_ON_ERROR(
        i2c_master_transmit_receive(
            s_ina219,
            &register_address,
            sizeof(register_address),
            payload,
            sizeof(payload),
            POWER_MONITOR_I2C_TIMEOUT_MS),
        TAG,
        "INA219 register read failed");
    *value = ((uint16_t) payload[0] << 8) | payload[1];
    return ESP_OK;
}

static esp_err_t ina219_initialize(void)
{
    const i2c_master_bus_config_t bus_config = {
        .i2c_port = POWER_MONITOR_I2C_PORT,
        .sda_io_num = POWER_MONITOR_I2C_SDA_GPIO,
        .scl_io_num = POWER_MONITOR_I2C_SCL_GPIO,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,
    };
    const i2c_device_config_t device_config = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = POWER_MONITOR_INA219_ADDRESS,
        .scl_speed_hz = 100000,
    };

    ESP_RETURN_ON_ERROR(
        i2c_new_master_bus(&bus_config, &s_i2c_bus),
        TAG,
        "Failed to create I2C bus");
    ESP_RETURN_ON_ERROR(
        i2c_master_bus_add_device(s_i2c_bus, &device_config, &s_ina219),
        TAG,
        "Failed to add INA219 to I2C bus");

    const double calibration =
        0.04096 / (POWER_MONITOR_CURRENT_LSB_A * POWER_MONITOR_SHUNT_OHMS);
    ESP_RETURN_ON_FALSE(
        calibration >= 1.0 && calibration <= 65535.0,
        ESP_ERR_INVALID_ARG,
        TAG,
        "INA219 calibration is outside the 16-bit range");
    s_calibration_value = (uint16_t) (calibration + 0.5);
    ESP_RETURN_ON_ERROR(
        ina219_write_register(INA219_REG_CALIBRATION, s_calibration_value),
        TAG,
        "Failed to calibrate INA219");
    ESP_RETURN_ON_ERROR(
        ina219_write_register(
            INA219_REG_CONFIG,
            INA219_CONFIG_32V_320MV_12BIT_CONTINUOUS),
        TAG,
        "Failed to configure INA219");
    vTaskDelay(pdMS_TO_TICKS(5));
    return ESP_OK;
}

static esp_err_t ina219_read_sample(ina219_sample_t *sample)
{
    uint16_t raw_shunt = 0;
    uint16_t raw_bus = 0;
    uint16_t raw_current = 0;
    uint16_t raw_power = 0;

    ESP_RETURN_ON_FALSE(sample != NULL, ESP_ERR_INVALID_ARG, TAG, "Missing sample pointer");
    // Rewriting calibration makes current and power readings recover
    // deterministically if the INA219 has reset since the previous sample.
    ESP_RETURN_ON_ERROR(
        ina219_write_register(INA219_REG_CALIBRATION, s_calibration_value),
        TAG,
        "Failed to restore INA219 calibration");
    ESP_RETURN_ON_ERROR(
        ina219_read_register(INA219_REG_SHUNT_VOLTAGE, &raw_shunt),
        TAG,
        "Failed to read shunt voltage");
    ESP_RETURN_ON_ERROR(
        ina219_read_register(INA219_REG_BUS_VOLTAGE, &raw_bus),
        TAG,
        "Failed to read bus voltage");
    ESP_RETURN_ON_ERROR(
        ina219_read_register(INA219_REG_CURRENT, &raw_current),
        TAG,
        "Failed to read current");
    ESP_RETURN_ON_ERROR(
        ina219_read_register(INA219_REG_POWER, &raw_power),
        TAG,
        "Failed to read power");

    sample->shunt_uv = (float) (int16_t) raw_shunt * 10.0f;
    sample->bus_mv = (float) (raw_bus >> 3) * 4.0f;
    sample->current_ma =
        (float) (int16_t) raw_current * POWER_MONITOR_CURRENT_LSB_A * 1000.0f;
    sample->power_mw =
        (float) raw_power * POWER_MONITOR_CURRENT_LSB_A * 20.0f * 1000.0f;
    // INA219 bus voltage is measured on VIN-. Adding the shunt drop gives
    // the source voltage on VIN+.
    sample->supply_mv = sample->bus_mv + sample->shunt_uv / 1000.0f;
    sample->conversion_ready = (raw_bus & 0x0002) != 0;
    sample->overflow = (raw_bus & 0x0001) != 0;
    return ESP_OK;
}

static bool token_is_safe(const char *value, size_t maximum_length)
{
    if (value == NULL) {
        return false;
    }
    const size_t length = strlen(value);
    if (length == 0 || length > maximum_length) {
        return false;
    }
    for (size_t index = 0; index < length; ++index) {
        const unsigned char character = (unsigned char) value[index];
        if (!isalnum(character) && character != '-' && character != '_' &&
            character != '.') {
            return false;
        }
    }
    return true;
}

static bool token_is_sha256(const char *value)
{
    if (value == NULL || strlen(value) != POWER_MONITOR_HASH_LENGTH) {
        return false;
    }
    for (size_t index = 0; index < POWER_MONITOR_HASH_LENGTH; ++index) {
        if (!isxdigit((unsigned char) value[index])) {
            return false;
        }
    }
    return true;
}

static void start_measurement(const char *run_id, const char *scenario_sha256)
{
    if (!token_is_safe(run_id, POWER_MONITOR_RUN_ID_LENGTH) ||
        !token_is_sha256(scenario_sha256)) {
        printf("PMON,ERROR,START,INVALID_ARGUMENTS\n");
        return;
    }

    const int64_t now_us = esp_timer_get_time();
    portENTER_CRITICAL(&s_measurement_mux);
    memset(&s_measurement, 0, sizeof(s_measurement));
    s_measurement.active = true;
    snprintf(s_measurement.run_id, sizeof(s_measurement.run_id), "%s", run_id);
    snprintf(
        s_measurement.scenario_sha256,
        sizeof(s_measurement.scenario_sha256),
        "%s",
        scenario_sha256);
    s_measurement.start_us = now_us;
    s_measurement.last_sample_us = now_us;
    portEXIT_CRITICAL(&s_measurement_mux);

    printf(
        "PMON,ACK,START,%s,%s,%" PRId64 "\n",
        run_id,
        scenario_sha256,
        now_us);
}

static void stop_measurement(const char *run_id)
{
    const int64_t now_us = esp_timer_get_time();
    measurement_state_t snapshot = {};

    portENTER_CRITICAL(&s_measurement_mux);
    if (!s_measurement.active) {
        portEXIT_CRITICAL(&s_measurement_mux);
        printf("PMON,ERROR,STOP,NOT_ACTIVE\n");
        return;
    }
    if (run_id != NULL && run_id[0] != '\0' && strcmp(run_id, s_measurement.run_id) != 0) {
        portEXIT_CRITICAL(&s_measurement_mux);
        printf("PMON,ERROR,STOP,RUN_ID_MISMATCH\n");
        return;
    }
    s_measurement.active = false;
    snapshot = s_measurement;
    portEXIT_CRITICAL(&s_measurement_mux);

    printf(
        "PMON,ACK,STOP,%s,%" PRId64 ",%" PRIu64 ",%.6f,%.6f,%" PRIu32 "\n",
        snapshot.run_id,
        now_us - snapshot.start_us,
        snapshot.sample_count,
        snapshot.charge_mc,
        snapshot.energy_mj,
        snapshot.error_count);
}

static void print_status(void)
{
    measurement_state_t snapshot = {};
    portENTER_CRITICAL(&s_measurement_mux);
    snapshot = s_measurement;
    portEXIT_CRITICAL(&s_measurement_mux);
    printf(
        "PMON,STATUS,%s,%s,%" PRIu64 ",%" PRIu32 "\n",
        snapshot.active ? "ACTIVE" : "IDLE",
        snapshot.active ? snapshot.run_id : "-",
        snapshot.sample_count,
        snapshot.error_count);
}

static void mark_measurement(uint32_t event_index, const char *label)
{
    const int64_t now_us = esp_timer_get_time();
    int64_t elapsed_us = 0;
    char run_id[POWER_MONITOR_RUN_ID_LENGTH + 1] = {};

    if (!token_is_safe(label, 16)) {
        printf("PMON,ERROR,MARK,INVALID_LABEL\n");
        return;
    }
    portENTER_CRITICAL(&s_measurement_mux);
    if (!s_measurement.active) {
        portEXIT_CRITICAL(&s_measurement_mux);
        printf("PMON,ERROR,MARK,NOT_ACTIVE\n");
        return;
    }
    elapsed_us = now_us - s_measurement.start_us;
    snprintf(run_id, sizeof(run_id), "%s", s_measurement.run_id);
    portEXIT_CRITICAL(&s_measurement_mux);
    printf(
        "PMON,MARK,%s,%" PRIu32 ",%s,%" PRId64 "\n",
        run_id,
        event_index,
        label,
        elapsed_us);
}

static void handle_command(char *line)
{
    line[strcspn(line, "\r\n")] = '\0';
    if (strcmp(line, "PING") == 0) {
        printf("PMON,ACK,PING,%d\n", POWER_MONITOR_PROTOCOL_VERSION);
        return;
    }
    if (strcmp(line, "STATUS") == 0) {
        print_status();
        return;
    }

    char run_id[POWER_MONITOR_RUN_ID_LENGTH + 1] = {};
    char scenario_sha256[POWER_MONITOR_HASH_LENGTH + 1] = {};
    if (sscanf(
            line,
            "START %32s %64s",
            run_id,
            scenario_sha256) == 2) {
        start_measurement(run_id, scenario_sha256);
        return;
    }
    if (sscanf(line, "STOP %32s", run_id) == 1) {
        stop_measurement(run_id);
        return;
    }

    uint32_t event_index = 0;
    char label[17] = {};
    if (sscanf(line, "MARK %" SCNu32 " %16s", &event_index, label) == 2) {
        mark_measurement(event_index, label);
        return;
    }
    printf("PMON,ERROR,COMMAND,UNKNOWN\n");
}

static void serial_command_task(void *argument)
{
    (void) argument;
    char line[128] = {};
    setvbuf(stdin, NULL, _IONBF, 0);
    while (true) {
        if (fgets(line, sizeof(line), stdin) == NULL) {
            clearerr(stdin);
            vTaskDelay(pdMS_TO_TICKS(20));
            continue;
        }
        handle_command(line);
    }
}

static void sample_task(void *argument)
{
    (void) argument;
    const TickType_t interval = pdMS_TO_TICKS(POWER_MONITOR_SAMPLE_INTERVAL_MS);
    TickType_t last_wake = xTaskGetTickCount();

    while (true) {
        vTaskDelayUntil(&last_wake, interval);
        ina219_sample_t sample = {};
        const esp_err_t result = ina219_read_sample(&sample);
        const int64_t now_us = esp_timer_get_time();
        if (result != ESP_OK) {
            bool active = false;
            portENTER_CRITICAL(&s_measurement_mux);
            active = s_measurement.active;
            if (active) {
                s_measurement.error_count += 1;
            }
            portEXIT_CRITICAL(&s_measurement_mux);
            if (active) {
                printf("PMON,ERROR,SAMPLE,%s\n", esp_err_to_name(result));
            }
            continue;
        }

        bool active = false;
        char run_id[POWER_MONITOR_RUN_ID_LENGTH + 1] = {};
        uint64_t sequence = 0;
        int64_t elapsed_us = 0;
        double charge_mc = 0.0;
        double energy_mj = 0.0;

        portENTER_CRITICAL(&s_measurement_mux);
        active = s_measurement.active;
        if (active) {
            const int64_t delta_us = now_us - s_measurement.last_sample_us;
            const double delta_seconds = (double) delta_us / 1000000.0;
            s_measurement.charge_mc +=
                0.5 * (s_measurement.last_current_ma + sample.current_ma) * delta_seconds;
            s_measurement.energy_mj +=
                0.5 * (s_measurement.last_power_mw + sample.power_mw) * delta_seconds;
            s_measurement.last_current_ma = sample.current_ma;
            s_measurement.last_power_mw = sample.power_mw;
            s_measurement.last_sample_us = now_us;
            s_measurement.sample_count += 1;
            sequence = s_measurement.sample_count;
            elapsed_us = now_us - s_measurement.start_us;
            charge_mc = s_measurement.charge_mc;
            energy_mj = s_measurement.energy_mj;
            snprintf(run_id, sizeof(run_id), "%s", s_measurement.run_id);
        }
        portEXIT_CRITICAL(&s_measurement_mux);

        if (active) {
            printf(
                "PMON,S,%s,%" PRIu64 ",%" PRId64
                ",%.3f,%.3f,%.3f,%.3f,%.3f,%.6f,%.6f,%d,%d\n",
                run_id,
                sequence,
                elapsed_us,
                sample.bus_mv,
                sample.shunt_uv,
                sample.current_ma,
                sample.power_mw,
                sample.supply_mv,
                charge_mc,
                energy_mj,
                sample.conversion_ready ? 1 : 0,
                sample.overflow ? 1 : 0);
        }
    }
}

void app_main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    ESP_ERROR_CHECK(ina219_initialize());

    ina219_sample_t initial_sample = {};
    ESP_ERROR_CHECK(ina219_read_sample(&initial_sample));
    printf(
        "PMON,READY,%d,%d,%d,%d,0x%02X,%.6f,%.6f\n",
        POWER_MONITOR_PROTOCOL_VERSION,
        1000 / POWER_MONITOR_SAMPLE_INTERVAL_MS,
        POWER_MONITOR_I2C_SDA_GPIO,
        POWER_MONITOR_I2C_SCL_GPIO,
        POWER_MONITOR_INA219_ADDRESS,
        (double) POWER_MONITOR_SHUNT_OHMS,
        (double) POWER_MONITOR_CURRENT_LSB_A);
    printf(
        "PMON,BASELINE,%.3f,%.3f,%.3f,%.3f,%.3f,%d\n",
        initial_sample.bus_mv,
        initial_sample.shunt_uv,
        initial_sample.current_ma,
        initial_sample.power_mw,
        initial_sample.supply_mv,
        initial_sample.overflow ? 1 : 0);

    if (xTaskCreate(serial_command_task, "serial_commands", 4096, NULL, 4, NULL) != pdPASS) {
        ESP_LOGE(TAG, "Failed to start serial command task");
        return;
    }
    if (xTaskCreate(sample_task, "ina219_samples", 4096, NULL, 5, NULL) != pdPASS) {
        ESP_LOGE(TAG, "Failed to start INA219 sample task");
        return;
    }
}
