#pragma once

#include "driver/gpio.h"
/*
 * ESP32-S3 board-level pin defaults.
 *
 * Override any of these with PlatformIO build flags if the physical wiring
 * on your board differs from the defaults below.
 */

#ifndef SENSOR_NODE_I2S_BCLK_GPIO
#define SENSOR_NODE_I2S_BCLK_GPIO 4
#endif

#ifndef SENSOR_NODE_I2S_WS_GPIO
#define SENSOR_NODE_I2S_WS_GPIO 5
#endif

#ifndef SENSOR_NODE_I2S_DATA_IN_GPIO
#define SENSOR_NODE_I2S_DATA_IN_GPIO 6
#endif

static inline gpio_num_t sensor_node_i2s_bclk_gpio(void)
{
    return (gpio_num_t) SENSOR_NODE_I2S_BCLK_GPIO;
}

static inline gpio_num_t sensor_node_i2s_ws_gpio(void)
{
    return (gpio_num_t) SENSOR_NODE_I2S_WS_GPIO;
}

static inline gpio_num_t sensor_node_i2s_data_in_gpio(void)
{
    return (gpio_num_t) SENSOR_NODE_I2S_DATA_IN_GPIO;
}
