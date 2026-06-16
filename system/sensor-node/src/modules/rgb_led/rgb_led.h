#ifndef SENSOR_NODE_RGB_LED_H
#define SENSOR_NODE_RGB_LED_H

#include <stdbool.h>
#include <stdint.h>

void rgb_led_init(int gpio_num, uint32_t led_count);
void rgb_led_set_pixel(uint32_t index, uint8_t red, uint8_t green, uint8_t blue);
void rgb_led_clear(void);
bool rgb_led_is_ready(void);

#endif  /* SENSOR_NODE_RGB_LED_H */
