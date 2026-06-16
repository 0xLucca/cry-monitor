#ifndef SENSOR_NODE_COLOR_SEQUENCE_H
#define SENSOR_NODE_COLOR_SEQUENCE_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t red;
    uint8_t green;
    uint8_t blue;
    const char *name;
} rgb_color_t;

size_t color_sequence_length(void);
const rgb_color_t *color_sequence_get(size_t index);

#endif  /* SENSOR_NODE_COLOR_SEQUENCE_H */
