#include "modules/color_sequence/color_sequence.h"

static const rgb_color_t COLOR_SEQUENCE[] = {
    {.red = 32, .green = 0, .blue = 0, .name = "red"},
    {.red = 0, .green = 32, .blue = 0, .name = "green"},
    {.red = 0, .green = 0, .blue = 32, .name = "blue"},
    {.red = 32, .green = 32, .blue = 0, .name = "yellow"},
    {.red = 0, .green = 32, .blue = 32, .name = "cyan"},
    {.red = 32, .green = 0, .blue = 32, .name = "magenta"},
    {.red = 32, .green = 32, .blue = 32, .name = "white"},
};

size_t color_sequence_length(void)
{
    return sizeof(COLOR_SEQUENCE) / sizeof(COLOR_SEQUENCE[0]);
}

const rgb_color_t *color_sequence_get(size_t index)
{
    if (index >= color_sequence_length()) {
        return NULL;
    }

    return &COLOR_SEQUENCE[index];
}
