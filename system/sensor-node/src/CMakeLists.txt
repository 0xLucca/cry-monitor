# Select which firmware entrypoint to build.
#
# Supported values:
# - main: default application from src/main.c
# - any prototype folder name under prototypes/, if it contains main.c
#
# Default:
# - main
#
# You can override it by setting the SENSOR_NODE_APP environment variable
# before building, for example:
#   SENSOR_NODE_APP=main pio run
#   SENSOR_NODE_APP=audio-monitor pio run
#   SENSOR_NODE_APP=audio-wifi-capture pio run
#   SENSOR_NODE_APP=wifi-connect-test pio run

if(DEFINED ENV{SENSOR_NODE_APP} AND NOT "$ENV{SENSOR_NODE_APP}" STREQUAL "")
    set(SENSOR_NODE_APP "$ENV{SENSOR_NODE_APP}")
else()
    set(SENSOR_NODE_APP "main")
endif()

file(GLOB_RECURSE common_sources
    ${CMAKE_SOURCE_DIR}/src/modules/*.c
)

if(SENSOR_NODE_APP STREQUAL "main")
    set(app_sources
        ${CMAKE_SOURCE_DIR}/src/main.c
        ${common_sources}
    )
else()
    set(prototype_dir
        ${CMAKE_SOURCE_DIR}/prototypes/${SENSOR_NODE_APP}
    )
    set(prototype_main
        ${prototype_dir}/main.c
    )

    if(EXISTS ${prototype_main})
        file(GLOB prototype_sources
            ${prototype_dir}/*.c
        )
        set(app_sources
            ${prototype_sources}
            ${common_sources}
        )
    else()
        message(FATAL_ERROR "Unsupported SENSOR_NODE_APP value: ${SENSOR_NODE_APP}")
    endif()
endif()

message(STATUS "Building sensor-node app variant: ${SENSOR_NODE_APP}")

idf_component_register(
    SRCS ${app_sources}
    INCLUDE_DIRS "."
    REQUIRES driver esp_wifi esp_event esp_netif nvs_flash lwip led_strip esp_http_server esp-dsp
)
