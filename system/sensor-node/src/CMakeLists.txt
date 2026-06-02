# Select which firmware entrypoint to build.
#
# Supported values:
# - blink: simple GPIO 2 LED blink from src/main.c
# - audio-monitor: prototype microphone monitor from prototypes/audio-monitor/main.c
# - audio-wifi-capture: prototype PCM capture and Wi-Fi upload from prototypes/audio-wifi-capture/main.c
# - wifi-connect-test: prototype Wi-Fi connectivity test from prototypes/wifi-connect-test/main.c
#
# Default:
# - blink
#
# You can override it by setting the SENSOR_NODE_APP environment variable
# before building, for example:
#   SENSOR_NODE_APP=audio-monitor pio run
#   SENSOR_NODE_APP=audio-wifi-capture pio run
#   SENSOR_NODE_APP=wifi-connect-test pio run
#   SENSOR_NODE_APP=blink pio run

if(DEFINED ENV{SENSOR_NODE_APP} AND NOT "$ENV{SENSOR_NODE_APP}" STREQUAL "")
    set(SENSOR_NODE_APP "$ENV{SENSOR_NODE_APP}")
else()
    set(SENSOR_NODE_APP "blink")
endif()

if(SENSOR_NODE_APP STREQUAL "blink")
    set(app_sources
        ${CMAKE_SOURCE_DIR}/src/main.c
    )
elseif(SENSOR_NODE_APP STREQUAL "audio-monitor")
    set(app_sources
        ${CMAKE_SOURCE_DIR}/prototypes/audio-monitor/main.c
    )
elseif(SENSOR_NODE_APP STREQUAL "audio-wifi-capture")
    set(app_sources
        ${CMAKE_SOURCE_DIR}/prototypes/audio-wifi-capture/main.c
    )
elseif(SENSOR_NODE_APP STREQUAL "wifi-connect-test")
    set(app_sources
        ${CMAKE_SOURCE_DIR}/prototypes/wifi-connect-test/main.c
    )
else()
    message(FATAL_ERROR "Unsupported SENSOR_NODE_APP value: ${SENSOR_NODE_APP}")
endif()

message(STATUS "Building sensor-node app variant: ${SENSOR_NODE_APP}")

idf_component_register(
    SRCS ${app_sources}
    REQUIRES driver esp_wifi esp_event esp_netif nvs_flash lwip
)
