# Select which firmware entrypoint to build.
#
# Supported values:
# - main: default application from src/main.c
# - any prototype folder name under prototypes/, if it contains main.c or main.cpp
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

set(secure_connectivity_sources
    ${CMAKE_SOURCE_DIR}/src/modules/provisioning_dns/provisioning_dns.c
    ${CMAKE_SOURCE_DIR}/src/modules/provisioning_http/provisioning_http.c
    ${CMAKE_SOURCE_DIR}/src/modules/provisioning_reset_button/provisioning_reset_button.c
    ${CMAKE_SOURCE_DIR}/src/modules/receiver_connection/receiver_connection.c
    ${CMAKE_SOURCE_DIR}/src/modules/receiver_credentials/receiver_credentials.c
    ${CMAKE_SOURCE_DIR}/src/modules/rgb_led/rgb_led.c
    ${CMAKE_SOURCE_DIR}/src/modules/serial_control/serial_control.c
    ${CMAKE_SOURCE_DIR}/src/modules/wifi_credentials/wifi_credentials.c
    ${CMAKE_SOURCE_DIR}/src/modules/wifi_provisioning/wifi_provisioning.c
    ${CMAKE_SOURCE_DIR}/src/modules/wifi_station/wifi_station.c
)

if(SENSOR_NODE_APP STREQUAL "main")
    set(main_common_sources ${common_sources})
    list(REMOVE_ITEM main_common_sources
        ${CMAKE_SOURCE_DIR}/src/modules/audio_capture/audio_capture.c
    )
    set(app_sources
        ${CMAKE_SOURCE_DIR}/src/main.cpp
        ${main_common_sources}
        ${CMAKE_SOURCE_DIR}/prototypes/audio-ml-v3-live-trigger-wifi/audio_capture.cpp
        ${CMAKE_SOURCE_DIR}/prototypes/audio-ml-v3-live-trigger-wifi/feature_quantizer.cpp
        ${CMAKE_SOURCE_DIR}/prototypes/audio-ml-v3-live-trigger-wifi/model_runner.cpp
        ${CMAKE_SOURCE_DIR}/prototypes/audio-ml-v3-live-trigger-wifi/reference_depthwise_conv.cpp
    )
else()
    set(prototype_dir
        ${CMAKE_SOURCE_DIR}/prototypes/${SENSOR_NODE_APP}
    )
    set(prototype_main_c
        ${prototype_dir}/main.c
    )
    set(prototype_main_cpp
        ${prototype_dir}/main.cpp
    )

    if(EXISTS "${prototype_main_c}" OR EXISTS "${prototype_main_cpp}")
        file(GLOB prototype_sources
            ${prototype_dir}/*.c
            ${prototype_dir}/*.cpp
        )
        set(app_sources ${prototype_sources})

        if(SENSOR_NODE_APP STREQUAL "audio-ml-inference-serial")
            # Keep this inference-only prototype self-contained to avoid mixed C/C++ warnings
            # and unnecessary component pulls.
        elseif(SENSOR_NODE_APP STREQUAL "audio-ml-v3-inference-serial")
            # Keep this v3 inference diagnostic self-contained.
        elseif(SENSOR_NODE_APP STREQUAL "audio-filter-experiment")
            # Keep this experiment self-contained to avoid mixed C/C++ warning flags.
        elseif(SENSOR_NODE_APP STREQUAL "audio-ml-live-trigger-wifi")
            # Keep this prototype self-contained to avoid mixed C/C++ warning flags.
        elseif(SENSOR_NODE_APP STREQUAL "audio-ml-v3-live-trigger-wifi")
            # Keep ML/DSP code self-contained while sharing the production
            # provisioning, discovery, and TLS-PSK transport modules.
            list(APPEND app_sources ${secure_connectivity_sources})
        elseif(SENSOR_NODE_APP STREQUAL "audio-ml-v3-low-power-trigger-wifi")
            # Reuse the validated v3 frontend, model runner, and I2S capture
            # implementation while providing a separate low-power entrypoint.
            # Use the same secure transport as the production firmware so the
            # power comparison changes only the energy policy.
            list(APPEND app_sources
                ${CMAKE_SOURCE_DIR}/prototypes/audio-ml-v3-live-trigger-wifi/audio_capture.cpp
                ${CMAKE_SOURCE_DIR}/prototypes/audio-ml-v3-live-trigger-wifi/feature_quantizer.cpp
                ${CMAKE_SOURCE_DIR}/prototypes/audio-ml-v3-live-trigger-wifi/model_runner.cpp
                ${CMAKE_SOURCE_DIR}/prototypes/audio-ml-v3-live-trigger-wifi/reference_depthwise_conv.cpp
                ${secure_connectivity_sources}
            )
        elseif(SENSOR_NODE_APP STREQUAL "ina219-power-monitor")
            # Keep the WROOM32 current monitor independent from the sensor-node
            # audio, networking, and ML components.
        elseif(SENSOR_NODE_APP STREQUAL "audio-dsp-cascade-trigger-wifi")
            # Keep this prototype self-contained to avoid mixed C/C++ warning flags.
        elseif(SENSOR_NODE_APP STREQUAL "secure-connectivity-test")
            # Keep the connectivity validation image free of audio and ML code.
            list(APPEND app_sources ${secure_connectivity_sources})
        else()
            list(APPEND app_sources ${common_sources})
        endif()
    else()
        message(FATAL_ERROR "Unsupported SENSOR_NODE_APP value: ${SENSOR_NODE_APP}")
    endif()
endif()

message(STATUS "Building sensor-node app variant: ${SENSOR_NODE_APP}")

if(SENSOR_NODE_APP STREQUAL "ina219-power-monitor")
    set(component_requires driver esp_timer)
else()
    set(component_requires
        driver esp_wifi esp_event esp_netif nvs_flash lwip led_strip esp_http_server mdns esp-tls mbedtls
    )
    if(NOT SENSOR_NODE_APP STREQUAL "secure-connectivity-test")
        list(APPEND component_requires esp-dsp esp-tflite-micro)
    endif()
endif()

idf_component_register(
    SRCS ${app_sources}
    INCLUDE_DIRS "." "${CMAKE_SOURCE_DIR}/prototypes/audio-ml-v3-live-trigger-wifi"
    REQUIRES ${component_requires}
)

if(SENSOR_NODE_APP STREQUAL "audio-ml-v3-live-trigger-wifi" OR
   SENSOR_NODE_APP STREQUAL "audio-ml-v3-low-power-trigger-wifi")
    target_compile_definitions(${COMPONENT_LIB} PRIVATE
        SENSOR_NODE_SECURE_CONNECTIVITY=1
    )
endif()

target_compile_options(${COMPONENT_LIB} PRIVATE
    $<$<COMPILE_LANGUAGE:C>:-Wno-error>
    $<$<COMPILE_LANGUAGE:CXX>:-Wno-error>
)

if(SENSOR_NODE_APP STREQUAL "security-setup-test")
    target_link_options(${COMPONENT_LIB} INTERFACE
        "LINKER:--wrap=wifi_credentials_load"
        "LINKER:--wrap=wifi_credentials_save"
        "LINKER:--wrap=receiver_credentials_save"
    )
endif()
