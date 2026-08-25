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

if(SENSOR_NODE_APP STREQUAL "main")
    set(app_sources
        ${CMAKE_SOURCE_DIR}/src/main.c
        ${common_sources}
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
            # Keep this prototype self-contained to avoid mixed C/C++ warning flags.
        elseif(SENSOR_NODE_APP STREQUAL "audio-ml-v3-low-power-trigger-wifi")
            # Reuse the validated v3 frontend, model runner, and I2S capture
            # implementation while providing a separate low-power entrypoint.
            list(APPEND app_sources
                ${CMAKE_SOURCE_DIR}/prototypes/audio-ml-v3-live-trigger-wifi/audio_capture.cpp
                ${CMAKE_SOURCE_DIR}/prototypes/audio-ml-v3-live-trigger-wifi/feature_quantizer.cpp
                ${CMAKE_SOURCE_DIR}/prototypes/audio-ml-v3-live-trigger-wifi/model_runner.cpp
                ${CMAKE_SOURCE_DIR}/prototypes/audio-ml-v3-live-trigger-wifi/reference_depthwise_conv.cpp
            )
        elseif(SENSOR_NODE_APP STREQUAL "audio-dsp-cascade-trigger-wifi")
            # Keep this prototype self-contained to avoid mixed C/C++ warning flags.
        else()
            list(APPEND app_sources ${common_sources})
        endif()
    else()
        message(FATAL_ERROR "Unsupported SENSOR_NODE_APP value: ${SENSOR_NODE_APP}")
    endif()
endif()

message(STATUS "Building sensor-node app variant: ${SENSOR_NODE_APP}")

idf_component_register(
    SRCS ${app_sources}
    INCLUDE_DIRS "."
    REQUIRES driver esp_wifi esp_event esp_netif nvs_flash lwip led_strip esp_http_server esp-dsp esp-tflite-micro
)

target_compile_options(${COMPONENT_LIB} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wno-error>
)
