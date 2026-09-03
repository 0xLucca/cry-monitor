cmake_minimum_required(VERSION 3.16.0)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)

if("$ENV{IDF_COMPONENT_MANAGER}" STREQUAL "0")
    file(GLOB managed_component_dirs "${CMAKE_SOURCE_DIR}/managed_components/*")
    list(APPEND EXTRA_COMPONENT_DIRS ${managed_component_dirs})
endif()

if(IDF_TARGET STREQUAL "esp32")
    idf_build_set_property(DEPENDENCIES_LOCK "dependencies.esp32.lock")
endif()

project(sensor-node)
