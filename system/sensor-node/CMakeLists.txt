cmake_minimum_required(VERSION 3.16.0)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)

if("$ENV{IDF_COMPONENT_MANAGER}" STREQUAL "0")
    file(GLOB managed_component_dirs "${CMAKE_SOURCE_DIR}/managed_components/*")
    list(APPEND EXTRA_COMPONENT_DIRS ${managed_component_dirs})
endif()

project(sensor-node)
