cmake_minimum_required(VERSION 3.22.1)
project("executorch_engine" CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Definitions for ExecuTorch backend flags
add_definitions(-DEXECUTORCH_BUILD_VULKAN=ON)
add_definitions(-DEXECUTORCH_BUILD_XNNPACK=ON)

# Find Android system libraries
find_library(log-lib log)
find_library(android-lib android)

add_library(
    executorch_jni
    SHARED
    executorch_jni.cpp
)

target_include_directories(
    executorch_jni
    PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(
    executorch_jni
    ${log-lib}
    ${android-lib}
)
