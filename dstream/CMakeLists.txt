cmake_minimum_required(VERSION 3.16)
project(depthstream C CXX CUDA)

set(BUILD_SHARED_LIBS OFF)
set(BUILD_opencv_apps OFF)
set(BUILD_PERF_TESTS OFF)
set(BUILD_TESTS OFF)
add_subdirectory("../thirdparty/opencv" opencv)

# add_subdirectory(dscore)

add_executable(demo main.cu)