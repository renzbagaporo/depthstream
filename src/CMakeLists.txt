add_library(dscore STATIC DSCore.cpp)
target_include_directories(dscore PUBLIC "${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}" ".")