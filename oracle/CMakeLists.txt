cmake_minimum_required(VERSION 3.16)
project(bcv_oracle CXX)

# Reproducible CMake build against pinned native OpenCV build tree (build.py is the default
# path to avoid touching OpenCV's own build system).
set(OPENCV_SRC "/home/zy/bloodcv-upstream/opencv" CACHE PATH "Pinned OpenCV source")
set(OPENCV_BUILD "/home/zy/bloodcv-upstream/opencv-build" CACHE PATH "Pinned OpenCV build dir")

file(GLOB OCV_MODULE_INCLUDES LIST_DIRECTORIES true "${OPENCV_SRC}/modules/*/include")
include_directories(${OCV_MODULE_INCLUDES} "${OPENCV_BUILD}")

file(GLOB OPS_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/ops_*.cpp")
add_executable(bcv_oracle main.cpp protocol.cpp ${OPS_SOURCES})
target_compile_features(bcv_oracle PRIVATE cxx_std_17)
target_compile_options(bcv_oracle PRIVATE -O3 -DNDEBUG)
target_link_directories(bcv_oracle PRIVATE "${OPENCV_BUILD}/lib")
target_link_libraries(bcv_oracle PRIVATE opencv_core opencv_imgproc pthread dl z)
if(EXISTS "${OPENCV_BUILD}/lib/libopencv_video.so")
    target_link_libraries(bcv_oracle PRIVATE opencv_video)
endif()
