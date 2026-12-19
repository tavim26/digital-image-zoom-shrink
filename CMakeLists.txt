cmake_minimum_required(VERSION 3.16)
project(image-zoom-shrink VERSION 2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(IZS_NATIVE "Optimize for the host CPU (-march=native)" OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)

add_library(resize
    src/zoom.cpp
    src/shrink.cpp
    src/methods.cpp
)
target_include_directories(resize
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS}
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(resize PUBLIC ${OpenCV_LIBS})

if(MSVC)
    target_compile_options(resize PRIVATE /W4)
else()
    target_compile_options(resize PRIVATE -Wall -Wextra -Wpedantic)
    if(IZS_NATIVE)
        target_compile_options(resize PRIVATE -march=native)
    endif()
endif()

add_executable(image-zoom-shrink app/main.cpp)
target_link_libraries(image-zoom-shrink PRIVATE resize)

add_executable(izs-benchmark app/benchmark.cpp)
target_link_libraries(izs-benchmark PRIVATE resize)