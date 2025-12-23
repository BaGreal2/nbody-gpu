cmake_minimum_required(VERSION 3.21)
project(nbody_metal_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(SDL2 REQUIRED sdl2)

add_executable(nbody
    src/main.cpp
)

target_include_directories(nbody PRIVATE
    ${SDL2_INCLUDE_DIRS}
    ${CMAKE_SOURCE_DIR}/external/metal-cpp
)

target_link_directories(nbody PRIVATE ${SDL2_LIBRARY_DIRS})
target_link_libraries(nbody PRIVATE
    ${SDL2_LIBRARIES}
    "-framework Metal"
    "-framework QuartzCore"
    "-framework Foundation"
    "-lobjc"
)

# Compile Metal shader to metallib (no Xcode project needed)
set(METAL_SRC  ${CMAKE_SOURCE_DIR}/shaders/nbody.metal)
set(METAL_AIR  ${CMAKE_BINARY_DIR}/shaders/nbody.air)
set(METAL_LIB  ${CMAKE_BINARY_DIR}/shaders/nbody.metallib)

add_custom_command(TARGET nbody POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_directory
  ${CMAKE_SOURCE_DIR}/shaders
  $<TARGET_FILE_DIR:nbody>/shaders
)
