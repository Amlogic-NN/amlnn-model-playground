cmake_minimum_required(VERSION 3.14)
project(zipformer CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/../../../../cmake")
find_package(AMLNN REQUIRED)
include_directories(${AMLNN_INCLUDE_DIR})
link_directories(${AMLNN_LIBRARY_DIR})

include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/kaldi-native-fbank.cmake)

if(CMAKE_SYSTEM_NAME STREQUAL "Android")
  link_libraries(log)
endif()

add_executable(zipformer_demo
  main.cpp
  wav_io.cpp
  zipformer_fbank.cpp
)

target_link_libraries(zipformer_demo PRIVATE
  kaldi-native-fbank-core
  ${AMLNN_LIBRARY}
  dl
  m
)
