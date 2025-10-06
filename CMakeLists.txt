cmake_minimum_required(VERSION 3.15)

set(CMAKE_C_STANDARD 11)

# Parse version from python package
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c
        "import tomllib, sys; \
         f=open('${CMAKE_SOURCE_DIR}/pyproject.toml','rb'); \
         data=tomllib.load(f); \
         f.close(); \
         print(data['project']['version'])"
    OUTPUT_VARIABLE PKG_VERSION
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
message(STATUS "Package version: ${PKG_VERSION}")

project(gdc-optical-sensors-cbind VERSION ${PKG_VERSION})


# Find required packages
find_package(PkgConfig REQUIRED)
pkg_check_modules(GSTREAMER REQUIRED
    gstreamer-1.0
    gstreamer-app-1.0
    gstreamer-video-1.0
)

# Build library with bindings
add_library(gstwrappers SHARED ctools/lib/gst-wrappers.c)
target_link_libraries(gstwrappers PRIVATE ${GSTREAMER_LIBRARIES})
target_include_directories(gstwrappers PRIVATE ${GSTREAMER_INCLUDE_DIRS})
target_link_directories(gstwrappers PRIVATE ${GSTREAMER_LIBRARY_DIRS})

set(PY_PKG_NAME "gdc_optical_sensors_cbind")

message(STATUS "SKBUILD_PLATLIB_DIR: ${SKBUILD_PLATLIB_DIR}")
message(STATUS "Python3_SITEARCH: ${Python3_SITEARCH}")
message(STATUS "Python3_SITELIB: ${Python3_SITELIB}")

if(DEFINED SKBUILD_PLATLIB_DIR)
  set(_PY_PACKAGE_LIBDIR "${SKBUILD_PLATLIB_DIR}")
else()
  if(Python3_SITEARCH)
    set(_PY_PACKAGE_LIBDIR "${Python3_SITEARCH}")
  elseif(Python3_SITELIB)
    set(_PY_PACKAGE_LIBDIR "${Python3_SITELIB}")
  else()
    message(FATAL_ERROR "Не найден путь site-packages у Python3")
  endif()
endif()

install(TARGETS gstwrappers
    LIBRARY DESTINATION "${_PY_PACKAGE_LIBDIR}"
    RUNTIME DESTINATION "${_PY_PACKAGE_LIBDIR}"
    ARCHIVE DESTINATION "${_PY_PACKAGE_LIBDIR}"
)
