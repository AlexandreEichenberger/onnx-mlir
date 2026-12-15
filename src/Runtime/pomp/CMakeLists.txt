# SPDX-License-Identifier: Apache-2.0

# pomp: a minimal pool-based OpenMP runtime, built as libompruntime.a in place
# of LLVM's libomp when ONNX_MLIR_USE_POMP is ON. See POMP.md.
#
# With ONNX_MLIR_BUILD_POMP alone, only add_pomp_library is defined, for the
# tests in test/pomp: libompruntime.a stays LLVM's libomp.

if(NOT ONNX_MLIR_BUILD_POMP)
  return()
endif()

# add_pomp_library(name [definitions...])
#   A static pomp library built from pomp.cpp, with the given compile
#   definitions. libompruntime.a is one; the tests in test/pomp build others.
#
# pomp.cpp is C++ for its classes and templates only: no C++ header, nor any
# C++ runtime (exceptions, RTTI, thread-safe statics, new/delete). It needs
# what a C library needs, so it is built and linked as one: CMake sees a C
# source, compiled as C++ by the C compiler, and so adds no C++ standard
# library to the programs that link it, which a CXX source would make it do.
function(add_pomp_library name)
  set(src ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/pomp.cpp)
  set_source_files_properties(${src} PROPERTIES LANGUAGE C)
  add_library(${name} STATIC ${src})
  set_target_properties(${name} PROPERTIES
    LINKER_LANGUAGE C
    POSITION_INDEPENDENT_CODE TRUE)
  # -x c++ and -std=c++17 come after any C standard flag CMake adds.
  target_compile_options(${name} PRIVATE
    -x c++ -std=c++17
    -nostdinc++ -fno-exceptions -fno-rtti -fno-threadsafe-statics
    -funwind-tables)
  target_compile_definitions(${name} PRIVATE ${ARGN})
  find_package(Threads REQUIRED)
  target_link_libraries(${name} PUBLIC Threads::Threads)
endfunction()

# pomp as libompruntime.a.
if(NOT (OMP_SUPPORTED AND ONNX_MLIR_USE_POMP))
  return()
endif()

add_pomp_library(ompruntime)
set_target_properties(ompruntime PROPERTIES
  ARCHIVE_OUTPUT_DIRECTORY ${ONNX_MLIR_LIBRARY_PATH})

# Open a pool of pomp's own threads at the first region when no host has (see
# "Pools that pomp opens itself" in pompPool.inc), for hosts such as
# ExecutionSession (C++, Python). Off on z/OS, where Java lends its threads.
if(CMAKE_SYSTEM_NAME STREQUAL "OS390")
  set(POMP_AUTO_OPEN_DEFAULT OFF)
else()
  set(POMP_AUTO_OPEN_DEFAULT ON)
endif()
option(ONNX_MLIR_POMP_AUTO_OPEN
  "pomp opens a pool of its own threads when no host does"
  ${POMP_AUTO_OPEN_DEFAULT})
if(ONNX_MLIR_POMP_AUTO_OPEN)
  target_compile_definitions(ompruntime PRIVATE POMP_AUTO_OPEN=1)
endif()
# Use a pthread key instead of a __thread variable for the thread's slot.
if(POMP_USE_PTHREAD_KEY)
  target_compile_definitions(ompruntime PRIVATE POMP_USE_PTHREAD_KEY)
endif()

install(TARGETS ompruntime DESTINATION lib)
install(FILES pomp.h DESTINATION include)

# The tests are in test/pomp.
