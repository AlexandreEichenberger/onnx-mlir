# SPDX-License-Identifier: Apache-2.0

if (ONNX_MLIR_ENABLE_JNI)
  option(ONNX_MLIR_BUILD_JSONITER "Build jsoniter locally" OFF)

  # Setup Jsoniter jar
  include(Jsoniter.cmake)
  setup_jsoniter(0.9.23)

  # Build javaruntime jar
  #
  # javah was deprecated in Java 8 and replaced by javac -h
  # So now we don't pre-generate the jni header but instead
  # use the GENERATE_NATIVE_HEADERS option of add_jar, which
  # requires cmake 3.11+
  # With pomp as the OpenMP runtime, OMPool lends Java threads to its pool. Its
  # natives (pomp_jni.c) are linked only into models compiled with --parallel
  # (see compileModuleToJniJar in CompilerUtils.cpp).
  set(JAVARUNTIME_POMP_SRCS)
  set(JNIRUNTIME_POMP_SRCS)
  if (OMP_SUPPORTED AND ONNX_MLIR_USE_POMP)
    set(JAVARUNTIME_POMP_SRCS src/com/ibm/onnxmlir/OMPool.java)
    set(JNIRUNTIME_POMP_SRCS pomp_jni.c)
  endif()

  add_jar(javaruntime
    src/com/ibm/onnxmlir/OMModel.java
    src/com/ibm/onnxmlir/OMLogger.java
    src/com/ibm/onnxmlir/OMRunner.java
    src/com/ibm/onnxmlir/OMTensorList.java
    src/com/ibm/onnxmlir/OMTensor.java
    ${JAVARUNTIME_POMP_SRCS}

    INCLUDE_JARS ${JSONITER_JAR}
    GENERATE_NATIVE_HEADERS jniruntime_header
    )
  if (TARGET jsoniter)
    add_dependencies(javaruntime jsoniter)
  endif()
  install_jar(javaruntime DESTINATION lib)

  # ONNX_MLIR_LIBRARY_PATH is a generator expression which is not supported by
  # add_jar as the output directory. Instead, we let add_jar place the jar file
  # in the default location and copy it to the library path after it is built.
  #
  # Note target must be ${ONNX_MLIR_LIBRARY_PATH}/javaruntime.jar instead of
  # just ${ONNX_MLIR_LIBRARY_PATH} for Windows - otherwise, if the directory
  # ${ONNX_MLIR_LIBRARY_PATH} has not yet been created, it will be treated as
  # the name of the file.
  add_custom_command(
    TARGET javaruntime
    POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_PROPERTY:javaruntime,JAR_FILE> ${ONNX_MLIR_LIBRARY_PATH}/javaruntime.jar
    )

  # RunONNXModelJava (utils/RunONNXModelJava) builds against the javaruntime
  # target, which exists only from here on: utils/ is processed before src/.
  add_subdirectory(${ONNX_MLIR_SRC_ROOT}/utils/RunONNXModelJava
                   ${CMAKE_BINARY_DIR}/utils/RunONNXModelJava)

  # Build the OMTensor unit test jar and register it as a CTest test.
  # The test is a plain main()-style class (no JUnit dependency) and uses
  # Java assertions (-ea), so the JVM must be launched with that flag.
  add_jar(OMTensorJavaTest
    src/com/ibm/onnxmlir/OMTensor.java
    src/com/ibm/onnxmlir/OMTensorTest.java
    )
  add_test(NAME OMTensorJavaTest
    COMMAND ${Java_JAVA_EXECUTABLE} -ea
            -cp $<TARGET_PROPERTY:OMTensorJavaTest,JAR_FILE>
            com.ibm.onnxmlir.OMTensorTest
    )

  # Build jniruntime lib
  add_onnx_mlir_library(jniruntime STATIC
    jniwrapper.c
    jnilog.c
    jnidummy.c
    ${JNIRUNTIME_POMP_SRCS}

    EXCLUDE_FROM_OM_LIBS

    INCLUDE_DIRS PUBLIC
    ${ONNX_MLIR_SRC_ROOT}/include
    ${JAVA_INCLUDE_PATH}
    ${JAVA_INCLUDE_PATH2}
    )
  # jniruntime_header is an INTERFACE target, a header-only "library"
  target_link_libraries(jniruntime PRIVATE jniruntime_header)
  if (OMP_SUPPORTED AND ONNX_MLIR_USE_POMP)
    target_include_directories(jniruntime PRIVATE
      ${ONNX_MLIR_SRC_ROOT}/src/Runtime/pomp)
    target_compile_definitions(jniruntime PRIVATE OM_USE_POMP)
  endif()

  set_target_properties(jniruntime
    PROPERTIES
    POSITION_INDEPENDENT_CODE TRUE
    )

endif()
