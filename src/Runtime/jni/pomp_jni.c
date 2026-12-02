/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===--------------------------- pomp_jni.c -------------------------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// JNI of com.ibm.onnxmlir.OMPool: pomp's host interface (pomp.h), one native
// per call.
//
//===----------------------------------------------------------------------===//

#if defined(__MVS__)
#define _XOPEN_SOURCE_EXTENDED 1
#include <unistd.h>
#endif
#include <jni.h>
#include <stdlib.h>
#include <string.h>

#include "com_ibm_onnxmlir_OMPool.h"
#include "pomp.h"

#ifdef __MVS__
#pragma export(Java_com_ibm_onnxmlir_OMPool_setOption0)
#pragma export(Java_com_ibm_onnxmlir_OMPool_open)
#pragma export(Java_com_ibm_onnxmlir_OMPool_getThreadLimit)
#pragma export(Java_com_ibm_onnxmlir_OMPool_enter)
#pragma export(Java_com_ibm_onnxmlir_OMPool_close)
#pragma export(Java_com_ibm_onnxmlir_OMPool_waitEmpty)
#pragma export(Java_com_ibm_onnxmlir_OMPool_isOpen)
#pragma export(Java_com_ibm_onnxmlir_OMPool_size)
#endif

/* A copy of a Java string, in the native encoding: JNI strings are UTF-8,
 * and on z/OS pomp parses EBCDIC. NULL if out of memory. The caller frees it.
 */
static char *native_string(JNIEnv *env, jstring s) {
  const char *utf = (*env)->GetStringUTFChars(env, s, NULL);
  if (utf == NULL)
    return NULL;
  char *dup = strdup(utf);
  (*env)->ReleaseStringUTFChars(env, s, utf);
#ifdef __MVS__
  if (dup != NULL)
    __a2e_s(dup);
#endif
  return dup;
}

JNIEXPORT jint JNICALL Java_com_ibm_onnxmlir_OMPool_setOption0(
    JNIEnv *env, jclass cls, jstring jname, jstring jvalue) {
  if (jname == NULL || jvalue == NULL)
    return POMP_ERR_LIMIT;
  char *name = native_string(env, jname);
  char *value = native_string(env, jvalue);
  int rc = name && value ? pomp_set_option(name, value) : POMP_ERR_NOMEM;
  free(name);
  free(value);
  return rc;
}

/* The limit pomp_open_pool returns is getThreadLimit's from then on. */
JNIEXPORT jint JNICALL Java_com_ibm_onnxmlir_OMPool_open(
    JNIEnv *env, jclass cls, jint fallback_limit) {
  int limit;
  return pomp_open_pool(fallback_limit, &limit);
}

JNIEXPORT jint JNICALL Java_com_ibm_onnxmlir_OMPool_getThreadLimit(
    JNIEnv *env, jclass cls) {
  return pomp_get_thread_limit();
}

JNIEXPORT jint JNICALL Java_com_ibm_onnxmlir_OMPool_enter(
    JNIEnv *env, jclass cls, jint slot) {
  return pomp_enter_pool(slot);
}

JNIEXPORT jint JNICALL Java_com_ibm_onnxmlir_OMPool_close(
    JNIEnv *env, jclass cls) {
  return pomp_close_pool();
}

JNIEXPORT jint JNICALL Java_com_ibm_onnxmlir_OMPool_waitEmpty(
    JNIEnv *env, jclass cls) {
  return pomp_wait_pool_empty();
}

JNIEXPORT jboolean JNICALL Java_com_ibm_onnxmlir_OMPool_isOpen(
    JNIEnv *env, jclass cls) {
  return pomp_is_pool_open() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL Java_com_ibm_onnxmlir_OMPool_size(
    JNIEnv *env, jclass cls) {
  return pomp_pool_size();
}
