/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===---------------------------- omp.h -----------------------------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// The OpenMP API functions that pomp implements, for C code compiled with
// -fopenmp and linked with pomp (zDNNx, pomp's tests), and the sync hints of
// `critical`. With it, a build that uses pomp needs no OpenMP from LLVM.
//
// Only these functions: a call to any other omp_* function compiles with
// LLVM's or GCC's omp.h, but does not link with pomp. Their meaning is
// OpenMP's; pomp.h tells what omp_get_max_threads and omp_get_thread_limit
// return before a pool is open.
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_POMP_OMP_H
#define ONNX_MLIR_POMP_OMP_H

#ifdef __cplusplus
extern "C" {
#endif

int omp_get_thread_num(void);
int omp_get_num_threads(void);
int omp_get_level(void);
int omp_get_active_level(void);
int omp_in_parallel(void);
int omp_get_max_threads(void);
int omp_get_thread_limit(void);
int omp_get_max_active_levels(void);

// The hints of `#pragma omp critical(name) hint(...)`, with OpenMP's values.
// pomp accepts any hint and ignores it.
typedef enum omp_sync_hint_t {
  omp_sync_hint_none = 0x0,
  omp_sync_hint_uncontended = 0x1,
  omp_sync_hint_contended = 0x2,
  omp_sync_hint_nonspeculative = 0x4,
  omp_sync_hint_speculative = 0x8,
  omp_lock_hint_none = omp_sync_hint_none,
  omp_lock_hint_uncontended = omp_sync_hint_uncontended,
  omp_lock_hint_contended = omp_sync_hint_contended,
  omp_lock_hint_nonspeculative = omp_sync_hint_nonspeculative,
  omp_lock_hint_speculative = omp_sync_hint_speculative
} omp_sync_hint_t;
typedef omp_sync_hint_t omp_lock_hint_t;

#ifdef __cplusplus
}
#endif

#endif // ONNX_MLIR_POMP_OMP_H
