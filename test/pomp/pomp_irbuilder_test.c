/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===--------------------- pomp_irbuilder_test.c --------------------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Checks pomp with code from OpenMPIRBuilder, the code generator MLIR uses for
// onnx-mlir models, which also calls __kmpc_global_thread_num on the workers.
// Build with: clang -fopenmp -fopenmp-enable-irbuilder -I<pomp dir> ... (see
// CMakeLists.txt)
//
//===----------------------------------------------------------------------===//

#include "pomp.h"
#include <omp.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
// Like scf.parallel: omp parallel + omp for over an i64 index.
static long owner[100000];
// Regions whose team was not the default size: all pool threads have entered
// before the first, and each joins before the next.
static int short_teams, default_team;
void kernel(long n) {
#pragma omp parallel
  {
    if (omp_get_thread_num() == 0 && omp_get_num_threads() != default_team)
      __atomic_fetch_add(&short_teams, 1, __ATOMIC_RELAXED);
#pragma omp for
    for (long i = 0; i < n; ++i)
      owner[i] += 1 + i % 7;
  }
}
static void *member(void *a) {
  pomp_enter_pool((int)(intptr_t)a);
  return 0;
}
int main(void) {
  pthread_t th[64];
  long n = 100000, sum = 0;
  int L = pomp_get_thread_limit();
  if (L == 0) {
    fprintf(stderr, "no thread limit: set OMP_THREAD_LIMIT\n");
    return 1;
  }
  if (pomp_open_pool(0, &L) != POMP_OK)
    return 1;
  for (int i = 1; i < L; ++i)
    pthread_create(&th[i], 0, member, (void *)(intptr_t)i);
  while (pomp_pool_size() != L - 1)
    sched_yield();
  default_team = omp_get_max_threads(); // nthreads-var, outside regions.
  for (int r = 0; r < 1000; ++r)
    kernel(n);
  for (long i = 0; i < n; ++i)
    sum += owner[i];
  long expect = 0;
  for (long i = 0; i < n; ++i)
    expect += 1000L * (1 + i % 7);
  printf("irbuilder: sum %ld %s, short teams %d\n", sum,
      sum == expect ? "ok" : "BAD", short_teams);
  pomp_close_pool();
  for (int i = 1; i < L; ++i)
    pthread_join(th[i], 0);
  return 0;
}
