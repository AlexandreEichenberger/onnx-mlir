/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===--------------------------- OMPool.java ------------------------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// The pool of Java threads lent to pomp, the OpenMP runtime of models built
// with ONNX_MLIR_USE_POMP. One native per call of pomp's host interface
// (pomp.h, POMP.md), and start/stop, which open the pool and lend it Java
// threads.
//
//===----------------------------------------------------------------------===//

package com.ibm.onnxmlir;

import java.util.concurrent.atomic.AtomicInteger;

/**
 * The pool of Java threads lent to the models' OpenMP runtime, pomp.
 *
 * <p>With pomp, a model's parallel regions run on one thread until a host
 * opens the pool and lends it threads. The simplest use:
 *
 * <pre>
 *   OMPool.start(16);         // limit: OMP_THREAD_LIMIT, else the product
 *                             // of OMP_NUM_THREADS, else 16
 *   ... OMModel.mainGraph(...) from any number of threads ...
 *   OMPool.stop();
 * </pre>
 *
 * <p>Settings, by the name of their environment variable, go before the
 * first start: {@code OMPool.setOption("OMP_NUM_THREADS", "8")}. A JVM cannot
 * set environment variables; this is how it gives them.
 *
 * <p>The pool threads are Java threads, each blocked in a JNI call into the
 * model's library (enter) until the pool closes: the parallel work runs on
 * threads that the JVM created and manages.
 *
 * <p>The natives are in the model's library, which OMModel loads: the first
 * call loads OMModel. The pool belongs to the OpenMP runtime of that library.
 * Only a model compiled with --parallel has pomp, and so these natives: for
 * another, {@link #isSupported} is false, {@code setOption}, {@code start} and
 * {@code stop} do nothing and return OK (its regions run on one thread
 * anyway), and the other calls throw UnsatisfiedLinkError.
 */
public final class OMPool {
  /** Return codes, as in pomp.h. */
  public static final int OK = 0;
  public static final int ERR_LIMIT = 1;
  public static final int ERR_SLOT = 2;
  public static final int ERR_STATE = 3;
  public static final int ERR_CLOSED = 4;
  public static final int ERR_NOMEM = 5;
  public static final int ERR_OPEN = 6;

  /** Largest thread limit, the initial thread included. */
  public static final int MAX_THREADS = 64;

  static {
    // Loads the model's library, where the natives below are.
    try {
      Class.forName("com.ibm.onnxmlir.OMModel");
    } catch (ClassNotFoundException e) {
      throw new ExceptionInInitializerError(e);
    }
  }

  private OMPool() {}

  // Whether the model's library has the natives below (see the class comment).
  private static final boolean supported = probe();

  private static boolean probe() {
    try {
      getThreadLimit();
      return true;
    } catch (UnsatisfiedLinkError e) {
      return false;
    }
  }

  /** True if the model has pomp (compiled with --parallel), and so a pool. */
  public static boolean isSupported() {
    return supported;
  }

  // The threads start() lent, and whether start() opened the pool.
  private static Thread[] lent = new Thread[0];
  private static boolean started = false;

  /**
   * Open the pool and lend it Java threads, one per slot: the thread limit
   * minus one. Returns once they are all in. If one comes back first (it could
   * not enter, as its slot was taken, or the pool was closed meanwhile, before
   * or after its entry), or a thread cannot be created, closes the pool, joins
   * the threads, and returns that thread's error, ERR_CLOSED if none (or
   * rethrows).
   * OK: this call opened the pool;
   * ERR_OPEN: it was open already (another start, or another host), and is
   * used as is; other codes as {@link #open}. OK and nothing else if the model
   * has no pool ({@link #isSupported}).
   *
   * @param fallbackLimit the thread limit unless OMP_THREAD_LIMIT or
   *     OMP_NUM_THREADS give one; in [1, MAX_THREADS], or 0 for none
   */
  public static synchronized int start(int fallbackLimit) {
    if (!supported)
      return OK; // No pomp in the model: nothing to lend threads to.
    int rc = open(fallbackLimit);
    if (rc != OK)
      return rc;
    int n = getThreadLimit();
    final AtomicInteger failed = new AtomicInteger(OK); // A first enter error.
    final AtomicInteger back = new AtomicInteger(0); // Threads back from enter.
    lent = new Thread[n - 1];
    try {
      for (int slot = 1; slot < n; slot++) {
        final int s = slot;
        Thread t = new Thread(() -> {
          int r = enter(s);
          if (r != OK)
            failed.compareAndSet(OK, r);
          back.incrementAndGet();
        }, "OMPool-" + slot);
        t.setDaemon(true);
        lent[slot - 1] = t;
        t.start();
      }
      // Until all are in. A thread is back from enter before that only if it
      // could not enter, or if the pool was closed: it will never fill.
      while (size() < n - 1 && back.get() == 0)
        Thread.yield();
    } catch (Throwable e) { // Most likely, a thread could not be created.
      closeAndJoinLent();
      throw e;
    }
    if (back.get() != 0) {
      closeAndJoinLent();
      return failed.get() != OK ? failed.get() : ERR_CLOSED;
    }
    started = true;
    return OK;
  }

  // After a failed start: close the pool it opened, and join the threads it
  // started, without being interrupted (start throws no InterruptedException);
  // an interrupt is kept for the caller.
  private static void closeAndJoinLent() {
    close();
    boolean interrupted = false;
    for (Thread t : lent) {
      while (t != null && t.isAlive()) {
        try {
          t.join();
        } catch (InterruptedException e) {
          interrupted = true;
        }
      }
    }
    lent = new Thread[0];
    if (interrupted)
      Thread.currentThread().interrupt();
  }

  /**
   * Close the pool that start() opened, and join its threads. Does nothing
   * if start() did not open it.
   */
  public static synchronized int stop() throws InterruptedException {
    if (!started)
      return OK;
    int rc = close();
    if (rc != OK)
      return rc;
    for (Thread t : lent)
      t.join();
    lent = new Thread[0];
    started = false;
    return OK;
  }

  /**
   * Set a runtime setting, by the name of its environment variable
   * (OMP_NUM_THREADS, OMP_MAX_ACTIVE_LEVELS, POMP_TREE_BARRIER, POMP_SPIN).
   * All but POMP_SPIN only before the first open. OK and nothing else if the
   * model has no pool ({@link #isSupported}).
   */
  public static int setOption(String name, String value) {
    return supported ? setOption0(name, value) : OK;
  }

  private static native int setOption0(String name, String value);

  /**
   * Open the pool for a cycle. OK: the caller owns the cycle, lends the pool
   * threads and closes it. ERR_OPEN: another thread owns it. The first
   * successful open fixes the thread limit: OMP_THREAD_LIMIT, else the
   * product of OMP_NUM_THREADS, else {@code fallbackLimit}.
   */
  public static native int open(int fallbackLimit);

  /** The thread limit, initial thread included; 0 while none is known. */
  public static native int getThreadLimit();

  /**
   * The calling thread enters the pool as {@code slot}, in [1, limit - 1],
   * and returns once the pool is closed (OK), or at once with an error.
   */
  public static native int enter(int slot);

  /** Close the pool and release its threads, without waiting for them. */
  public static native int close();

  /** Wait until every released thread has returned from enter. */
  public static native int waitEmpty();

  /** True while the pool is open. */
  public static native boolean isOpen();

  /** Number of threads in the pool. */
  public static native int size();
}
