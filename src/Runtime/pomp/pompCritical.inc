/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------------------------- pompCritical.inc --------------------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Part of pomp.cpp: the lock of `#pragma omp critical`, for __kmpc_critical,
// __kmpc_critical_with_hint and __kmpc_end_critical.
//
//===----------------------------------------------------------------------===//

// -----------------------------------------------------------------------------
// Critical sections
//
// The compiler gives each critical name one kmp_critical_name, 32 zeroed
// bytes, 8-aligned, with common linkage, so that every object file naming the
// same critical shares it: ".gomp_critical_user_<name>.var" (an unnamed one
// has an empty name). The lock lives in these bytes, and zero is its free
// state, so it needs no first-use set-up. libomp instead installs a tag or a
// pointer there on first use: objects compiled for pomp cannot share critical
// names with code running under libomp in the same process.
//
// A critical binds to every thread of the program, not to a team: threads of
// other teams, of other roots, and host threads outside any region contend
// for it alike, and many have no pomp descriptor. So the lock uses no
// descriptor, slot, nor gtid (every root's gtid is 0): the holder is known by
// its pthread_self(), and sleepers sleep in a table shared by all locks.
//
// The lock is Drepper's three-state mutex ("Futexes Are Tricky"), with a
// pthread condition instead of a futex:
//   acquire  CAS free -> held; else spin for POMP_SPIN, then sleep: under the
//            bucket's mutex, exchange the state to contended; done if it was
//            free, else wait on the bucket's condition and retry.
//   release  exchange the state to free; if it was contended, broadcast on
//            the bucket's condition, under its mutex.
// A sleeper's exchange and its wait are both under the bucket's mutex, and the
// releaser broadcasts under it after its exchange: either the sleeper's
// exchange sees free, or the sleeper waits by the time of the broadcast. A
// bucket serves all the locks that hash to it, so release broadcasts: a
// signal could wake a sleeper of another lock. Not fair: whoever's CAS comes
// first enters.
// -----------------------------------------------------------------------------

// The compiler's kmp_critical_name.
using CriticalName = int32_t[8];

// The ensureInit() of pomp.cpp, needed by the slow path only.
inline void ensureInit();

// A thread's identity for the lock, never 0.
inline uintptr_t criticalToken() {
  static_assert(sizeof(pthread_t) <= sizeof(uintptr_t), "pthread_t too wide");
  pthread_t self = pthread_self();
  uintptr_t t = 0;
  memcpy(&t, &self, sizeof(self));
  return t;
}

// The sleepers of all critical locks, by a hash of the lock's address.
class CriticalSleep {
public:
  struct alignas(kCacheLine) Bucket {
    Mutex mutex;
    Condition cond;
  };

  // At pomp's init, before any sleep.
  void init() {
    for (Bucket &b : buckets_) {
      b.mutex.init();
      b.cond.init();
    }
  }
  Bucket &of(const void *lock) {
    uintptr_t a = uintptr_t(lock) >> 5; // Locks are 32 bytes apart at least.
    return buckets_[(a ^ (a >> kBucketBits)) & (kBuckets - 1)];
  }

private:
  static constexpr int kBucketBits = 6;
  static constexpr int kBuckets = 1 << kBucketBits;
  Bucket buckets_[kBuckets];
};

POMP_CONSTINIT CriticalSleep criticalSleep;

// The lock, in place in a CriticalName.
class CriticalLock {
public:
  static CriticalLock &of(CriticalName *name) {
    return *reinterpret_cast<CriticalLock *>(name);
  }

  void acquire() {
    uintptr_t me = criticalToken();
    uint32_t expected = kFree;
    if (!state_.compareExchange(
            expected, kHeld, Order::Acquire, Order::Relaxed))
      acquireSlow(me);
    owner_.store(me, Order::Relaxed);
  }

  void release() {
    // Only the holder stores its token, and it clears it before the release:
    // a thread reads its own token here iff it holds the lock.
    if (owner_.load(Order::Relaxed) != criticalToken())
      fatal("__kmpc_end_critical by a thread that does not hold the critical");
    owner_.store(0, Order::Relaxed);
    if (state_.exchange(kFree, Order::Release) == kContended) {
      CriticalSleep::Bucket &b = criticalSleep.of(this);
      ScopedLock<Mutex> lock(b.mutex);
      b.cond.broadcast();
    }
  }

private:
  enum : uint32_t { kFree = 0, kHeld = 1, kContended = 2 };

  void acquireSlow(uintptr_t me) {
    // As in release(): our own token means we hold it, and would deadlock.
    if (owner_.load(Order::Relaxed) == me)
      fatal("critical entered again by the thread that holds it (a critical "
            "nested in a critical of the same name)");
    ensureInit(); // For the spin setting and the sleep table.
    // Spin: a fixed POMP_SPIN as given; under auto, its ceiling, as the
    // adaptive spin of the team waits is kept in a descriptor, which the
    // thread may not have.
    SpinBudget spin(
        settings.spinAdaptive() ? settings.spinMaxUs() : settings.spinUs());
    while (spin.more()) {
      if (state_.load(Order::Relaxed) == kFree) {
        uint32_t expected = kFree;
        if (state_.compareExchange(
                expected, kHeld, Order::Acquire, Order::Relaxed))
          return;
      }
      relax();
    }
    // Sleep. Entered with kContended, as other threads may sleep: the release
    // will broadcast, perhaps for none.
    CriticalSleep::Bucket &b = criticalSleep.of(this);
    ScopedLock<Mutex> lock(b.mutex);
    while (state_.exchange(kContended, Order::Acquire) != kFree)
      b.cond.wait(b.mutex);
  }

  // On 64-bit targets: state_ in bytes 0-3, pad_ in 4-7, owner_ in 8-15;
  // bytes 16-31 of the CriticalName are not used.
  Atomic<uint32_t> state_;
  [[maybe_unused]] uint32_t pad_;
  Atomic<uintptr_t> owner_; // The holder's criticalToken(), or 0.
};

static_assert(sizeof(CriticalLock) <= sizeof(CriticalName),
    "the critical lock must fit in the compiler's kmp_critical_name");
static_assert(alignof(CriticalLock) <= 8,
    "the compiler aligns kmp_critical_name to 8 bytes");
