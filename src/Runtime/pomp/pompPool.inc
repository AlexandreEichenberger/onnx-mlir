/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===---------------------------- pompPool.inc ----------------------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Part of pomp.cpp: the pool of threads. Pool, the allocation of the pool's
// descriptors, the idle wait and its wake-ups, recruitment, and the host
// protocol: open, entry, close, release.
//
//===----------------------------------------------------------------------===//

// -----------------------------------------------------------------------------
// Terms used in Pool.
//
// Cycle: the time from a pomp_open_pool to the next pomp_close_pool. Each
//   open starts a new cycle, numbered by the opens: n = 1, 2, 3, ... (0
//   before the first). The current cycle is the last one opened: open from
//   its pomp_open_pool to its pomp_close_pool, closed after, until the next
//   open. A PoolCycle holds both: 2n + 1 while cycle n is open, 2n once it is
//   closed; so its values only increase (see PoolCycle).
//
// A pool thread's cycle: the cycle that was open when the thread entered
//   the pool (pomp_enter_pool). The thread serves only that cycle: once it
//   closes, the thread is released, at once if idle, else when its team
//   returns it, even if a later cycle is open by then.
//
// Idle: a pool thread in no team, waiting for work; its busy bit is clear.
//   Only a thread whose cycle is the current one is ever idle.
//
// Recruit: a fork claims idle pool threads as its workers, setting their busy
//   bits. After the join, they are returned: idle again if their cycle is
//   still the current one, else released.
//
// Release: a thread holding a pool thread's busy bit sets its released bit
//   instead of giving it work. The close releases every idle pool thread;
//   a leader releases the workers it returns whose cycle has closed.
//
// Leave: a released thread returns from pomp_enter_pool to the host.
// -----------------------------------------------------------------------------

class Pool {
public:
  // Initialize the structure (mainly the locks of open and close).
  void init();
  // Whether the pool's descriptors exist; acquired before reading them.
  bool allocatedAcquire() const { return allocated_.load(Order::Acquire); }
  // The host calls of pomp.h, in the order of a cycle: pomp_open_pool,
  // pomp_enter_pool, pomp_close_pool and pomp_wait_pool_empty.
  int open(int fallback, int *limit);
  // enter: the calling thread enters as `slot`, into the cycle open when it
  // arrives; POMP_ERR_CLOSED if none is.
  int enter(int32_t slot);
  int close();
  int waitEmpty();
  // pomp_open_pool_and_create_pthreads and pomp_close_pool_and_join_pthreads: a
  // pool of pthreads that pomp creates and joins itself.
  int openAndCreatePthreads(int fallback, int *limit);
  int closeAndJoinPthreads();
#if POMP_AUTO_OPEN
  // The first region of a process in which no host opened a pool: open one of
  // pomp's own threads; and its close when the library is unloaded.
  void autoOpen();
  void autoClose();
#endif
  // The current cycle (see PoolCycle), and whether it is open.
  PoolCycle currentCycle(Order o = Order::SeqCst) const {
    return current_.load(o);
  }
  bool isOpen(Order o = Order::SeqCst) const {
    return isOpenCycle(currentCycle(o));
  }
  int size() const { return numPoolThreads_.load(); }
  // Fork that finds the pool not open: warn once if it was never opened.
  void warnIfNeverOpened();
  // In the child of a fork(): forget the parent's pool (see "fork()").
  void forkChild();

  // Recruit up to `want` idle pool threads as workers, preferring `prefer`;
  // return them after the join.
  SlotMask recruit(Team &team, int want, SlotMask prefer);
  // The idle pool threads (relaxed).
  SlotMask idle() const;
  // Post to the sleepers among `workers`; see "Wake-up and sleep".
  void wakeSleeping(SlotMask workers);
  // After the join: return a team's workers, idle again or released (see
  // "Recruit").
  void returnWorkers(SlotMask workers);

private:
  // The body of a pthread of openAndCreatePthreads: `slot`, cast to a
  // pointer, enters the pool as a host thread would.
  static void *pthreadMain(void *slot);
  // The first open: allocate the descriptors of `n` slots; false if out of
  // memory.
  bool allocate(int n);
  // Idle pool thread: wait for work (true) or for release (false).
  bool waitWork(Thread &t, SlotMask self, uint64_t &last);
  // Leaving pool thread: wake up to `n` released sleepers.
  void wakeReleased(int n);
  // Claim and release every idle pool thread.
  void releaseIdle();
  // Release `claimed`, pool threads whose busy bits the caller holds.
  void releaseClaimed(SlotMask claimed);
  // Of `held`, pool threads whose busy bits the caller holds, those whose
  // cycle is not `current`: all of them if `current` is closed.
  SlotMask staleAmong(SlotMask held, PoolCycle current) const;
  // Post to the sleepers among `workers` whose bit this call clears.
  int wakeSleepers(SlotMask workers);
  // Join the pthreads this pool created; under pthreadsMutex_.
  void joinPthreads();

  // Slot i is out iff it is an idle pool thread. Every slot starts busy.
  alignas(kCacheLine) AtomicMask busy_{SlotMask::below(kMaxThreads)};
  // Slot i is in while pool thread i sleeps, or is about to.
  alignas(kCacheLine) AtomicMask sleeping_;
  // Slot i is in from the release that claimed pool thread i until it leaves.
  alignas(kCacheLine) AtomicMask released_;
  // The current cycle (see PoolCycle); 0 at start. Written only by open and
  // close, under openMutex_: each value is stored once, so two loads that
  // return the same value saw no open nor close in between.
  alignas(kCacheLine) Atomic<PoolCycle> current_;
  // Serializes open and close: an open that finds the pool open fails.
  Mutex openMutex_;
  Atomic<int> allocated_; // The descriptors exist.
  Atomic<int> numPoolThreads_;
  Atomic<int> neverOpenedSeen_;
  Atomic<int> forked_; // Forked after an open: opens are refused.
#if POMP_AUTO_OPEN
  Atomic<int> autoTried_; // autoOpen ran (once per process).
#endif
  // The cycle openAndCreatePthreads opened, if any: its pthreads, on slots
  // 1..pthreadsCount_.
  // Under pthreadsMutex_, which orders openAndCreatePthreads and
  // closeAndJoinPthreads.
  Mutex pthreadsMutex_;
  bool pthreadsOwned_ = false;
  int pthreadsCount_ = 0;
  pthread_t pthreads_[kMaxThreads] = {};
};

POMP_CONSTINIT Pool pool;

// -----------------------------------------------------------------------------
// fork()
//
// A child gets only the forking thread, and a copy of pomp's memory. Two
// things would go wrong in it:
//
// - Locks and sleeps. Another thread of the parent may have held any of pomp's
//   locks at the fork, or been inside a post() (a mutex and a condition):
//   left as they are, they stay held in the child, which hangs at its first
//   use. So the handlers hold, across the fork, the locks of the data a child
//   reads (the settings and the Roots' free list), so that none is halfway
//   through a change; then, in the child, initialize every lock and sleep
//   again: no other thread exists to hold one.
//
// - The pool, if the parent ever opened one. The child would recruit the
//   parent's idle threads, which do not exist in it, and wait for them
//   forever; and pomp_close_pool_and_join_pthreads would join them. So the
//   child closes the pool and forgets its threads: the child's regions run on
//   one thread, the first with a warning, and its opens are refused. A child
//   that is to use threads loads its model after the fork, or is spawned. A
//   fork, after an open, from a pool thread or inside a region is an error:
//   the child could not finish the region. A parent that never opened a pool
//   leaves its children free to open their own.
//
// The handlers are registered at init, so also before any open, and stay
// registered until the library is unloaded. glibc drops them then; macOS does
// not, so elsewhere pomp first pins its library (or registers nothing). Left
// out on z/OS (POMP_ATFORK), where the host is a JVM. The handlers themselves
// are in pomp.cpp, after every structure they touch.
// -----------------------------------------------------------------------------

// The only thread: the pool's locks and its descriptors' sleeps may have been
// held by threads of the parent. Then, if the parent ever opened a pool,
// forget it.
void Pool::forkChild() {
  openMutex_.init();
  pthreadsMutex_.init();
  if (allocated_.load(Order::Relaxed))
    for (int32_t slot = 1; slot < settings.limit(); ++slot)
      threads[slot].reinitPostInChild();
  // Never opened: no thread of the parent's is in the pool, and the child
  // opens pools as any process does.
  if (currentCycle() == 0)
    return;
  if (Thread::callerInPomp())
    fatal("fork() from a pool thread or inside a parallel region is not "
          "supported");
  current_.store(closedCycle(currentCycle()));
  busy_.store(SlotMask::below(kMaxThreads)); // No slot is idle.
  numPoolThreads_.store(0);
  pthreadsOwned_ = false; // Not to be joined.
  pthreadsCount_ = 0;
  neverOpenedSeen_.store(0);
  forked_.store(1);
}

// -----------------------------------------------------------------------------
// Wake-up and sleep
//
// An idle pool thread spins on its `go` epoch and its `released` bit, then
// sleeps with its bit set in `sleeping`. A waker publishes, then posts only to
// the sleepers whose bit it clears. Waking spinning threads costs one load of
// `sleeping`, and no system call.
// -----------------------------------------------------------------------------

inline void Pool::wakeSleeping(SlotMask workers) {
  POMP_STAT(kStatRegions);
  [[maybe_unused]] int posts = wakeSleepers(sleeping_.load() & workers);
  POMP_STAT_N(kStatForkPosts, posts);
}

// Post to the sleepers among `workers` whose sleeping bit this call clears.
// Return the number of posts.
int Pool::wakeSleepers(SlotMask workers) {
  if (!workers)
    return 0;
  SlotMask m = sleeping_.clearAndReport(workers);
  for (int32_t slot : m)
    threads[slot].post();
  return m.count();
}

// Wake up to n sleeping released threads. Each leaving thread calls it, so
// the wake-ups spread as a tree, not from the leader.
void Pool::wakeReleased(int n) {
  while (n > 0) {
    SlotMask s = sleeping_.load();
    s = s & released_.load();
    if (!s)
      return;
    n -= wakeSleepers(s.lowest(n));
  }
}

// Wait for work or for release. Return true for work, with `last` updated to
// the new epoch, and false when a release has claimed this thread.
bool Pool::waitWork(Thread &t, SlotMask self, uint64_t &last) {
  bool adapt = settings.spinAdaptive();
  long maxUs = settings.spinMaxUs();
  uint64_t t0 = adapt ? nowUs() : 0;
  uint64_t g = last;
  for (SpinBudget spin(adapt ? t.idleSpin_.next(maxUs) : settings.spinUs());
       spin.more();) {
    g = t.epoch(Order::Acquire);
    if (g != last)
      break; // Thread t got some new work.
    if (released_.load(Order::Relaxed) & self) {
      // Thread t was just released and will thus leave the pool.
      return false;
    }
    relax();
  }
  // Sleep, unless the spin got work: set our bit, then re-check. A waker
  // publishes, then reads `sleeping`; all seq_cst, so either we see its
  // publish or it sees our bit: no wake-up is lost.
  while (g == last) {
    POMP_STAT(kStatIdleSleeps);
    sleeping_.fetchSet(self);
    g = t.epoch();
    bool rel = bool(released_.load() & self);
    if (g != last || rel) {
      // Leave the sleepers. If a waker cleared our bit first, it has posted
      // or will: wait for that post, so that it does not stay pending and
      // end a later sleep of this thread.
      if (!sleeping_.clearAndReport(self))
        t.waitPost();
      break;
    }
    // A post only means "re-check": it may be meant for an earlier sleep.
    t.waitPost();
    g = t.epoch();
    rel = bool(released_.load() & self);
    if (g != last || rel)
      break;
  }
  // Work and release never come together: both claim the busy bit.
  if (g == last) {
    // Exited the loop without getting new work (updated epoch), Thread t was
    // released.
    return false;
  }
  // Exited the loop with new work (updated epoch), Thread t got some new work.
  last = g;
  if (adapt)
    t.idleSpin_.update(nowUs() - t0, maxUs);
  return true;
}

// -----------------------------------------------------------------------------
// Recruitment
// -----------------------------------------------------------------------------

SlotMask Pool::idle() const {
  return settings.limitSlots() - busy_.load(Order::Relaxed);
}

SlotMask Pool::recruit(Team &team, int want, SlotMask prefer) {
  SlotMask old = busy_.load(Order::Relaxed);
  for (;;) {
    SlotMask idle = settings.limitSlots() - old;
    // Same request, same workers all idle: O(1).
    SlotMask pick = team.cachedPick(want, idle);
    if (!pick) {
      // Take what is idle now, preferred threads first; fewer is fine.
      pick = (idle & prefer).lowest(want);
      pick |= (idle - pick).lowest(want - pick.count());
    }
    if (!pick)
      return pick;
    if (busy_.compareExchangeWeak(
            old, old | pick, Order::Acquire, Order::Relaxed)) {
      if (pick.count() == want)
        team.remember(want, pick);
      return pick;
    }
  }
}

// Return a team's workers, whose busy bits the leader holds: release those of
// a closed cycle, and make the others idle. Each thread's cycle was recorded
// at its entry, before its work: the join orders it before the reads here.
// A close after the load of `current` may miss the threads made idle: their
// cycle has then closed, so take back those still idle, and start again. The
// close stores the current cycle before it reads `busy`, and this clears
// `busy` before it reloads the current cycle; both seq_cst, so one sees the
// other.
void Pool::returnWorkers(SlotMask workers) {
  SlotMask held = workers;
  while (held) {
    PoolCycle current = currentCycle();
    SlotMask stale = staleAmong(held, current);
    if (stale)
      releaseClaimed(stale);
    SlotMask fresh = held - stale;
    if (!fresh)
      return;
    busy_.fetchClear(fresh);
    if (currentCycle() == current)
      return;
    // Take back those still idle; others were claimed by the close (which
    // released them) or by a fork (whose join returns them).
    held = fresh - busy_.fetchSet(fresh);
  }
}

SlotMask Pool::staleAmong(SlotMask held, PoolCycle current) const {
  if (!isOpenCycle(current))
    return held;
  SlotMask stale;
  for (int32_t slot : held)
    if (threads[slot].cycle() != current)
      stale |= SlotMask::of(slot);
  return stale;
}

// -----------------------------------------------------------------------------
// Release helpers
// -----------------------------------------------------------------------------

// The thread is no longer leaving the pool.
class NotLeaving {
public:
  explicit NotLeaving(const Thread &t) : thread_(t) {}
  bool operator()() const {
    return thread_.presence(Order::Acquire) != Thread::kLeaving;
  }

private:
  const Thread &thread_;
};

// Spin on a condition outside of any team, yielding when long.
template <class Cond>
void spinUntil(Cond cond) {
  for (long n = 0; !cond();) {
    if (++n < kYieldSpin)
      relax();
    else
      sched_yield();
  }
}

// -----------------------------------------------------------------------------
// The pool
// -----------------------------------------------------------------------------

// The pool starts closed: a host that sets the limit but never opens the pool
// runs every region on one thread, and is told why. Not after a close, where
// one thread is the documented behaviour.
void Pool::warnIfNeverOpened() {
  // The loads first: once warned, a fork writes nothing shared.
  bool forked = forked_.load(Order::Relaxed);
  if ((forked || currentCycle(Order::Relaxed) == 0) &&
      !neverOpenedSeen_.load(Order::Relaxed) && !neverOpenedSeen_.exchange(1))
    fprintf(stderr, forked ? "pomp: warning: a parallel region runs on one "
                             "thread, as this process was forked after its "
                             "pool was opened; load the model after the fork, "
                             "or spawn the process\n"
                           : "pomp: warning: a parallel region runs on one "
                             "thread, as the pool was never opened; call "
                             "pomp_open_pool() before the pool threads enter "
                             "(see pomp.h)\n");
}

void Pool::init() {
  openMutex_.init();
  pthreadsMutex_.init();
}

bool Pool::allocate(int n) {
  // One block, never freed: `n` threads, then `n` teams from the next line,
  // for the pool threads; index 0 is unused (roots have their own).
  size_t tBytes = alignToLine(size_t(n) * sizeof(Thread));
  char *p = static_cast<char *>(allocLines(tBytes + size_t(n) * sizeof(Team)));
  if (!p)
    return false;
  Thread *t = reinterpret_cast<Thread *>(p);
  Team *m = reinterpret_cast<Team *>(p + tBytes);
  // Not yet visible to other threads: open publishes them, with allocated_,
  // once the limit is set. Pool threads init their sleep on entry.
  threads = t;
  teams = m;
  for (int32_t i = 1; i < n; ++i) {
    t[i].initIdentity(i, nullptr, &m[i]);
    m[i].init(i, t[i]);
  }
  return true;
}

// One caller opens a cycle: the others find it open and get POMP_ERR_OPEN,
// with the limit. The first open allocates the descriptors for the limit of
// the rule in Settings (OMP_THREAD_LIMIT, else OMP_NUM_THREADS's product, else
// `fallback`), and only then fixes it: on
// failure nothing is fixed, and a later open may retry, with another
// fallback. All before the store of the open cycle that lets threads enter.
int Pool::open(int fallback, int *limit) {
  if (Thread::callerInPomp() || forked_.load(Order::Relaxed))
    return POMP_ERR_STATE;
  if (!limit || fallback < 0 || fallback > kMaxThreads)
    return POMP_ERR_LIMIT;
  ScopedLock<Mutex> lock(openMutex_);
  *limit = settings.limit();
  if (isOpen())
    return POMP_ERR_OPEN;
  if (!allocated_.load(Order::Relaxed)) {
    int lim = settings.limitToFix(fallback);
    if (!lim)
      return POMP_ERR_LIMIT;
    if (!allocate(lim))
      return POMP_ERR_NOMEM;
    if (!settings.limit())
      settings.setLimit(lim, settings.limitToFix(0) ? Settings::kLimitNumThreads
                                                    : Settings::kLimitFallback);
    // Publishes the descriptors, and the limit: an entry that sees them also
    // sees the limit, so its slot check is right (see allocatedAcquire).
    allocated_.store(1, Order::Release);
  }
  *limit = settings.limit();
  // Freeze before the store that lets forks recruit (see Settings::freeze).
  settings.freeze();
  // The next cycle, open.
  current_.store(nextOpenCycle(currentCycle()));
  return POMP_OK;
}

int Pool::enter(int32_t slot) {
  if (!allocatedAcquire())
    return POMP_ERR_CLOSED; // No descriptors before the first open.
  if (slot < 1 || slot >= settings.limit())
    return POMP_ERR_SLOT;
  // Not from a pool thread, nor from inside a region.
  if (Thread::callerInPomp())
    return POMP_ERR_STATE;
  Thread &self = threads[slot];
  SlotMask me = SlotMask::of(slot);
  // Take the slot. Its previous thread may still be in the pool: refuse if it
  // belongs to the open cycle and is not released; otherwise it is leaving,
  // or will be released when its team returns it: wait until it has left.
  for (;;) {
    int observed;
    if (self.claimSlot(observed))
      break;
    if (observed == Thread::kInPool && !(released_.load() & me)) {
      PoolCycle current = currentCycle();
      if (!isOpenCycle(current))
        return POMP_ERR_CLOSED;
      if (self.cycle() == current)
        return POMP_ERR_SLOT;
    }
    sched_yield();
  }

  // Init before the slot becomes recruitable, below. An initial thread (a
  // root) that enters keeps its Root for when it leaves.
  self.init();
  Thread *initial = Self::get();
  Self::set(&self);
  self.regions().startAt(0, 0);
  self.clearPost();
  uint64_t epoch = self.epoch();

  // Join the open cycle: record it as this thread's cycle, then become idle,
  // then check that the current cycle is unchanged. The record precedes the
  // clear of the busy bit, so whoever claims this slot sees it. A close
  // stores the current cycle before it claims the idle threads, so either we
  // see it change or the close claims us.
  for (;;) {
    PoolCycle current = currentCycle();
    if (!isOpenCycle(current)) {
      // Closed: back out.
      Self::set(initial);
      self.setPresence(Thread::kFree, Order::Release);
      return POMP_ERR_CLOSED;
    }
    self.setCycle(current);
    busy_.fetchClear(me);
    if (currentCycle() == current)
      break;
    // Cycle `current` closed meanwhile. Claimed by its close (released), or by
    // a fork (whose join releases us, as of a closed cycle): serve as any pool
    // thread. Not claimed: busy again, try the next cycle.
    if (busy_.fetchSet(me) & me)
      break;
  }
  numPoolThreads_.fetchAdd(1);

  while (waitWork(self, me, epoch))
    self.assignedTeam().runWorker(self, slot, self.assignedTid());

  // Released. The busy bit stays set until a thread enters as this slot.
  self.regions().startAt(0, 0);
  self.setPresence(Thread::kLeaving);
  released_.fetchClear(me);
  wakeReleased(2);
  Self::set(initial);
  numPoolThreads_.fetchSub(1);
  self.setPresence(Thread::kFree, Order::Release);
  return POMP_OK;
}

// Claim every idle pool thread, as a fork would, and release it. Called by the
// close, once the current cycle is closed: every idle thread belongs to a
// closed cycle.
void Pool::releaseIdle() {
  SlotMask cand = settings.limitSlots() - SlotMask::of(0);
  SlotMask idle = cand - busy_.fetchSet(cand);
  if (idle)
    releaseClaimed(idle);
}

// Mark `claimed` released, and start the wake-ups. Spinning threads see their
// bit and leave, waking sleepers as they go (wakeReleased). If all claimed
// threads sleep, post to one to start that chain.
void Pool::releaseClaimed(SlotMask claimed) {
  released_.fetchSet(claimed);
  if ((sleeping_.load() & claimed) == claimed)
    wakeSleepers(SlotMask::of(claimed.lowest()));
}

int Pool::close() {
  // Not from a pool thread, nor from inside the regions of the calling thread.
  if (Thread::callerInPomp())
    return POMP_ERR_STATE;
  // Mark closed first: a thread that becomes idle concurrently then sees the
  // current cycle change, or is claimed below. Under the lock of open, so
  // that opens and closes are ordered.
  ScopedLock<Mutex> lock(openMutex_);
  current_.store(closedCycle(currentCycle()));
  releaseIdle();
  return POMP_OK;
}

// -----------------------------------------------------------------------------
// Pools that pomp creates itself (pomp_open_pool_and_create_pthreads)
//
// For hosts that need no say in their pool threads (C, C++, Python): pomp
// opens the cycle and lends it limit-1 pthreads of its own. A Java host lends
// Java threads instead, with pomp_open_pool, so that the parallel work runs on
// threads it manages.
// -----------------------------------------------------------------------------

// A pthread lent to the pool, as a host thread is: in it until the close.
void *Pool::pthreadMain(void *slot) {
  pool.enter(int32_t(intptr_t(slot)));
  return nullptr;
}

// Join the pthreads of a closed cycle: each leaves once released, at the close
// if idle, else when its team returns it; one that had not entered yet finds
// the pool closed. If another host opened the pool meanwhile, such a late one
// serves that cycle, and this waits for its close.
void Pool::joinPthreads() {
  for (int slot = 1; slot <= pthreadsCount_; ++slot)
    checkPthread(pthread_join(pthreads_[slot], nullptr), "pthread_join");
  pthreadsOwned_ = false;
  pthreadsCount_ = 0;
}

int Pool::openAndCreatePthreads(int fallback, int *limit) {
  // Checked before the lock: a pool thread waiting for it could be the one
  // closeAndJoinPthreads joins under it.
  if (Thread::callerInPomp())
    return POMP_ERR_STATE;
  if (!limit)
    return POMP_ERR_LIMIT;
  ScopedLock<Mutex> lock(pthreadsMutex_);
  // A host closed our previous cycle with pomp_close_pool: join its pthreads
  // before the open, while the pool is closed. Each then leaves: an idle one
  // was released by the close, one in a team is released when the team ends,
  // and one that had not entered yet finds the pool closed. After the open, a
  // late one would enter the new cycle, and the join would wait for it until
  // the next close. If our cycle is still open, the open below refuses.
  if (pthreadsOwned_ && !isOpen())
    joinPthreads();
  int rc = open(fallback, limit);
  if (rc != POMP_OK)
    return rc; // POMP_ERR_OPEN: another host's cycle (or ours), used as is.
  int n = *limit;
  int started = 0;
  for (int slot = 1; slot < n; ++slot) {
    if (pthread_create(&pthreads_[slot], nullptr, pthreadMain,
            reinterpret_cast<void *>(intptr_t(slot))) != 0)
      break;
    started = slot;
  }
  pthreadsOwned_ = true;
  pthreadsCount_ = started;
  // No wait for them to enter: the caller goes on at once, and regions use
  // those that have entered (pomp_pool_size tells).
  return POMP_OK;
}

// Close the cycle openAndCreatePthreads opened, and join its pthreads: once
// this returns, none of them runs pomp code any more. Nothing to do otherwise.
int Pool::closeAndJoinPthreads() {
  if (Thread::callerInPomp())
    return POMP_ERR_STATE;
  ScopedLock<Mutex> lock(pthreadsMutex_);
  if (!pthreadsOwned_)
    return POMP_OK;
  int rc = close();
  if (rc != POMP_OK)
    return rc;
  joinPthreads();
  return POMP_OK;
}

// -----------------------------------------------------------------------------
// Pools that pomp opens itself (POMP_AUTO_OPEN)
//
// For hosts that never call pomp, as ExecutionSession (C++, Python): at the
// first region of a process in which no host has opened a pool, pomp opens one
// of its own pthreads, as openAndCreatePthreads does, if OMP_THREAD_LIMIT or
// OMP_NUM_THREADS gives a limit; without one, regions stay on one thread. It
// waits up to 10 ms for those threads to enter, so that the first region gets
// them; any later join the next regions. Once
// per process: after a host's close, or in a child forked after an open, it
// does nothing. A host that opens before its first region, as Java does with
// OMPool.start, is never affected; one that opens after finds the pool open
// (POMP_ERR_OPEN) and uses it. When the library is unloaded, or the process
// exits, a destructor closes the pool and joins its threads, which run code of
// the library. Off on z/OS, where the host (Java) lends its own threads.
// -----------------------------------------------------------------------------

#if POMP_AUTO_OPEN
constexpr uint64_t kAutoOpenWaitUs = 10000; // 10 ms.

void Pool::autoOpen() {
  // Not from a pool thread nor inside a region (none exists before the first
  // open, but a serialized one).
  if (Thread::callerInPomp() || forked_.load(Order::Relaxed) ||
      autoTried_.load(Order::Relaxed) || autoTried_.exchange(1))
    return;
  if (!settings.limitToFix(0))
    return; // No limit asked for: one thread, as before any open.
  int limit = 0;
  if (openAndCreatePthreads(/*fallback=*/0, &limit) != POMP_OK)
    return;
  // Let the first region have its threads: wait until they have all entered,
  // at most kAutoOpenWaitUs. Those later join the next regions.
  uint64_t t0 = nowUs();
  while (size() < limit - 1 && nowUs() - t0 < kAutoOpenWaitUs)
    sched_yield();
}

void Pool::autoClose() {
  if (autoTried_.load(Order::Relaxed))
    closeAndJoinPthreads();
}

__attribute__((destructor)) void autoCloseAtUnload() { pool.autoClose(); }
#endif

int Pool::waitEmpty() {
  if (Thread::callerInPomp())
    return POMP_ERR_STATE;
  if (!allocatedAcquire() || forked_.load(Order::Relaxed))
    return POMP_OK; // Never opened, or forked: no pool thread.
  int limit = settings.limit();
  // Wake any claimed thread still asleep, until all have left.
  while (released_.load() & settings.limitSlots()) {
    wakeReleased(kMaxThreads);
    sched_yield();
  }
  for (int32_t slot = 1; slot < limit; ++slot)
    spinUntil(NotLeaving(threads[slot]));
  return POMP_OK;
}
