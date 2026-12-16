/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===-------------------------- pompSettings.inc --------------------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Part of pomp.cpp: the settings, read from the environment once and set by
// pomp_set_option, and the thread limit.
//
//===----------------------------------------------------------------------===//

// Settings: defaults, then the environment, then pomp_set_option calls. The
// environment is read at init (the first call of any entry point) and gives
// initial values; as in OpenMP, a call overrides them. The exception is the
// thread limit: OMP_THREAD_LIMIT wins over calls. See "Environment" in
// POMP.md.
//
// The thread limit, in order (see "The thread limit" in POMP.md):
//   1. OMP_THREAD_LIMIT, if set and valid: fixed at init.
//   2. Else the team sizes of OMP_NUM_THREADS (environment or call), one per
//      level up to OMP_MAX_ACTIVE_LEVELS, multiplied: "8" gives 8, "4,2"
//      gives 8, or 4 with OMP_MAX_ACTIVE_LEVELS=1; at most kMaxThreads.
//   3. Else the fallback of the first successful pomp_open_pool.
// Until the first open fixes it, 2 follows the settings as they change, and
// the queries report it; 1 and the fixed value never change.
class Settings {
public:
  // Where a setting's value comes from, in the order they apply.
  enum Source : int8_t { kDefault, kEnv, kCall };
  // pomp_set_option: set setting `name` (its environment variable's name)
  // from `value`. POMP_ERR_LIMIT: unknown name or invalid value;
  // POMP_ERR_STATE: the setting cannot change now.
  int setOption(const char *name, const char *value, Source from);
  // Freeze the settings: from now on, pomp_set_option changes only POMP_SPIN
  // and refuses the others with POMP_ERR_STATE; never undone, also not by a
  // close. Before the first open no team exists, so a setting may change at
  // any time; once teams may exist, the members of one must agree on what
  // they read at each barrier and fork. POMP_TREE_BARRIER above all: members
  // that chose different barrier algorithms would wait forever on each other.
  // POMP_SPIN is the exception: each wait reads it once, and every value is
  // safe. So Pool::open calls this before the pool can be seen open, and the
  // check in setOption and the change it allows are under optionMutex_, as
  // the store here is. Then, with OMP_DISPLAY_ENV, print the settings, once.
  void freeze();
  // Read the environment, once, at init.
  void init();
  // fork(): hold the locks across it, so that no setting is halfway through
  // a change (in the order setOption takes them); then release them in the
  // parent, and initialize them again in the child, the only thread.
  void lockForFork() {
    optionMutex_.lock();
    limitMutex_.lock();
  }
  void unlockAfterFork() {
    limitMutex_.unlock();
    optionMutex_.unlock();
  }
  void reinitInChild() {
    optionMutex_.init();
    limitMutex_.init();
  }
  // Where the limit comes from, for OMP_DISPLAY_ENV.
  enum LimitSource : int8_t { kLimitEnv, kLimitNumThreads, kLimitFallback };
  // Fix the limit, once: OMP_THREAD_LIMIT if set (at init), else the one the
  // first open computes (limitToFix), once its descriptors are allocated
  // (Pool::open).
  void setLimit(int lim, LimitSource from);
  // The limit the first open fixes: the fixed one, else the product of the
  // OMP_NUM_THREADS levels, else `fallback`; 0 if none.
  int limitToFix(int fallback) const {
    int lim = reportedLimit();
    return lim ? lim : fallback;
  }

  // The thread limit once fixed, OpenMP's thread-limit-var, slot 0 (a team's
  // root) included; 0 until then (see the rule above). Never changes once
  // set. What forks and the pool use.
  int limit() const { return limit_.load(Order::Relaxed); }
  // The limit the queries report: the fixed one, else the one
  // OMP_NUM_THREADS gives (rule 2); 0 if neither. No lock: see
  // updateReported.
  int reportedLimit() const { return reportedLimit_.load(Order::Relaxed); }
  // The team size the queries report at `active` enclosing active levels:
  // numThreads once the limit is fixed; before, OMP_NUM_THREADS's, clamped
  // to the reported limit; 0 if no limit is known.
  int reportedNumThreads(int active) const {
    return reportedNthreads_[levelIndex(active)].load(Order::Relaxed);
  }
  // Slots 0..limit-1.
  SlotMask limitSlots() const { return limitSlots_.load(Order::Relaxed); }
  // Warn once that no limit is known.
  void warnNoLimit();
  // A reported count for the queries: `n` if known (> 0), else 1, with the
  // warning of warnNoLimit.
  int orWarnOne(int n) {
    if (n > 0)
      return n;
    warnNoLimit();
    return 1;
  }
  // Default team size of a fork at `active` enclosing active levels.
  int numThreads(int active) const {
    return nthreads_[levelIndex(active)].load(Order::Relaxed);
  }
  int maxActive() const { return maxActive_.load(Order::Relaxed); }
  // POMP_SPIN: a fixed spin in us, or -1 for auto, which adapts up to
  // spinMaxUs().
  bool spinAdaptive() const { return spinUs_.load(Order::Relaxed) < 0; }
  long spinUs() const { return spinUs_.load(Order::Relaxed); }
  long spinMaxUs() const { return spinMaxUs_.load(Order::Relaxed); }
  int treeMin() const { return treeMin_.load(Order::Relaxed); }

private:
  // The settings pomp_set_option knows: their index in kOptions and
  // sources_. In the order init reads them: OMP_NUM_THREADS first, as it
  // gives OMP_MAX_ACTIVE_LEVELS its default.
  enum Option : int {
    kOptNumThreads,
    kOptMaxActive,
    kOptTreeMin,
    kOptSpin,
    kNumOptions
  };
  struct OptionDesc {
    const char *name; // Its environment variable's name.
    // Whether it is fixed once the settings are frozen (see freeze): team
    // sizes and the barrier kind are read at forks and barriers, so they
    // are; POMP_SPIN, read at every wait, may change at any time.
    bool frozen;
    // Parser: return false if `s` is invalid (the setting is unchanged);
    // otherwise set the setting. Under optionMutex_.
    bool (Settings::*set)(const char *s);
    // For OMP_DISPLAY_ENV: write the value as used, quoted, into `v`.
    void (Settings::*show)(char *v, size_t n) const;
  };
  static const OptionDesc kOptions[kNumOptions];

  bool setNumThreads(const char *s);
  bool setMaxActive(const char *s);
  bool setTreeMin(const char *s);
  bool setSpin(const char *s);
  void showNumThreads(char *v, size_t n) const;
  void showMaxActive(char *v, size_t n) const;
  void showTreeMin(char *v, size_t n) const;
  void showSpin(char *v, size_t n) const;
  // Recompute what the queries report from the settings they depend on:
  // OMP_NUM_THREADS, OMP_MAX_ACTIVE_LEVELS and the limit. Called under
  // limitMutex_ by each setter of these, so a query is one load, never a
  // lock, and never mixes two settings.
  void updateReported();
  // The default team sizes: OMP_NUM_THREADS's, clamped to `lim`. Under
  // limitMutex_.
  void storeNthreads(int lim);
  // OMP_NUM_THREADS's team size at level `i`, clamped to `lim`; `lim` if
  // unset.
  int clampedEnvNthreads(int i, int lim) const {
    int n = envNthreads_[i];
    return n && n < lim ? n : lim;
  }
  // The index, in the per-level arrays, of a level with `active` enclosing
  // active levels.
  static int levelIndex(int active) {
    return active < kMaxActive ? active : kMaxActive - 1;
  }

  Atomic<int> frozen_; // Set by the first open (freeze); under optionMutex_.
  // Serializes setOption (calls, and init's reads of the environment).
  Mutex optionMutex_;
  Source sources_[kNumOptions] = {};
  int displayEnv_ = 0; // OMP_DISPLAY_ENV: 0, 1 (true), 2 (verbose).
  Atomic<int> displayed_;
  int envNthreads_[kMaxActive] = {}; // OMP_NUM_THREADS as set, 0: unset.
  // Whether OMP_NUM_THREADS listed more than one level, for the default of
  // OMP_MAX_ACTIVE_LEVELS.
  bool nthreadsNested_ = false;
  Atomic<int> maxActive_;
  // The limit (see limit()); written under limitMutex_.
  Mutex limitMutex_;
  Atomic<int> limit_;
  AtomicMask limitSlots_;            // Slots 0..limit_-1.
  Atomic<int> nthreads_[kMaxActive]; // Default team sizes, clamped to limit_.
  LimitSource limitSource_ = kLimitEnv; // For OMP_DISPLAY_ENV.
  // What the queries report (see updateReported); 0: unknown.
  Atomic<int> reportedLimit_;
  Atomic<int> reportedNthreads_[kMaxActive];
  Atomic<int> noLimitSeen_;
  // Read at every wait: atomics, as POMP_SPIN may change while regions run.
  Atomic<long> spinUs_;
  Atomic<long> spinMaxUs_;
  Atomic<int> treeMin_; // Team size from which the tree barrier is used.
};

const Settings::OptionDesc Settings::kOptions[kNumOptions] = {
    {"OMP_NUM_THREADS", true, &Settings::setNumThreads,
        &Settings::showNumThreads},
    {"OMP_MAX_ACTIVE_LEVELS", true, &Settings::setMaxActive,
        &Settings::showMaxActive},
    {"POMP_TREE_BARRIER", true, &Settings::setTreeMin, &Settings::showTreeMin},
    {"POMP_SPIN", false, &Settings::setSpin, &Settings::showSpin},
};

POMP_CONSTINIT Settings settings;

// -----------------------------------------------------------------------------
// Initialization
// -----------------------------------------------------------------------------

void Settings::init() {
  limitMutex_.init();
  optionMutex_.init();

  // Defaults; then each setting the environment sets.
  maxActive_.store(1, Order::Relaxed);
  treeMin_.store(kDefaultTreeBarrier, Order::Relaxed);
  spinUs_.store(-1, Order::Relaxed);
  spinMaxUs_.store(kDefaultSpinMaxUs, Order::Relaxed);
  // OMP_DISPLAY_ENV: TRUE or VERBOSE (any case), as in OpenMP.
  const char *s = getenv("OMP_DISPLAY_ENV");
  if (s && (!strcasecmp(s, "true") || !strcmp(s, "1")))
    displayEnv_ = 1;
  else if (s && !strcasecmp(s, "verbose"))
    displayEnv_ = 2;
  // In the order of kOptions (see there).
  for (const OptionDesc &d : kOptions)
    if ((s = getenv(d.name)) && setOption(d.name, s, kEnv) != POMP_OK)
      fprintf(stderr, "pomp: warning: %s=\"%s\" is invalid and ignored\n",
          d.name, s);

  // OMP_THREAD_LIMIT, if valid, is the limit; nothing is allocated before
  // the first open (see Pool::open).
  if ((s = getenv("OMP_THREAD_LIMIT"))) {
    long v = parseIntAlone(s);
    if (v < 1 || v > kMaxThreads)
      fprintf(stderr,
          "pomp: warning: OMP_THREAD_LIMIT=\"%s\" is not in [1, %d], and is "
          "ignored; pomp_open_pool must give the limit\n",
          s, kMaxThreads);
    else
      setLimit(int(v), kLimitEnv);
  }
}

int Settings::setOption(const char *name, const char *value, Source from) {
  if (!name || !value)
    return POMP_ERR_LIMIT;
  int k = 0;
  while (k < kNumOptions && strcmp(name, kOptions[k].name))
    ++k;
  if (k == kNumOptions)
    return POMP_ERR_LIMIT;
  // As in OpenMP, the environment gives the initial value (init reads it
  // before any call is served) and a call overrides it. The freeze check and
  // the change, under one lock with freeze (see there).
  ScopedLock<Mutex> lock(optionMutex_);
  if (from == kCall && kOptions[k].frozen && frozen_.load(Order::Relaxed))
    return POMP_ERR_STATE;
  if (!(this->*kOptions[k].set)(value))
    return POMP_ERR_LIMIT;
  sources_[k] = from;
  return POMP_OK;
}

namespace {
const char *sourceName(Settings::Source s) {
  return s == Settings::kEnv    ? "environment"
         : s == Settings::kCall ? "pomp_set_option"
                                : "default";
}
} // namespace

// OMP_DISPLAY_ENV: in OpenMP's format, each line followed by where the value
// comes from.
void Settings::freeze() {
  ScopedLock<Mutex> lock(optionMutex_);
  frozen_.store(1, Order::Relaxed);
  if (!displayEnv_ || displayed_.exchange(1))
    return;
  char v[64];
  fprintf(stderr, "OPENMP DISPLAY ENVIRONMENT BEGIN\n");
  fprintf(stderr, "  %-22s = '%s'\n", "_OPENMP", "pomp (onnx-mlir)");
  snprintf(v, sizeof(v), "'%d'", limit());
  fprintf(stderr, "  %-22s = %-12s [%s]\n", "OMP_THREAD_LIMIT", v,
      limitSource_ == kLimitEnv          ? "environment"
      : limitSource_ == kLimitNumThreads ? "from OMP_NUM_THREADS"
                                         : "pomp_open_pool fallback");
  for (int k = 0; k < kNumOptions; ++k) {
    (this->*kOptions[k].show)(v, sizeof(v));
    fprintf(stderr, "  %-22s = %-12s [%s%s]\n", kOptions[k].name, v,
        sourceName(sources_[k]),
        k == kOptMaxActive && sources_[k] == kDefault && nthreadsNested_
            ? ", from OMP_NUM_THREADS"
            : "");
  }
  if (displayEnv_ == 2) {
    fprintf(stderr, "  %-22s = '%d'\n", "[pomp] max threads", kMaxThreads);
    fprintf(stderr, "  %-22s = '%d'\n", "[pomp] cache line", kCacheLine);
    fprintf(stderr, "  %-22s = '%ld-%ld'\n", "[pomp] auto spin, us",
        kSpinFloorUs, spinMaxUs());
#ifdef POMP_USE_PTHREAD_KEY
    fprintf(stderr, "  %-22s = '%s'\n", "[pomp] thread slot", "pthread key");
#else
    fprintf(stderr, "  %-22s = '%s'\n", "[pomp] thread slot", "__thread");
#endif
#ifdef POMP_STATS
    fprintf(stderr, "  %-22s = '%s'\n", "[pomp] counters", "on");
#endif
  }
  fprintf(stderr, "OPENMP DISPLAY ENVIRONMENT END\n");
}

// Team sizes as used: clamped to the limit.
void Settings::showNumThreads(char *v, size_t n) const {
  snprintf(v, n, "'%d,%d'", numThreads(0), numThreads(1));
}

void Settings::showMaxActive(char *v, size_t n) const {
  snprintf(v, n, "'%d'", maxActive());
}

void Settings::showTreeMin(char *v, size_t n) const {
  snprintf(v, n, "'%d'", treeMin());
}

void Settings::showSpin(char *v, size_t n) const {
  if (spinAdaptive())
    snprintf(v, n, "'auto:%ld'", spinMaxUs());
  else
    snprintf(v, n, "'%ld'", spinUs());
}

// "n" or "n1,n2"; missing entries repeat the last one. Clamped to the limit
// once it is known (setLimit), or now if it is.
bool Settings::setNumThreads(const char *s) {
  int vals[kMaxActive] = {};
  int n = 0;
  const char *end;
  while (n < kMaxActive) {
    long v = parseInt(s, &end);
    if (v < 1)
      return false;
    vals[n++] = v > kMaxThreads ? kMaxThreads : int(v);
    if (*end != ',')
      break;
    s = end + 1;
  }
  if (*end && *end != ',')
    return false;
  for (int i = n; i < kMaxActive; ++i)
    vals[i] = vals[i - 1];
  // Under limitMutex_ too: setLimit reads envNthreads_.
  ScopedLock<Mutex> lock(limitMutex_);
  for (int i = 0; i < kMaxActive; ++i)
    envNthreads_[i] = vals[i];
  // As libomp: a list of more than one level implies nesting, unless
  // OMP_MAX_ACTIVE_LEVELS is set.
  nthreadsNested_ = n > 1;
  if (sources_[kOptMaxActive] == kDefault)
    maxActive_.store(nthreadsNested_ ? kMaxActive : 1, Order::Relaxed);
  if (int lim = limit())
    storeNthreads(lim);
  updateReported();
  return true;
}

// 1 or 2; 0 means 1 and larger values mean 2. Under limitMutex_ too: rule 2
// reads it (updateReported).
bool Settings::setMaxActive(const char *s) {
  long v = parseIntAlone(s);
  if (v < 0)
    return false;
  ScopedLock<Mutex> lock(limitMutex_);
  maxActive_.store(
      v < 1 ? 1 : (v > kMaxActive ? kMaxActive : int(v)), Order::Relaxed);
  updateReported();
  return true;
}

bool Settings::setTreeMin(const char *s) {
  long v = parseIntAlone(s);
  if (v < 0)
    return false;
  treeMin_.store(int(v), Order::Relaxed);
  return true;
}

// auto, auto:MAX, or a fixed number of us.
bool Settings::setSpin(const char *s) {
  long v;
  while (*s == ' ' || *s == '\t')
    ++s;
  if (!strncmp(s, "auto", 4)) {
    s += 4;
    long maxUs = kDefaultSpinMaxUs;
    if (*s == ':') {
      v = parseIntAlone(s + 1);
      if (v < 0)
        return false;
      maxUs = v;
    } else if (*s) {
      return false;
    }
    spinMaxUs_.store(maxUs, Order::Relaxed);
    spinUs_.store(-1, Order::Relaxed);
    return true;
  }
  v = parseIntAlone(s);
  if (v < 0)
    return false;
  spinUs_.store(v, Order::Relaxed);
  return true;
}

void Settings::setLimit(int lim, LimitSource from) {
  ScopedLock<Mutex> lock(limitMutex_);
  limitSource_ = from;
  storeNthreads(lim);
  limitSlots_.store(SlotMask::below(lim));
  limit_.store(lim);
  updateReported();
}

void Settings::storeNthreads(int lim) {
  for (int i = 0; i < kMaxActive; ++i)
    nthreads_[i].store(clampedEnvNthreads(i, lim));
}

// Under limitMutex_: the fixed limit, else rule 2, the product of the team
// sizes of the levels that may be active, else nothing.
void Settings::updateReported() {
  int lim = limit();
  if (lim) {
    for (int i = 0; i < kMaxActive; ++i)
      reportedNthreads_[i].store(numThreads(i), Order::Relaxed);
  } else if (envNthreads_[0]) {
    int levels = maxActive();
    long product = 1;
    for (int i = 0; i < levels && i < kMaxActive; ++i)
      product *= envNthreads_[i];
    lim = product > kMaxThreads ? kMaxThreads : int(product);
    for (int i = 0; i < kMaxActive; ++i)
      reportedNthreads_[i].store(clampedEnvNthreads(i, lim), Order::Relaxed);
  } else {
    for (int i = 0; i < kMaxActive; ++i)
      reportedNthreads_[i].store(0, Order::Relaxed);
  }
  reportedLimit_.store(lim, Order::Relaxed);
}

// The load first: once warned, a query writes nothing shared.
void Settings::warnNoLimit() {
  if (!noLimitSeen_.load(Order::Relaxed) && !noLimitSeen_.exchange(1))
    fprintf(stderr,
        "pomp: warning: omp_get_max_threads/omp_get_thread_limit return 1: "
        "no thread limit is known yet (OMP_THREAD_LIMIT and OMP_NUM_THREADS "
        "are unset or invalid, and no pomp_open_pool has given one); until "
        "one does, parallel regions run on one thread\n");
}
