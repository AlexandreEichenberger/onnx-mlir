# SPDX-License-Identifier: Apache-2.0

# Tests and benchmarks of pomp (src/Runtime/pomp), the OpenMP runtime that
# onnx-mlir builds as libompruntime.a when ONNX_MLIR_USE_POMP is ON.
#
# They exist when ONNX_MLIR_BUILD_POMP is ON, which ONNX_MLIR_USE_POMP turns
# on. With ONNX_MLIR_BUILD_POMP alone, pomp is built and tested but models
# still get LLVM's libomp as libompruntime.a. With both OFF, none of the
# targets below exist.
#
# Make targets
# ------------
# Tests (pass or fail):
#
#   make check-pomp          Quick tests, about 1 second. 24 tests at 4
#                            threads: OpenMP loops, nesting, barriers,
#                            critical, the host protocol, auto-open, and
#                            IRBuilder code. Also run by make check-unittest.
#
#   make check-pomp-all      All tests, a few minutes. The same programs, every
#                            scenario, at 1 to 17 threads and every barrier and
#                            spin setting: 2269 tests.
#
#   make check-pomp-tsan     Under ThreadSanitizer, about 30 seconds. pomp and
#                            the tests built with -fsanitize=thread, over a
#                            smaller matrix: 434 tests. Only where the compiler
#                            supports TSan.
#
#   make check-pomp-sweep    Exhaustive, a long time. Runs run_sweep.sh: the
#                            same tests at 1 to 64 threads, with more
#                            iterations.
#
# Benchmarks (print timings, never fail):
#
#   make bench-pomp          20 to 40 minutes. Runs run_bench.sh: a short test
#                            pass, then pomp's timings (fork/join, barriers,
#                            loops, nested teams), side by side with libomp's
#                            when libomp is found, then pomp_microbench. When
#                            libompruntime.a is libomp (ONNX_MLIR_BUILD_POMP
#                            without ONNX_MLIR_USE_POMP), it is the libomp.
#
#   make bench-pomp-micro    Runs pomp_microbench: the cost of atomics, cache
#                            line transfers and candidate fork/join designs on
#                            this machine. Uses no pomp. See MICROBENCH.md.
#
# Nothing here is specific to Z. On s390x, pomp_microbench is built with
# -march=native.
#
# Programs
# --------
#   pomp_test            OpenMP code (#pragma omp, compiled by clang) run on
#                        pomp. Needs clang.
#   pomp_host_test       The host protocol of POMP.md (opening and closing the
#                        pool, lending threads, fork, auto-open). Plain C.
#   pomp_irbuilder_test  Code from -fopenmp-enable-irbuilder, as MLIR emits it
#                        for models. Needs clang.
#   pomp_microbench      Plain C11 and pthreads.
#
# The tests link pomp libraries built for them with this build's flags. The
# scripts and pomp_microbench are built with -O2 whatever the build type.

if(NOT (ONNX_MLIR_BUILD_POMP AND COMMAND add_pomp_library))
  return()
endif()

include(ProcessorCount)
ProcessorCount(POMP_TEST_JOBS)
if(POMP_TEST_JOBS EQUAL 0)
  set(POMP_TEST_JOBS 1)
endif()

add_custom_target(pomp-tests)
set_target_properties(pomp-tests PROPERTIES FOLDER "Tests")
add_dependencies(unittest pomp-tests)

# ctest -L takes a regular expression: the quick tests have the labels
# pomp-quick and unittest, the others pomp-all; the ThreadSanitizer tests have
# pomp-tsan, and only check-pomp-tsan runs them.
add_custom_target(check-pomp
  COMMENT "Running the quick pomp tests"
  COMMAND "${CMAKE_CTEST_COMMAND}" -L "^pomp-quick$" --output-on-failure
    -C $<CONFIG> -j ${POMP_TEST_JOBS}
  VERBATIM
  USES_TERMINAL
  DEPENDS pomp-tests
  )
add_custom_target(check-pomp-all
  COMMENT "Running all the pomp tests"
  COMMAND "${CMAKE_CTEST_COMMAND}" -L "^pomp-" -LE "^pomp-tsan$"
    --output-on-failure -C $<CONFIG> -j ${POMP_TEST_JOBS}
  VERBATIM
  USES_TERMINAL
  DEPENDS pomp-tests
  )
set_target_properties(check-pomp check-pomp-all PROPERTIES
  FOLDER "Tests" EXCLUDE_FROM_DEFAULT_BUILD ON)

# The pomp libraries under test, built from pomp.cpp as libompruntime.a is,
# but each with the configuration a test needs whatever ONNX_MLIR_POMP_AUTO_OPEN
# and POMP_USE_PTHREAD_KEY are: the host protocol tests lend their own threads
# and expect no pool opened by pomp, except the `auto` scenario.
#   tls  : __thread slot, no auto-open (libompruntime.a on z/OS)
#   key  : pthread-key slot, no auto-open
#   auto : __thread slot, auto-open (libompruntime.a elsewhere)
#   stats: __thread slot, no auto-open, with pomp's counters (POMP_STATS), for
#          the host tests that check them (Root reuse)
set(POMP_TEST_VARIANTS tls key)
add_pomp_library(pomp_tls)
add_pomp_library(pomp_key POMP_USE_PTHREAD_KEY)
add_pomp_library(pomp_auto POMP_AUTO_OPEN=1)
add_pomp_library(pomp_stats POMP_STATS)
set_target_properties(pomp_tls pomp_key pomp_auto pomp_stats PROPERTIES
  EXCLUDE_FROM_ALL TRUE)

# The tests are C programs, linked with the C driver and without any C++
# library: a C++ runtime symbol that pomp would need is a link error. Built by
# pomp-tests, or by the target given after `lib`.
function(add_pomp_test_executable name source lib)
  add_executable(${name} ${source})
  target_include_directories(${name} PRIVATE
    ${ONNX_MLIR_SRC_ROOT}/src/Runtime/pomp
    ${ONNX_MLIR_SRC_ROOT}/src/Runtime/pomp/include)
  target_link_libraries(${name} PRIVATE ${lib})
  set_target_properties(${name} PROPERTIES
    LINKER_LANGUAGE C
    EXCLUDE_FROM_ALL TRUE
    FOLDER "Tests")
  if(ARGC GREATER 3)
    add_dependencies(${ARGV3} ${name})
  else()
    add_dependencies(pomp-tests ${name})
  endif()
endfunction()

# Host protocol scenarios (POMP.md): plain C, no OpenMP compiler needed.
foreach(v tls key auto stats)
  add_pomp_test_executable(pomp_host_test_${v} pomp_host_test.c pomp_${v})
endforeach()
# The counters must be there (see roots_allocated).
target_compile_definitions(pomp_host_test_stats PRIVATE POMP_TEST_STATS)

# pomp_test and pomp_irbuilder_test need OpenMP pragmas compiled by clang,
# which calls __kmpc_* entry points, with pomp's omp.h. Apple's clang has no
# -fopenmp driver option, but its compiler has. Other compilers (gcc calls
# GOMP_* entry points) skip these tests.
include(CheckCSourceCompiles)
if(CMAKE_C_COMPILER_ID STREQUAL "AppleClang")
  set(POMP_OPENMP_FLAGS -Xclang -fopenmp)
  set(POMP_IRBUILDER_FLAGS -Xclang -fopenmp-enable-irbuilder)
elseif(CMAKE_C_COMPILER_ID MATCHES "Clang")
  set(POMP_OPENMP_FLAGS -fopenmp)
  set(POMP_IRBUILDER_FLAGS -fopenmp-enable-irbuilder)
endif()
if(POMP_OPENMP_FLAGS)
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
  list(JOIN POMP_OPENMP_FLAGS " " CMAKE_REQUIRED_FLAGS)
  check_c_source_compiles("int main(void) { return 0; }" POMP_HAVE_OPENMP_FLAGS)
  list(JOIN POMP_IRBUILDER_FLAGS " " irbuilder)
  string(APPEND CMAKE_REQUIRED_FLAGS " ${irbuilder}")
  check_c_source_compiles("int main(void) { return 0; }"
    POMP_HAVE_IRBUILDER_FLAGS)
  unset(CMAKE_REQUIRED_FLAGS)
  unset(CMAKE_TRY_COMPILE_TARGET_TYPE)
endif()
set(POMP_TEST_OPENMP OFF)
if(POMP_HAVE_OPENMP_FLAGS)
  set(POMP_TEST_OPENMP ON)
  list(JOIN POMP_OPENMP_FLAGS " " POMP_OPENMP_FLAGS_STRING)
  list(JOIN POMP_IRBUILDER_FLAGS " " POMP_IRBUILDER_FLAGS_STRING)
  foreach(v ${POMP_TEST_VARIANTS})
    add_pomp_test_executable(pomp_test_${v} pomp_test.c pomp_${v})
    target_compile_options(pomp_test_${v} PRIVATE
      "SHELL:${POMP_OPENMP_FLAGS_STRING}")
    target_compile_definitions(pomp_test_${v} PRIVATE POMP)
  endforeach()
  if(POMP_HAVE_IRBUILDER_FLAGS)
    foreach(v ${POMP_TEST_VARIANTS})
      add_pomp_test_executable(pomp_irbuilder_test_${v}
        pomp_irbuilder_test.c pomp_${v})
      target_compile_options(pomp_irbuilder_test_${v} PRIVATE
        "SHELL:${POMP_OPENMP_FLAGS_STRING} ${POMP_IRBUILDER_FLAGS_STRING}")
    endforeach()
  endif()
else()
  message(STATUS "pomp tests               : no OpenMP pragma tests (needs clang)")
endif()

# add_pomp_test(name label exe [ENV var=value...] [ARGS args...])
#   Runs exe args with only the given pomp and OpenMP variables set: those of
#   the caller's environment are unset. A test fails if it exits nonzero, or
#   prints a nonzero `bad` or `errors` count, `short teams`, BAD, or a
#   ThreadSanitizer report.
set(POMP_ENV_VARS OMP_THREAD_LIMIT OMP_NUM_THREADS OMP_MAX_ACTIVE_LEVELS
  POMP_SPIN POMP_TREE_BARRIER POMP_TEST_CPUS TSAN_OPTIONS)
function(add_pomp_test name label exe)
  cmake_parse_arguments(T "" "" "ENV;ARGS" ${ARGN})
  if(NOT TARGET ${exe})
    return()
  endif()
  set(env)
  foreach(var ${POMP_ENV_VARS})
    list(APPEND env "${var}=unset:")
  endforeach()
  set(procs 1)
  foreach(e ${T_ENV})
    # Split at the first `=` only: a value may hold more (TSAN_OPTIONS=a=0).
    string(FIND "${e}" "=" eq)
    string(SUBSTRING "${e}" 0 ${eq} e_var)
    math(EXPR eq "${eq} + 1")
    string(SUBSTRING "${e}" ${eq} -1 e_val)
    set(e_set "${e_var}=set:${e_val}")
    list(APPEND env "${e_set}")
    if(e MATCHES "^OMP_THREAD_LIMIT=([0-9]+)$")
      set(procs ${CMAKE_MATCH_1})
    endif()
  endforeach()
  if(label STREQUAL "pomp-quick")
    set(labels pomp-quick unittest)
  else()
    set(labels ${label})
  endif()
  add_test(NAME pomp.${name} COMMAND ${exe} ${T_ARGS})
  set_tests_properties(pomp.${name} PROPERTIES
    LABELS "${labels}"
    ENVIRONMENT_MODIFICATION "${env}"
    PROCESSORS ${procs}
    TIMEOUT 600
    FAIL_REGULAR_EXPRESSION
      "bad [1-9]|errors [1-9]|short teams [1-9]|BAD|WARNING: ThreadSanitizer")
endfunction()

# The quick tests: a few of each kind, at limit 4 and the default settings,
# each well under a second.
set(L4 OMP_THREAD_LIMIT=4)
set(L4A2 ${L4} OMP_MAX_ACTIVE_LEVELS=2)
foreach(v ${POMP_TEST_VARIANTS})
  set(q pomp-quick)
  set(t pomp_test_${v})
  set(h pomp_host_test_${v})
  add_pomp_test(${v}.static ${q} ${t} ENV ${L4} ARGS static)
  add_pomp_test(${v}.kmpcloop ${q} ${t} ENV ${L4} ARGS kmpcloop)
  add_pomp_test(${v}.host.reuse ${q} ${h} ENV ${L4} ARGS reuse)
  if(NOT v STREQUAL "tls")
    continue()
  endif()
  add_pomp_test(${v}.nested ${q} ${t} ENV ${L4} ARGS nested)
  add_pomp_test(${v}.stress ${q} ${t} ENV ${L4} POMP_SPIN=0 ARGS stress 2000)
  add_pomp_test(${v}.barriers ${q} ${t} ENV ${L4} ARGS barriers 500)
  add_pomp_test(${v}.critical ${q} ${t} ENV ${L4} ARGS critical 200)
  add_pomp_test(${v}.cycles ${q} ${t} ENV ${L4} ARGS cycles 50)
  add_pomp_test(${v}.a2.nested ${q} ${t} ENV ${L4A2} ARGS nested)
  add_pomp_test(${v}.a2.barriers2 ${q} ${t} ENV ${L4A2} ARGS barriers2 250)
  add_pomp_test(${v}.a2.lockstep ${q} ${t} ENV ${L4A2} ARGS lockstep 250)
  add_pomp_test(${v}.irbuilder ${q} pomp_irbuilder_test_${v} ENV ${L4})
  add_pomp_test(${v}.host.server ${q} ${h} ENV ${L4} ARGS server)
  add_pomp_test(${v}.host.errors ${q} ${h} ENV ${L4} ARGS errors)
  add_pomp_test(${v}.host.tworoots ${q} ${h} ENV ${L4} ARGS tworoots)
  add_pomp_test(${v}.host.late ${q} ${h} ENV ${L4} ARGS late)
  add_pomp_test(${v}.host.fork ${q} ${h} ENV ${L4} POMP_SPIN=0 ARGS fork 5)
  add_pomp_test(${v}.host.forklocks ${q} ${h} ENV ${L4} ARGS forklocks 20)
  add_pomp_test(${v}.host.nolimit ${q} ${h} ENV POMP_SPIN=0 ARGS nolimit 20 4)
endforeach()
add_pomp_test(auto.host.auto pomp-quick pomp_host_test_auto ENV ${L4} ARGS auto)
# Root reuse, counted.
add_pomp_test(stats.host.rootchurn pomp-quick pomp_host_test_stats
  ENV ${L4} ARGS rootchurn)
add_pomp_test(stats.host.latepost pomp-quick pomp_host_test_stats
  ENV ${L4} POMP_SPIN=0 ARGS latepost 20)

# All the tests: those of run_sweep.sh, over a smaller matrix and with fewer
# regions. Each configuration is named <variant>.L<limit>.tb<tree barrier>.
# s<spin>, and each test in it <configuration>.<test>.
set(POMP_ALL_LIMITS 1 2 3 4 8 17)
set(POMP_ALL_SHAPES 2x2 2x8 4x4 3x5 8x2)
set(N 2000)
math(EXPR N4 "${N} / 4")
math(EXPR N8 "${N} / 8")
foreach(v ${POMP_TEST_VARIANTS})
  set(t pomp_test_${v})
  set(h pomp_host_test_${v})
  # The pthread-key variant changes only how a thread finds its slot: fewer
  # configurations.
  if(v STREQUAL "tls")
    set(tbs 2 5 65)
  else()
    set(tbs 5)
  endif()
  foreach(L ${POMP_ALL_LIMITS})
    foreach(tb ${tbs})
      foreach(s 0 200000 auto)
        set(c ${v}.L${L}.tb${tb}.s${s})
        set(E OMP_THREAD_LIMIT=${L} POMP_SPIN=${s} POMP_TREE_BARRIER=${tb})
        set(A1 ${E} OMP_MAX_ACTIVE_LEVELS=1)
        set(A2 ${E} OMP_MAX_ACTIVE_LEVELS=2)
        set(a pomp-all)
        # 1 active level.
        add_pomp_test(${c}.static ${a} ${t} ENV ${E} ARGS static)
        add_pomp_test(${c}.kmpcloop ${a} ${t} ENV ${E} ARGS kmpcloop)
        add_pomp_test(${c}.nested ${a} ${t} ENV ${A1} ARGS nested)
        add_pomp_test(${c}.stress ${a} ${t} ENV ${E} ARGS stress ${N})
        add_pomp_test(${c}.barriers ${a} ${t} ENV ${E} ARGS barriers ${N4})
        add_pomp_test(${c}.critical ${a} ${t} ENV ${E} ARGS critical ${N4})
        add_pomp_test(${c}.cycles ${a} ${t} ENV ${E} ARGS cycles 100)
        add_pomp_test(${c}.irbuilder ${a} pomp_irbuilder_test_${v} ENV ${E})
        # 2 active levels.
        add_pomp_test(${c}.a2.nested ${a} ${t} ENV ${A2} ARGS nested)
        add_pomp_test(${c}.n44.nested ${a} ${t}
          ENV ${E} OMP_NUM_THREADS=4,4 ARGS nested)
        add_pomp_test(${c}.a2.stress ${a} ${t} ENV ${A2} ARGS stress ${N4})
        add_pomp_test(${c}.a2.barriers2 ${a} ${t}
          ENV ${A2} ARGS barriers2 ${N8})
        if(L GREATER_EQUAL 3)
          add_pomp_test(${c}.a2.lockstep ${a} ${t}
            ENV ${A2} ARGS lockstep ${N8})
        endif()
        foreach(sh ${POMP_ALL_SHAPES})
          string(REPLACE "x" ";" n12 ${sh})
          list(GET n12 0 n1)
          list(GET n12 1 n2)
          math(EXPR team "${n1} * ${n2}")
          if(team LESS_EQUAL L)
            add_pomp_test(${c}.a2.nestbench.${sh} ${a} ${t}
              ENV ${A2} ARGS nestbench 1000 ${n1} ${n2})
          endif()
        endforeach()
        add_pomp_test(${c}.a2.host.nest ${a} ${h} ENV ${A2} ARGS nest)
        add_pomp_test(${c}.a2.host.steal ${a} ${h} ENV ${A2} ARGS steal ${N4})
        # Host protocol. late and swap assume a slot 1 exists.
        foreach(sc fresh reuse server overlap errors tworoots rootchurn
            pushfirst openrace)
          add_pomp_test(${c}.host.${sc} ${a} ${h} ENV ${E} ARGS ${sc})
        endforeach()
        if(L GREATER_EQUAL 2)
          add_pomp_test(${c}.host.late ${a} ${h} ENV ${E} ARGS late)
          add_pomp_test(${c}.host.adopt ${a} ${h} ENV ${E} ARGS adopt 20)
          add_pomp_test(${c}.host.fork ${a} ${h} ENV ${E} ARGS fork 10)
        endif()
        if(L GREATER_EQUAL 3)
          add_pomp_test(${c}.host.swap ${a} ${h} ENV ${E} ARGS swap)
        endif()
        if(s STREQUAL "0")
          add_pomp_test(${c}.host.sleepers ${a} ${h} ENV ${E} ARGS sleepers)
          add_pomp_test(${c}.host.sleepjoin ${a} ${h} ENV ${E} ARGS sleepjoin)
          add_pomp_test(${c}.host.rejoin ${a} ${h} ENV ${E} ARGS rejoin 20)
          add_pomp_test(${c}.host.latepost ${a} ${h} ENV ${E} ARGS latepost 100)
        endif()
      endforeach()
    endforeach()
    # No OMP_THREAD_LIMIT: the limit, and the descriptors, come from a call.
    set(c ${v}.L${L})
    set(S0 POMP_SPIN=0)
    add_pomp_test(${c}.host.nolimit pomp-all ${h} ENV ${S0} ARGS nolimit 20 ${L})
    add_pomp_test(${c}.host.pthreads pomp-all ${h} ARGS pthreads 100 ${L})
    add_pomp_test(${c}.s0.host.pthreads pomp-all ${h}
      ENV ${S0} ARGS pthreads 100 ${L})
    add_pomp_test(${c}.host.fewer pomp-all ${h} ARGS fewer 100 ${L})
    add_pomp_test(${c}.host.freeze pomp-all ${h} ARGS freeze 50 ${L})
    add_pomp_test(${c}.host.lateopen pomp-all ${h} ENV ${S0} ARGS lateopen ${L})
    add_pomp_test(${c}.a2.host.lateopen pomp-all ${h}
      ENV ${S0} OMP_MAX_ACTIVE_LEVELS=2 ARGS lateopen ${L})
    add_pomp_test(${c}.host.options pomp-all ${h} ARGS options ${L})
    # Not under TSan: the children start threads after a fork of a process
    # with threads, which TSan does not support.
    add_pomp_test(${c}.host.forklocks pomp-all ${h}
      ENV OMP_THREAD_LIMIT=${L} ARGS forklocks 100)
    add_pomp_test(${c}.n3.host.options pomp-all ${h}
      ENV OMP_NUM_THREADS=3 POMP_SPIN=7 ARGS options ${L})
  endforeach()
endforeach()
# Auto-open: with a limit, and exiting inside a team; without one.
foreach(L ${POMP_ALL_LIMITS})
  set(h pomp_host_test_auto)
  add_pomp_test(auto.L${L}.host.auto pomp-all ${h}
    ENV OMP_THREAD_LIMIT=${L} ARGS auto)
  add_pomp_test(auto.L${L}.host.auto.exit pomp-all ${h}
    ENV OMP_THREAD_LIMIT=${L} POMP_SPIN=0 ARGS auto exit)
endforeach()
add_pomp_test(auto.nolimit.host.auto pomp-all pomp_host_test_auto ARGS auto)
# Root reuse, counted, at every limit (limit 1 has no pool thread: the roots'
# regions run alone, and still take and return Roots).
foreach(L ${POMP_ALL_LIMITS})
  set(h pomp_host_test_stats)
  add_pomp_test(stats.L${L}.host.rootchurn pomp-all ${h}
    ENV OMP_THREAD_LIMIT=${L} ARGS rootchurn)
  add_pomp_test(stats.L${L}.s0.host.latepost pomp-all ${h}
    ENV OMP_THREAD_LIMIT=${L} POMP_SPIN=0 ARGS latepost 100)
endforeach()

# ThreadSanitizer: pomp, and the tests, built with -fsanitize=thread, over a
# smaller matrix than pomp-all (TSan runs 5 to 15 times slower): both barrier
# kinds, sleeping, adaptive and spinning waits, at 1 and 2 active levels, every
# host scenario. Spinning matters: a wait that sleeps synchronizes through the
# post's mutex and the sleeper bits, which hides a missing release or acquire
# (POMP_SPIN=200000 spins in every wait, whatever TSan's slowdown does to the
# adaptive spin; pragma tests only, as long spins make host scenarios slow). pomp's atomics are __atomic builtins and its locks pthread's, which
# TSan understands, so any report is a race. `make check-pomp-tsan`; not part
# of check-pomp nor check-pomp-all. Needs a compiler and target with TSan
# (clang on x86_64, aarch64, Apple silicon).
set(CMAKE_REQUIRED_FLAGS -fsanitize=thread)
set(CMAKE_REQUIRED_LINK_OPTIONS -fsanitize=thread)
check_c_source_compiles("int main(void) { return 0; }" POMP_HAVE_TSAN)
unset(CMAKE_REQUIRED_FLAGS)
unset(CMAKE_REQUIRED_LINK_OPTIONS)
if(POMP_HAVE_TSAN)
  add_custom_target(pomp-tsan-tests)
  set_target_properties(pomp-tsan-tests PROPERTIES FOLDER "Tests")
  add_custom_target(check-pomp-tsan
    COMMENT "Running the pomp tests under ThreadSanitizer"
    COMMAND "${CMAKE_CTEST_COMMAND}" -L "^pomp-tsan$" --output-on-failure
      -C $<CONFIG> -j ${POMP_TEST_JOBS}
    VERBATIM
    USES_TERMINAL
    DEPENDS pomp-tsan-tests
    )
  set_target_properties(check-pomp-tsan PROPERTIES
    FOLDER "Tests" EXCLUDE_FROM_DEFAULT_BUILD ON)
  set(tsan -fsanitize=thread -g)
  add_pomp_library(pomp_tsan)
  add_pomp_library(pomp_tsan_auto POMP_AUTO_OPEN=1)
  foreach(lib pomp_tsan pomp_tsan_auto)
    target_compile_options(${lib} PRIVATE ${tsan})
    target_link_options(${lib} PUBLIC -fsanitize=thread)
    set_target_properties(${lib} PROPERTIES EXCLUDE_FROM_ALL TRUE)
  endforeach()
  add_pomp_test_executable(pomp_host_test_tsan pomp_host_test.c pomp_tsan
    pomp-tsan-tests)
  add_pomp_test_executable(pomp_host_test_tsan_auto pomp_host_test.c
    pomp_tsan_auto pomp-tsan-tests)
  set(tsan_exes pomp_host_test_tsan pomp_host_test_tsan_auto)
  if(POMP_TEST_OPENMP)
    add_pomp_test_executable(pomp_test_tsan pomp_test.c pomp_tsan
      pomp-tsan-tests)
    target_compile_options(pomp_test_tsan PRIVATE
      "SHELL:${POMP_OPENMP_FLAGS_STRING}")
    target_compile_definitions(pomp_test_tsan PRIVATE POMP)
    list(APPEND tsan_exes pomp_test_tsan)
    if(POMP_HAVE_IRBUILDER_FLAGS)
      add_pomp_test_executable(pomp_irbuilder_test_tsan pomp_irbuilder_test.c
        pomp_tsan pomp-tsan-tests)
      target_compile_options(pomp_irbuilder_test_tsan PRIVATE
        "SHELL:${POMP_OPENMP_FLAGS_STRING} ${POMP_IRBUILDER_FLAGS_STRING}")
      list(APPEND tsan_exes pomp_irbuilder_test_tsan)
    endif()
  endif()
  foreach(exe ${tsan_exes})
    target_compile_options(${exe} PRIVATE ${tsan})
  endforeach()

  set(z pomp-tsan)
  set(t pomp_test_tsan)
  set(h pomp_host_test_tsan)
  set(n 400)
  foreach(L 2 4 8)
    foreach(tb 2 65)
      foreach(s 0 auto 200000)
        set(c tsan.L${L}.tb${tb}.s${s})
        set(E OMP_THREAD_LIMIT=${L} POMP_SPIN=${s} POMP_TREE_BARRIER=${tb})
        set(A2 ${E} OMP_MAX_ACTIVE_LEVELS=2)
        foreach(sc static kmpcloop nested)
          add_pomp_test(${c}.${sc} ${z} ${t} ENV ${E} ARGS ${sc})
        endforeach()
        foreach(sc stress barriers critical)
          add_pomp_test(${c}.${sc} ${z} ${t} ENV ${E} ARGS ${sc} ${n})
        endforeach()
        add_pomp_test(${c}.cycles ${z} ${t} ENV ${E} ARGS cycles 20)
        add_pomp_test(${c}.irbuilder ${z} pomp_irbuilder_test_tsan ENV ${E})
        add_pomp_test(${c}.a2.nested ${z} ${t} ENV ${A2} ARGS nested)
        add_pomp_test(${c}.a2.stress ${z} ${t} ENV ${A2} ARGS stress ${n})
        add_pomp_test(${c}.a2.barriers2 ${z} ${t} ENV ${A2} ARGS barriers2 100)
        if(L GREATER_EQUAL 3)
          add_pomp_test(${c}.a2.lockstep ${z} ${t} ENV ${A2} ARGS lockstep 100)
        endif()
        if(s STREQUAL "200000")
          continue()
        endif()
        add_pomp_test(${c}.a2.host.nest ${z} ${h} ENV ${A2} ARGS nest 20)
        add_pomp_test(${c}.a2.host.steal ${z} ${h} ENV ${A2} ARGS steal 50)
        foreach(sc fresh reuse server late overlap errors tworoots rootchurn
            pushfirst openrace)
          add_pomp_test(${c}.host.${sc} ${z} ${h} ENV ${E} ARGS ${sc} 20)
        endforeach()
        add_pomp_test(${c}.host.adopt ${z} ${h} ENV ${E} ARGS adopt 10)
        add_pomp_test(${c}.host.fork ${z} ${h} ENV ${E} ARGS fork 3)
        if(L GREATER_EQUAL 3)
          add_pomp_test(${c}.host.swap ${z} ${h} ENV ${E} ARGS swap 20)
        endif()
        if(s STREQUAL "0")
          foreach(sc sleepers sleepjoin rejoin latepost)
            add_pomp_test(${c}.host.${sc} ${z} ${h} ENV ${E} ARGS ${sc} 20)
          endforeach()
        endif()
      endforeach()
    endforeach()
    # No OMP_THREAD_LIMIT: the limit, and the descriptors, come from a call.
    set(c tsan.L${L})
    foreach(sc nolimit pthreads fewer freeze)
      add_pomp_test(${c}.host.${sc} ${z} ${h}
        ENV POMP_SPIN=0 ARGS ${sc} 20 ${L})
    endforeach()
    foreach(sc lateopen options)
      add_pomp_test(${c}.host.${sc} ${z} ${h} ENV POMP_SPIN=0 ARGS ${sc} ${L})
    endforeach()
    # Auto-open. `exit` leaves its root thread running by design: no leak
    # report for it.
    set(ha pomp_host_test_tsan_auto)
    add_pomp_test(${c}.host.auto ${z} ${ha} ENV OMP_THREAD_LIMIT=${L} ARGS auto)
    add_pomp_test(${c}.host.auto.exit ${z} ${ha}
      ENV OMP_THREAD_LIMIT=${L} POMP_SPIN=0 TSAN_OPTIONS=report_thread_leaks=0
      ARGS auto exit)
  endforeach()
endif()

# run_sweep.sh, with this build's C compiler (which compiles pomp.cpp as C++,
# as CMake does) and OpenMP flags.
if(POMP_TEST_OPENMP)
  add_custom_target(check-pomp-sweep
    COMMENT "Running test/pomp/run_sweep.sh"
    COMMAND ${CMAKE_COMMAND} -E env
      CC=${CMAKE_C_COMPILER} CXX=${CMAKE_C_COMPILER} "OMPFLAGS=${POMP_OPENMP_FLAGS_STRING}"
      ${CMAKE_CURRENT_SOURCE_DIR}/run_sweep.sh
      ${CMAKE_CURRENT_BINARY_DIR}/build-sweep
    VERBATIM
  USES_TERMINAL
    )
  set_target_properties(check-pomp-sweep PROPERTIES
    FOLDER "Tests" EXCLUDE_FROM_DEFAULT_BUILD ON)
endif()

# The benchmarks.
if(POMP_TEST_OPENMP)
  # When libompruntime.a is LLVM's libomp, compare pomp with it.
  set(bench_env)
  set(bench_deps)
  if(NOT ONNX_MLIR_USE_POMP AND TARGET ompruntime)
    set(omplibs ${ONNX_MLIR_LIBRARY_PATH}/libompruntime.a)
    foreach(lib ${CMAKE_DL_LIBS})
      string(APPEND omplibs " -l${lib}")
    endforeach()
    set(bench_env "OMPLIBS=${omplibs}")
    if(LIBOMP_INCLUDE_DIR)
      list(APPEND bench_env "LIBOMP_CFLAGS=-I${LIBOMP_INCLUDE_DIR}")
    endif()
    set(bench_deps ompruntime)
  endif()
  add_custom_target(bench-pomp
    COMMENT "Running test/pomp/run_bench.sh"
    COMMAND ${CMAKE_COMMAND} -E env
      CC=${CMAKE_C_COMPILER} CXX=${CMAKE_C_COMPILER}
      "OMPFLAGS=${POMP_OPENMP_FLAGS_STRING}" ${bench_env}
      ${CMAKE_CURRENT_SOURCE_DIR}/run_bench.sh
      ${CMAKE_CURRENT_BINARY_DIR}/build-bench
    VERBATIM
    USES_TERMINAL
    )
  if(bench_deps)
    add_dependencies(bench-pomp ${bench_deps})
  endif()
  set_target_properties(bench-pomp PROPERTIES
    FOLDER "Tests" EXCLUDE_FROM_DEFAULT_BUILD ON)
endif()

# pomp_microbench is timed, so it is optimized whatever the build type; on Z,
# -march=native gives single-instruction interlocked atomics.
add_executable(pomp_microbench pomp_microbench.c)
target_compile_options(pomp_microbench PRIVATE -O2)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "s390x")
  target_compile_options(pomp_microbench PRIVATE -march=native)
endif()
find_package(Threads REQUIRED)
target_link_libraries(pomp_microbench PRIVATE Threads::Threads)
set_target_properties(pomp_microbench PROPERTIES
  EXCLUDE_FROM_ALL TRUE FOLDER "Tests")
add_custom_target(bench-pomp-micro
  COMMENT "Running pomp_microbench"
  COMMAND pomp_microbench
  VERBATIM
  USES_TERMINAL
  DEPENDS pomp_microbench
  )
set_target_properties(bench-pomp-micro PROPERTIES
  FOLDER "Tests" EXCLUDE_FROM_DEFAULT_BUILD ON)
