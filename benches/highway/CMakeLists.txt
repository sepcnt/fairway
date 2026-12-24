cmake_minimum_required(VERSION 3.16)
project(fairway_highway_adapter LANGUAGES C CXX)
if(NOT IS_DIRECTORY "${HIGHWAY_SOURCE}/hwy")
  message(FATAL_ERROR "Pass the pinned Highway checkout as HIGHWAY_SOURCE")
endif()
# Respect explicit launchers, including an intentionally empty one.
if(NOT DEFINED CMAKE_CXX_COMPILER_LAUNCHER AND CMAKE_GENERATOR MATCHES "Ninja|Makefiles"
    AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
  find_program(FAIRWAY_CCACHE ccache)
  if(FAIRWAY_CCACHE)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${FAIRWAY_CCACHE}")
    # Normalize generated-header paths only, so a second build tree can
    # reuse objects without ignoring header contents or changing source paths.
    if(NOT DEFINED ENV{CCACHE_BASEDIR} AND NOT CMAKE_CURRENT_BINARY_DIR STREQUAL "/")
      list(PREPEND CMAKE_CXX_COMPILER_LAUNCHER "${CMAKE_COMMAND}" -E env
        "CCACHE_BASEDIR=${CMAKE_CURRENT_BINARY_DIR}")
    endif()
  endif()
endif()

foreach(component TESTS EXAMPLES INSTALL CONTRIB IO LIST_TARGETS)
  set(HWY_ENABLE_${component} OFF CACHE BOOL "" FORCE)
endforeach()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_subdirectory("${HIGHWAY_SOURCE}" highway EXCLUDE_FROM_ALL)
set(hwy_src "${HIGHWAY_SOURCE}/hwy")
file(GLOB SORT_SOURCES CONFIGURE_DEPENDS
  "${hwy_src}/contrib/sort/vqsort*.cc"
  "${hwy_src}/contrib/sort/vqargsort*.cc")
find_package(Threads REQUIRED)
set(src "${CMAKE_CURRENT_SOURCE_DIR}")
set(bin "${CMAKE_CURRENT_BINARY_DIR}")
set(pool "${hwy_src}/contrib/thread_pool/thread_pool.cc" "${hwy_src}/contrib/thread_pool/topology.cc")

# Keep the pinned bodies verbatim and track their source for regeneration.
function(read_pinned path)
  set(path "${hwy_src}/${path}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
  file(READ "${path}" text)
  set(pinned "${text}" PARENT_SCOPE)
endfunction()

function(extract begin end_marker output)
  string(FIND "${pinned}" "${begin}" start)
  string(SUBSTRING "${pinned}" ${start} -1 tail)
  string(FIND "${tail}" "${end_marker}" end)
  string(SUBSTRING "${tail}" 0 ${end} body)
  file(GENERATE OUTPUT "${bin}/${output}" CONTENT "${body}${ARGN}")
endfunction()

function(fragment begin end_marker output)
  extract("${begin}" "${end_marker}" "${output}" "\n")
endfunction()

function(fixture target)
  cmake_parse_arguments(F "BINARY_ONLY;STOCK;STANDALONE" "" "SOURCES;LIBS" ${ARGN})
  add_library(${target} SHARED ${F_SOURCES})
  if(NOT F_BINARY_ONLY)
    target_include_directories(${target} PRIVATE "${src}")
  endif()
  target_include_directories(${target} PRIVATE "${bin}")
  target_compile_features(${target} PRIVATE cxx_std_17)
  if(F_STOCK)
    target_compile_options(${target} PRIVATE ${stock_flags})
  endif()
  if(F_STANDALONE)
    target_compile_definitions(${target} PRIVATE HWY_TEST_STANDALONE=1)
  endif()
  target_link_libraries(${target} PRIVATE ${F_LIBS})
  set_target_properties(${target} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endfunction()

read_pinned(contrib/base64/base64_test.cc)
fragment("std::string ScalarEncode(" "\n}  // namespace" pinned_base64_cases.inc)
fixture(fairway_base64_fixture STANDALONE SOURCES base64-fixture.cc "${hwy_src}/tests/test_util.cc" LIBS hwy)

read_pinned(contrib/bit_pack/bit_pack_test.cc)
fragment("template <size_t kBits, typename T>\nT Random(" "\ntemplate <typename T>\nclass Checker" pinned_bit_pack_random.inc)
fixture(fairway_bit_pack_fixture SOURCES bit-pack-fixture.cc LIBS hwy)

read_pinned(contrib/sort/bench_parallel.cc)
extract("class ThreadPool {" "void BenchParallel() {" pinned_stock_worker.inc)
read_pinned(contrib/sort/bench_sort.cc)
extract("enum class BenchmarkModes {" "HWY_NOINLINE void BenchAllSort()" pinned_sort_sizes.inc)
read_pinned(contrib/hash/hash_bench.cc)
string(REGEX MATCH "const size_t kNumKeys = [0-9]+;" pinned_int_hash_count "${pinned}")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/pinned_int_hash_count.inc" CONTENT "${pinned_int_hash_count}\n")
fixture(fairway_integer_hash_fixture SOURCES int-hash-fixture.cc LIBS hwy Threads::Threads)
fixture(fairway_highway SOURCES sort.cc input.cc warm.cc cold.cc stock-single.cc micro.cc
  ${SORT_SOURCES} LIBS hwy Threads::Threads)

# Do not fork the suite. The upstream .cc file is compiled in place. Only
# workload API names are bound to the Rust verification shim.
set(FAIRWAY_ORIGINAL_TEST_LIB "" CACHE FILEPATH "fairway-highway-sort-shim static library")
if(FAIRWAY_ORIGINAL_TEST_LIB)
  add_executable(upstream_sort_test_on_fairway
    "${hwy_src}/contrib/sort/sort_test.cc"
    "${hwy_src}/tests/test_util.cc"
    "${hwy_src}/contrib/thread_pool/thread_pool.cc"
    "${hwy_src}/contrib/thread_pool/topology.cc"
    original-test-shim.cc)
  target_compile_features(upstream_sort_test_on_fairway PRIVATE cxx_std_17)
  target_compile_definitions(upstream_sort_test_on_fairway PRIVATE
    HWY_TEST_STANDALONE=1 VQSort=FairwayVQSort VQSelect=FairwayVQSelect
    VQPartialSort=FairwayVQPartialSort)
  target_link_libraries(upstream_sort_test_on_fairway PRIVATE fairway_highway hwy
    "${FAIRWAY_ORIGINAL_TEST_LIB}" Threads::Threads ${CMAKE_DL_LIBS} m)

  add_executable(upstream_argsort_test_on_fairway
    "${hwy_src}/contrib/sort/argsort_test.cc"
    "${hwy_src}/tests/test_util.cc" original-arg-test-shim.cc)
  target_include_directories(upstream_argsort_test_on_fairway BEFORE PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/original-test-overlay")
  target_compile_features(upstream_argsort_test_on_fairway PRIVATE cxx_std_17)
  target_compile_definitions(upstream_argsort_test_on_fairway PRIVATE
    HWY_TEST_STANDALONE=1 ArgSortErased=FairwayArgSortErased
    ArgSelectErased=FairwayArgSelectErased ArgPartialSortErased=FairwayArgPartialSortErased)
  target_link_libraries(upstream_argsort_test_on_fairway PRIVATE fairway_highway hwy
    "${FAIRWAY_ORIGINAL_TEST_LIB}" Threads::Threads ${CMAKE_DL_LIBS} m)
endif()

function(extract_btree_group input begin end_marker output)
  read_pinned("contrib/btree/${input}")
  fragment("${begin}" "${end_marker}" "${output}")
endfunction()

set(FAIRWAY_ORIGINAL_BTREE_LIB "" CACHE FILEPATH "fairway-highway-btree-shim static library")
if(FAIRWAY_ORIGINAL_BTREE_LIB)
  # Stage the original functions verbatim, without pulling in unported
  # external-arena / mutable-reference tests from their translation units.
  extract_btree_group(btree_set_test.cc
    "template <typename SignedKeyT>\nvoid VerifySignedSetBoundaries" "\n}  // namespace\n" pinned_btree_signed_set.inc)
  extract_btree_group(btree_map_test.cc
    "template <typename SignedKeyT, typename ValueT>\nvoid VerifySignedMapBoundaries" "\n}  // namespace\n" pinned_btree_signed_map.inc)
  extract_btree_group(btree_map_test.cc
    "struct Custom32 {" "\ntemplate <typename KeyT, typename ValueT, typename MakeValFunc>"
    pinned_btree_custom_values.inc)
  extract_btree_group(btree_map_test.cc
    "HWY_NOINLINE void TestMapCustomValues()" "\nHWY_NOINLINE void TestMapBatchOperations()"
    pinned_btree_run_custom_values.inc)
  extract_btree_group(btree_map_test.cc
    "template <typename KeyT, typename ValueT>\nvoid TestMapSpecificSemantics"
    "\ntemplate <typename KeyT, typename ValueT>\nvoid TestOneCombo"
    pinned_btree_map_semantics.inc)
  extract_btree_group(btree_test.cc
    "HWY_NOINLINE void TestAdapterMove() {\n  fprintf"
    "\n\nHWY_NOINLINE void TestBTreeSetU32"
    pinned_btree_adapter_move.inc)
  extract_btree_group(btree_test.cc "enum UnscopedSignedEnum32"
    "\n\n#if (HWY_TARGET == HWY_SCALAR" pinned_btree_engine_enums.inc)
  extract_btree_group(btree_test.cc
    "HWY_NOINLINE void TestBTreeSetPtrAndEnum() {\n  fprintf"
    "\n\nHWY_NOINLINE void TestBTreeMapU32U64" pinned_btree_engine_set_ptr_enum.inc)
  extract_btree_group(btree_test.cc
    "HWY_NOINLINE void TestBTreeMapPtrAndEnum() {\n  fprintf"
    "\n\n#endif  // (HWY_TARGET" pinned_btree_engine_map_ptr_enum.inc)
  extract_btree_group(btree_test_util-inl.h
    "  // Multi-level scale across sorted, rsorted, and random orderings"
    "\n}\n\n// NOLINTNEXTLINE"
    pinned_btree_container_scale.inc)
  extract_btree_group(btree_set_test.cc "enum DefaultSignedEnum"
    "\n\ntemplate <typename SignedKeyT>" pinned_btree_public_set_kind.inc)
  extract_btree_group(btree_map_test.cc "enum DefaultSignedEnum"
    "\n\nstruct Custom32" pinned_btree_public_enums.inc)
  extract_btree_group(btree_map_test.cc
    "template <typename KeyT, typename ValueT>\nvoid TestOneCombo"
    "\n\nHWY_NOINLINE void TestMapCustomValues" pinned_btree_public_map_kind.inc)
  extract_btree_group(btree_map_test.cc
    "template <typename KeyT, typename ValueT, typename MakeValFunc>"
    "\n\ntemplate <typename KeyT, typename ValueT>\nvoid TestMapSpecificSemantics"
    pinned_btree_public_batch.inc)
  add_executable(upstream_btree_public_on_fairway
    original-btree-boundaries.cc "${hwy_src}/tests/test_util.cc")
  target_include_directories(upstream_btree_public_on_fairway PRIVATE "${bin}")
  target_compile_features(upstream_btree_public_on_fairway PRIVATE cxx_std_20)
  target_compile_definitions(upstream_btree_public_on_fairway PRIVATE
    HWY_TEST_STANDALONE=1 FAIRWAY_BTREE_PUBLIC_ACCEPTANCE=1)
  target_link_libraries(upstream_btree_public_on_fairway PRIVATE
    hwy "${FAIRWAY_ORIGINAL_BTREE_LIB}" Threads::Threads ${CMAKE_DL_LIBS} m)
  add_executable(upstream_btree_signed_boundaries_on_fairway
    original-btree-boundaries.cc "${hwy_src}/tests/test_util.cc")
  target_include_directories(upstream_btree_signed_boundaries_on_fairway PRIVATE "${bin}")
  target_compile_features(upstream_btree_signed_boundaries_on_fairway PRIVATE cxx_std_20)
  target_compile_definitions(upstream_btree_signed_boundaries_on_fairway PRIVATE HWY_TEST_STANDALONE=1)
  target_link_libraries(upstream_btree_signed_boundaries_on_fairway PRIVATE
    hwy "${FAIRWAY_ORIGINAL_BTREE_LIB}" Threads::Threads ${CMAKE_DL_LIBS} m)
endif()

# The pinned benchmark references Abseil even though its internal include flag
# is off. Supply just the public headers and libraries out of tree; do not
# rewrite its workload or use its extra result series as Fairway comparisons.
option(FAIRWAY_BUILD_ORIGINAL_BTREE_BASELINE "Compile the untouched B-tree driver" OFF)
if(FAIRWAY_BUILD_ORIGINAL_BTREE_BASELINE)
  find_package(absl CONFIG REQUIRED)
  # Extract only the stock input generators; keep the pinned source untouched.
  set(btree_bench "${hwy_src}/contrib/btree/btree_benchmark.cc")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${btree_bench}")
  file(READ "${btree_bench}" btree_bench_text)
  function(extract_btree_fixture function_name begin end output)
    string(FIND "${btree_bench_text}" "${function_name}" start)
    string(SUBSTRING "${btree_bench_text}" ${start} -1 section)
    string(FIND "${section}" "${begin}" start)
    string(SUBSTRING "${section}" ${start} -1 section)
    string(FIND "${section}" "${end}" stop)
    string(SUBSTRING "${section}" 0 ${stop} section)
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${output}.inc" CONTENT "${section}\n")
  endfunction()

  foreach(shape IN ITEMS set map)
    if(shape STREQUAL set)
      set(suite RunBenchmarkSuite)
    else()
      set(suite RunMapBenchmarkSuite)
    endif()
    extract_btree_fixture("void ${suite}(" "  absl::BitGen bitgen;" "\n  // 1. Build Containers"
      "pinned_btree_${shape}_build_input")
    extract_btree_fixture("void ${suite}(" "  constexpr size_t kNumQueries" "\n  // 3. Point Lookups"
      "pinned_btree_${shape}_query_input")
    extract_btree_fixture("void ${suite}(" "  const size_t kNumMutations" "\n\n  std::"
      "pinned_btree_${shape}_mutation_input")
    # Preserve the original timer and sink placement in each latency phase.
    foreach(phase IN ITEMS build find lower upper walk batch_find batch_lower insert erase)
      if(phase STREQUAL build)
        set(begin "  const double start_hwy")
        set(end "\n\n  const double std_build_ms")
      elseif(phase STREQUAL find)
        set(begin "  const double t2")
        set(end "\n\n  const double std_find_ns")
      elseif(phase STREQUAL lower)
        set(begin "  const double r2")
        set(end "\n\n  const double std_lb_ns")
      elseif(phase STREQUAL upper)
        set(begin "  const double u2")
        set(end "\n\n  const double std_ub_ns")
      elseif(phase STREQUAL walk)
        set(begin "  const double it2")
        set(end "\n\n  const double std_iter_ns")
      elseif(phase STREQUAL batch_find)
        set(begin "  auto batch_found")
        set(end "\n  const double hwy_batch_find_ns")
      elseif(phase STREQUAL batch_lower)
        set(begin "  // 6. Batch LowerBound Queries")
        set(end "\n  const double hwy_batch_lb_ns")
      elseif(phase STREQUAL insert)
        set(begin "  const double mi_hwy_0")
        set(end "\n  HWY_ASSERT(hwy_dyn_")
      else()
        set(begin "  const double me_hwy_0")
        set(end "\n\n  const double std_ins_ns")
      endif()
      extract_btree_fixture("void ${suite}(" "${begin}" "${end}"
        "pinned_btree_${shape}_${phase}_phase")
    endforeach()
  endforeach()
  extract_btree_fixture("void RunMemorySuite(" "  absl::BitGen bitgen;" "\n  const auto hwy_mut"
    pinned_btree_memory_input)
  extract_btree_fixture("void RunBenchmarkSuite(" "  const size_t kIterPasses" "\n  uint64_t"
    pinned_btree_walk_count)

  add_library(fairway_btree_fixture SHARED btree-fixture.cc btree-latency.cc)
  target_include_directories(fairway_btree_fixture PRIVATE "${src}" "${bin}")
  target_compile_features(fairway_btree_fixture PRIVATE cxx_std_20)
  target_link_libraries(fairway_btree_fixture PRIVATE hwy absl::btree absl::random_random)

  add_executable(upstream_btree_benchmark
    "${hwy_src}/contrib/btree/btree_benchmark.cc"
    "${hwy_src}/tests/test_util.cc")
  target_compile_features(upstream_btree_benchmark PRIVATE cxx_std_20)
  target_compile_definitions(upstream_btree_benchmark PRIVATE HWY_TEST_STANDALONE=1)
  target_compile_options(upstream_btree_benchmark PRIVATE
    -include "${CMAKE_CURRENT_SOURCE_DIR}/btree-absl-declarations.h")
  target_link_libraries(upstream_btree_benchmark PRIVATE
    fairway_highway hwy absl::btree absl::random_random Threads::Threads)
endif()

set(FAIRWAY_ORIGINAL_ALGO_LIB "" CACHE FILEPATH "fairway-highway-algo-shim static library")
if(FAIRWAY_ORIGINAL_ALGO_LIB)
  set(algo_libs hwy "${FAIRWAY_ORIGINAL_ALGO_LIB}" Threads::Threads ${CMAKE_DL_LIBS} m)
  get_directory_property(stock_flags DIRECTORY "${HIGHWAY_SOURCE}" DEFINITION HWY_FLAGS)

  # Only share objects built with the same standalone flags. Keep the
  # target-specific defines, stock drivers and shared libraries separate.
  function(standalone target)
    target_include_directories(${target} PRIVATE "${src}" "${bin}")
    target_compile_features(${target} PRIVATE cxx_std_17)
    target_compile_definitions(${target} PRIVATE HWY_TEST_STANDALONE=1 ${ARGN})
    target_link_libraries(${target} PRIVATE ${algo_libs})
  endfunction()

  set(test_util "${hwy_src}/tests/test_util.cc")
  foreach(unit tests/test_util contrib/thread_pool/thread_pool contrib/thread_pool/topology
               contrib/sort/vqsort_f64a contrib/sort/vqsort_u32a contrib/sort/vqsort_u64a
               contrib/iguana/ans)
    get_filename_component(name "${unit}" NAME)
    set(obj "fairway_test_${name}")
    add_library(${obj} OBJECT EXCLUDE_FROM_ALL "${hwy_src}/${unit}.cc")
    standalone(${obj})
    # An executable uses PIE, not the shared-library PIC flags.
    set_property(TARGET ${obj} PROPERTY POSITION_INDEPENDENT_CODE OFF)
    target_compile_options(${obj} PRIVATE ${CMAKE_CXX_COMPILE_OPTIONS_PIE})
    set(${name}_obj $<TARGET_OBJECTS:${obj}>)
  endforeach()
  set(pool_obj ${thread_pool_obj} ${topology_obj})

  function(algo_test name source)
    cmake_parse_arguments(A "" "" "DEFINES;SOURCES" ${ARGN})
    set(target "upstream_${name}_on_fairway")
    if(A_DEFINES)
      set(util "${test_util}")
    else()
      set(util ${test_util_obj})
    endif()
    add_executable(${target} ${source} ${A_SOURCES} ${util})
    standalone(${target} ${A_DEFINES})
  endfunction()

  read_pinned(contrib/algo/find_test.cc)
  fragment("template <class Test>\nstruct ForeachCountAndMisalign"
    "\nstruct TestFind {" pinned_algo_unique_count.inc)
  fragment("struct TestUnique {" "\nstruct TestEqualSpan {" pinned_algo_unique_cases.inc)
  fragment("void TestAllUnique() {" "\n}  // namespace" pinned_algo_unique_group.inc)
  algo_test(algo_unique original-algo-unique.cc)
  fragment("template <typename T>\nT Random(" "\n// Invokes Test" pinned_algo_find_generator.inc)
  fragment("struct TestFind {" "\nstruct TestUnique {" pinned_algo_find_predicate.inc)
  fragment("struct TestEqualSpan {" "\nvoid TestAllUnique()" pinned_algo_equal_span.inc)
  algo_test(algo_find original-algo-unique.cc DEFINES FAIRWAY_FIND_ONLY=1)
  read_pinned(contrib/algo/copy_test.cc)
  fragment("// Returns random integer" "\nstruct TestFill {" pinned_algo_copy_generators.inc)
  fragment("template<typename Gen>\nstruct TestCopyIf" "\n// ReverseSpan needs" pinned_algo_copy_cases.inc)
  fragment("struct DefaultGen {" "\n}  // namespace" pinned_algo_copy_group.inc)
  algo_test(algo_copy_if original-algo-copy.cc)
  fragment("struct TestFill {" "\ntemplate<typename Gen>" pinned_algo_fill_copy.inc)
  fragment("struct TestReverseSpan {" "\nstruct DefaultGen {" pinned_algo_reverse_span.inc)
  algo_test(algo_span original-algo-copy.cc DEFINES FAIRWAY_SPAN_ONLY=1)
  read_pinned(contrib/algo/count_value_test.cc)
  fragment("template <typename T>\nT Random(" "\nstruct TestCountIf {" pinned_algo_count_begin.inc)
  fragment("struct TestCountIf {" "\n// Regression test for" pinned_algo_count_predicate.inc)
  fragment("// Regression test for" "\n}  // namespace" pinned_algo_count_overflow.inc)
  algo_test(algo_count original-algo-count.cc)
  read_pinned(contrib/algo/is_sorted_test.cc)
  fragment("template <typename T>\nT Random(" "\n}  // namespace" pinned_algo_is_sorted.inc)
  algo_test(algo_is_sorted original-algo-is-sorted.cc SOURCES original-algo-is-sorted-comparator.cc)
  read_pinned(contrib/algo/minmax_value_test.cc)
  fragment("template <typename T>\nT Random(" "\n}  // namespace" pinned_algo_minmax.inc)
  algo_test(algo_minmax original-algo-minmax.cc SOURCES original-algo-minmax-index.cc)
  read_pinned(contrib/algo/transform_test.cc)
  fragment("constexpr double kAlpha" "\n// Output-only" pinned_algo_transform_helpers.inc)
  fragment("template <typename T>\nclass IfEq {" "\nstruct TestReplace" pinned_algo_replace_predicate.inc)
  fragment("struct TestReplace {" "\nvoid TestAllGenerate" pinned_algo_replace_cases.inc)
  fragment("void TestAllReplace() {" "\n}  // namespace" pinned_algo_replace_groups.inc)
  algo_test(algo_replace original-algo-replace.cc)
  fragment("struct TestTransform {" "\ntemplate <typename T>\nclass IfEq" pinned_algo_transform_cases.inc)
  fragment("void TestAllTransform() {" "\nvoid TestAllReplace" pinned_algo_transform_groups.inc)
  algo_test(algo_transform original-algo-transform.cc)
  fragment("struct TestGenerate {" "\n// Zero extra input arrays" pinned_algo_rows_cases.inc)
  fragment("void TestAllGenerate() {" "\nvoid TestAllTransform()" pinned_algo_rows_groups.inc)
  algo_test(algo_rows original-algo-rows.cc)
  algo_test(base64 original-base64.cc)

  read_pinned(contrib/thread_pool/thread_pool_test.cc)
  fragment("TEST(ThreadPoolTest, TestCoprime)" "\nclass DoWait" pinned_thread_pool_permutation.inc)
  fragment("class DoWait" "\n// Ensures all tasks are run." pinned_thread_pool_waiter.inc)
  fragment("TEST(ThreadPoolTest, TestTasks)" "\n// Ensures task parameter" pinned_thread_pool_assignments.inc)
  fragment("TEST(ThreadPoolTest, TestPool)" "\nstruct Counter" pinned_thread_pool_runtime.inc)
  read_pinned(contrib/thread_pool/spin_test.cc)
  fragment("struct TestPingPongT" "\n}  // namespace\n}  // namespace hwy" pinned_thread_pool_ping_pong.inc)
  algo_test(thread_pool original-thread-pool.cc
    SOURCES ${topology_obj})

  read_pinned(contrib/unroller/unroller_test.cc)
  fragment("template <typename T>" "\n}  // namespace" pinned_unroller_cases.inc)
  algo_test(unroller original-unroller.cc)

  read_pinned(contrib/dot/dot_test.cc)
  fragment("template <typename T1, typename T2>" "\n}  // namespace" pinned_dot_cases.inc)
  algo_test(dot original-dot.cc)
  read_pinned(contrib/hash/cuckoo_test.cc)
  fragment("#if (HWY_TARGET == HWY_SCALAR"
    "\n}  // namespace\n}  // namespace HWY_NAMESPACE" pinned_cuckoo_cases.inc)
  algo_test(cuckoo original-cuckoo.cc)

  if(FAIRWAY_ORIGINAL_CUCKOO_LIB)
    read_pinned(contrib/hash/phast_bench.cc)
    fragment("HWY_NOINLINE AlignedVector<uint32_t> GenerateKeys("
      "\nHWY_NOINLINE AlignedVector<uint64_t>" pinned_cuckoo_bench_keys.inc)
    read_pinned(contrib/hash/cuckoo_load_factor_sweep.cc)
    fragment("static ThreadPool MakePool()" "\nstatic const char* AlgoName("
      pinned_cuckoo_build_setup.inc)
    set(cuckoo_sources cuckoo-fixture.cc ${pool} "${hwy_src}/contrib/sort/vqsort_f64a.cc"
      cuckoo-build-fixture.cc "${hwy_src}/contrib/hash/cuckoo2x2.cc")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      # Schedule the long, independent template banks before smaller producers.
      list(REMOVE_ITEM cuckoo_sources cuckoo-build-fixture.cc)
      list(PREPEND cuckoo_sources cuckoo-build-fixture.cc cuckoo-build-fixture-large.cc)
    endif()
    fixture(fairway_cuckoo_fixture SOURCES ${cuckoo_sources}
      LIBS hwy "${FAIRWAY_ORIGINAL_CUCKOO_LIB}" Threads::Threads ${CMAKE_DL_LIBS} m)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      target_compile_definitions(fairway_cuckoo_fixture PRIVATE FAIRWAY_CUCKOO_SPLIT_BUILD=1)
    endif()

  endif()

  read_pinned(contrib/hash/cuckoo2x2_test.cc)
  fragment("#if (HWY_TARGET == HWY_SCALAR" "\n}  // namespace" pinned_cuckoo2x2_cases.inc)
  algo_test(cuckoo2x2 original-cuckoo2x2.cc
    SOURCES ${pool_obj} ${vqsort_f64a_obj})

  read_pinned(contrib/hash/shardmul_test.cc)
  fragment("#if HWY_TARGET != HWY_SCALAR" "\n}  // namespace" pinned_shardmul_cases.inc)
  algo_test(shardmul original-shardmul.cc
    SOURCES ${pool_obj} ${vqsort_u32a_obj} ${vqsort_u64a_obj})

  read_pinned(contrib/hash/phast_test.cc)
  fragment("// Phast is not supported" "\n}  // namespace" pinned_phast_cases.inc)
  fragment("  ThreadPool pool(0);" "\n}\n}  // namespace hwy" pinned_phast_empty.inc)
  algo_test(phast original-phast.cc
    SOURCES ${pool_obj} ${vqsort_u32a_obj} ${vqsort_u64a_obj})

  read_pinned(contrib/math/float_manip_test.cc)
  fragment("template <typename T>
" "\n}  // namespace" pinned_float_manip_cases.inc)
  algo_test(float_manip original-float-manip.cc)

  read_pinned(contrib/math/math_test.cc)
  fragment("DEFINE_MATH_TEST(Exp," "DEFINE_MATH_TEST(Log," pinned_math_exp_regular.inc)
  fragment("struct TestExpm1SignedZero" "// Odd functions" pinned_math_expm1_zero.inc)
  read_pinned(contrib/math/fast_math_test.cc)
  fragment("template <class T, class D, class Func>"
    "// Worst-case float32 bit patterns for FastLog" pinned_math_fast_reference.inc)
  fragment("constexpr uint32_t kExpWorstCasesBits[]"
    "struct TestFastLog {" pinned_math_fast_exp_worst.inc)
  fragment("struct TestFastExp {" "struct TestFastLog2 {" pinned_math_fast_exp_cases.inc)
  fragment("HWY_NOINLINE void TestAllFastExp()"
    "HWY_NOINLINE void TestAllFastLog()" pinned_math_fast_exp_groups.inc)
  algo_test(math_exp original-math-exp.cc)

  read_pinned(contrib/math/math_test.cc)
  fragment("DEFINE_MATH_TEST(Cbrt," "DEFINE_MATH_TEST(Tgamma," pinned_math_cbrt_cases.inc)
  fragment("DEFINE_MATH_TEST(Erf," "DEFINE_MATH_TEST(Exp," pinned_math_erf_cases.inc)
  fragment("struct TestSignedZero {" "\n}  // namespace" pinned_math_signed_zero.inc)
  algo_test(math_regular original-math-regular.cc)

  fragment("DEFINE_MATH_TEST(Tgamma," "// clang-format on" pinned_math_gamma_cases.inc)
  algo_test(math_gamma original-math-gamma.cc)

  fragment("struct TestPow {" "struct TestExpm1SignedZero {" pinned_math_pow_cases.inc)
  read_pinned(contrib/math/fast_math_test.cc)
  fragment("struct TestFastPow {" "\n}  // namespace" pinned_math_fast_pow_cases.inc)
  algo_test(math_pow original-math-pow.cc)

  read_pinned(contrib/math/math_test.cc)
  fragment("DEFINE_MATH_TEST(Log," "DEFINE_MATH_TEST(Cbrt," pinned_math_log_regular.inc)
  read_pinned(contrib/math/fast_math_test.cc)
  fragment("constexpr uint32_t kLogWorstCasesBits[]" "// Worst-case float32 bit patterns for FastExp"
    pinned_math_fast_log_worst.inc)
  fragment("struct TestFastLog {" "struct TestFastExp {" pinned_math_fast_log_ln.inc)
  fragment("struct TestFastLog2 {" "HWY_NOINLINE void TestAllFastExp()" pinned_math_fast_log_rest.inc)
  fragment("HWY_NOINLINE void TestAllFastLog()" "struct TestFastPow {" pinned_math_fast_log_groups.inc)
  algo_test(math_log original-math-log.cc)

  read_pinned(contrib/math/math_hyper_test.cc)
  fragment("// Floating point values closest to but less than 1.0."
    "\n}  // namespace" pinned_math_hyper_cases.inc)
  algo_test(math_hyper original-math-hyper.cc)

  read_pinned(contrib/math/math_tan_test.cc)
  fragment("DEFINE_MATH_TEST(Atan," "DEFINE_MATH_TEST(Tan," pinned_math_atan_regular.inc)
  fragment("template <typename T, class D>\nvoid Atan2TestCases"
    "template <typename T, class D>\nvoid HypotTestCases" pinned_math_atan2_cases.inc)
  fragment("struct TestFastAtanRelative {" "\n}  // namespace" pinned_math_fast_atan_cases.inc)
  algo_test(math_atan original-math-atan.cc)

  fragment("DEFINE_MATH_TEST(Tan," "// clang-format on" pinned_math_tan_regular.inc)
  fragment("struct TestFastTanRelative {" "struct TestFastAtanRelative {"
    pinned_math_fast_tan_cases.inc)
  algo_test(math_tan original-math-tan.cc)

  read_pinned(contrib/math/math_trig_test.cc)
  fragment("constexpr uint64_t Cos64ULP()" "\n}  // namespace"
    pinned_math_trig_cases.inc)
  algo_test(math_trig original-math-trig.cc)

  read_pinned(contrib/math/math_tan_test.cc)
  fragment("template <typename T, class D>\nvoid HypotTestCases"
    "struct TestFastTanRelative {" pinned_math_hypot_cases.inc)
  algo_test(math_hypot original-math-hypot.cc)

  read_pinned(contrib/math/f16_math_test.cc)
  fragment("DEFINE_F16_MATH_TEST(Acos," "\n}  // namespace" pinned_math_f16_cases.inc)
  algo_test(math_f16 original-math-f16.cc)

  read_pinned(contrib/math/math_benchmark.cc)
  fragment("// Exp / FastExp" "// Log / FastLog" pinned_math_exp_bench.inc)
  fragment("// Log / FastLog" "// Atan / FastAtan" pinned_math_log_bench.inc)
  fixture(fairway_math_exp_fixture STANDALONE SOURCES math-exp-fixture.cc LIBS ${algo_libs})
  fixture(fairway_math_log_fixture STANDALONE SOURCES math-log-fixture.cc LIBS ${algo_libs})
  fragment("// Tanh / FastTanh" "// Tan / FastTan" pinned_math_hyper_bench.inc)
  fixture(fairway_math_hyper_fixture STANDALONE SOURCES math-hyper-fixture.cc LIBS ${algo_libs})
  fragment("// Tan / FastTan" "// Atan2 / FastAtan2" pinned_math_tan_bench.inc)
  fixture(fairway_math_tan_fixture STANDALONE SOURCES math-tan-fixture.cc LIBS ${algo_libs})
  fragment("// Atan / FastAtan" "// Tanh / FastTanh" pinned_math_atan_bench.inc)
  fragment("// Atan2 / FastAtan2" "struct RunBenchmarks" pinned_math_atan2_bench.inc)
  fixture(fairway_math_atan_fixture STANDALONE SOURCES math-atan-fixture.cc LIBS ${algo_libs})

  read_pinned(contrib/hash/lemac_test.cc)
  fragment("constexpr size_t kHashBytes =" "\n#endif  // HWY_TARGET" pinned_lemac_cases.inc)
  algo_test(lemac original-lemac.cc)

  read_pinned(contrib/hash/lemac_bench.cc)
  fragment("constexpr size_t kSizes[]" "\n// Prints the duration" pinned_lemac_bench_sizes.inc)
  fragment("  auto in = AllocateAligned<uint8_t>(kMaxSize);" "\n  const LeMacKey<1>" pinned_lemac_bench_setup.inc)
  fixture(fairway_lemac_fixture SOURCES lemac-fixture.cc LIBS hwy)

  read_pinned(contrib/hash/hash_test.cc)
  fragment("#if (HWY_TARGET != HWY_SCALAR" "\n}  // namespace" pinned_int_hash_cases.inc)
  read_pinned(contrib/hash/hash-inl.h)
  fragment("template <class Func>\nvoid ForeachHash(" "\n// Returns vector filled" pinned_int_hash_enum.inc)
  algo_test(int_hash original-int-hash.cc
    SOURCES ${pool_obj} ${vqsort_f64a_obj} ${vqsort_u64a_obj})

  read_pinned(contrib/hash/hash_eval.cc)
  fragment("using KeyType = uint32_t;" "\n#else   // HWY_TARGET == HWY_SCALAR" pinned_hash_eval_cases.inc)
  add_executable(upstream_hash_eval_on_fairway original-hash-eval.cc ${pool_obj}
    ${vqsort_u32a_obj} ${vqsort_u64a_obj} ${vqsort_f64a_obj} ${test_util_obj})
  add_executable(upstream_hash_eval_stock original-hash-eval.cc ${pool}
    "${hwy_src}/contrib/sort/vqsort_u32a.cc" "${hwy_src}/contrib/sort/vqsort_u64a.cc"
    "${hwy_src}/contrib/sort/vqsort_f64a.cc" "${test_util}")
  foreach(target upstream_hash_eval_on_fairway upstream_hash_eval_stock)
    target_include_directories(${target} PRIVATE "${src}" "${bin}")
    target_compile_features(${target} PRIVATE cxx_std_17)
    target_compile_definitions(${target} PRIVATE HWY_TEST_STANDALONE=1)
    target_link_libraries(${target} PRIVATE hwy Threads::Threads ${CMAKE_DL_LIBS} m)
  endforeach()
  target_compile_definitions(upstream_hash_eval_stock PRIVATE FAIRWAY_HASH_EVAL_STOCK=1)
  target_link_libraries(upstream_hash_eval_on_fairway PRIVATE "${FAIRWAY_ORIGINAL_ALGO_LIB}")

  read_pinned(contrib/hash/highwayhash_test.cc)
  fragment("// HighwayHash mixes in 128-bit halves" "\n}  // namespace" pinned_highwayhash_cases.inc)
  algo_test(highwayhash original-highwayhash.cc)

  read_pinned(contrib/image/image_test.cc)
  fragment("// Ensure we can always write full aligned vectors." "\n}  // namespace" pinned_image_cases.inc)
  algo_test(image original-image.cc)

  read_pinned(contrib/random/random_test.cc)
  fragment("// Power of two because tests" "// ----- AesCtrEngine" pinned_xoshiro_cases.inc)
  fragment("// ----- AesCtrEngine" "\n}  // namespace" pinned_aes_ctr_cases.inc)
  algo_test(xoshiro original-random.cc)

  read_pinned(contrib/intdiv/intdiv_test.cc)
  fragment("template <typename T>
T RandWithin" "
}  // namespace" pinned_intdiv_cases.inc)
  read_pinned(contrib/intdiv/intdiv-inl.h)
  fragment("template <typename T>
HWY_INLINE constexpr bool IsPow2" "
HWY_INLINE constexpr int CountTrailingZeros32" pinned_intdiv_helper.inc)
  algo_test(intdiv original-intdiv.cc)

  read_pinned(contrib/coder/range_coder_test.cc)
  fragment("// Skewed toward small byte values" "\n}  // namespace" pinned_range_coder_cases.inc)
  algo_test(range_coder original-range-coder.cc
    SOURCES "${hwy_src}/contrib/coder/range_coder.cc")

  read_pinned(contrib/matvec/matvec_test.cc)
  fragment("template <typename MatT, typename T>" "\n}  // namespace" pinned_matvec_cases.inc)
  algo_test(matvec original-matvec.cc
    SOURCES ${vqsort_f64a_obj} ${pool_obj})
  read_pinned(contrib/crc/crc_test.cc)
  fragment("uint64_t ReferenceCrc64Xz(" "\n}  // namespace" pinned_crc_cases.inc)
  algo_test(crc original-crc.cc)

  read_pinned(contrib/iguana/ans_test.cc)
  fragment("namespace ans = hwy::iguana_ans::HWY_NAMESPACE;" "\n}  // namespace" pinned_iguana_ans_model.inc)
  algo_test(iguana_ans_model original-iguana-ans-model.cc
    SOURCES ${ans_obj})

  read_pinned(contrib/iguana/iguana_test.cc)
  fragment("std::vector<uint8_t> MakeData(" "\n}  // namespace" pinned_iguana_block_cases.inc)
  algo_test(iguana_decode original-iguana-decode.cc
    SOURCES ${ans_obj} "${hwy_src}/contrib/iguana/iguana.cc" ${pool_obj} ${vqsort_f64a_obj})

  read_pinned(contrib/iguana/iguana_bench.cc)
  fragment("FILE* OpenDataFile(" "\nstruct MeasureResult" pinned_iguana_bench_file.inc)
  fixture(fairway_iguana_fixture SOURCES iguana-fixture.cc
    "${hwy_src}/contrib/iguana/ans.cc" "${hwy_src}/contrib/iguana/iguana.cc"
    ${pool} "${hwy_src}/contrib/sort/vqsort_f64a.cc" LIBS ${algo_libs})

  read_pinned(contrib/bit_pack/bit_pack_test.cc)
  fragment("template <size_t kBits, typename T>\nT Random(" "\nvoid TestAllPack8()" pinned_bit_pack_cases.inc)
  fragment("void TestAllPack32() {" "\n}  // namespace" pinned_bit_pack_wide_groups.inc)
  algo_test(bit_pack_wide original-bit-pack-wide.cc DEFINES HWY_BIT_PACK_BENCHMARK=0)

  fragment("void TestAllPack8() {" "\nvoid TestAllPack32()" pinned_bit_pack_narrow_groups.inc)
  algo_test(bit_pack_narrow original-bit-pack-wide.cc DEFINES HWY_BIT_PACK_BENCHMARK=0 FAIRWAY_NARROW_ONLY=1)

endif()

read_pinned(contrib/algo/algo_bench.cc)
fragment("constexpr size_t kElemsPerInnerRep =" "\nconstexpr size_t kOuterReps"
  pinned_algo_bench_batch.inc)
fragment("template <class Gen>\nstruct Ctx" "\nstruct BenchSummary"
  pinned_algo_bench_ctx.inc)
fragment("struct RandomRuns01 {" "\n// the first p%" pinned_algo_bench_unique_inputs.inc)
fragment("struct BenchUnique {" "\nstruct BenchAllUnique" pinned_algo_bench_unique_op.inc)
fragment("struct RandomDensity01 {" "\nstruct BenchUnique" pinned_algo_bench_copy_inputs.inc)
fragment("struct BenchCopyIf {" "\ntemplate<typename Func, typename Gen>" pinned_algo_bench_copy_op.inc)
fixture(fairway_algo_fixture SOURCES algo-fixture.cc LIBS hwy)

if(FAIRWAY_ORIGINAL_ALGO_LIB)
  read_pinned(examples/stream_triad.cc)
  fragment("  const size_t count = 20000025;" "  // Record start time"
    pinned_stream_triad_setup.inc)
  set(triad_sources original-stream-triad.cc ${pool} "${hwy_src}/contrib/sort/vqsort_f64a.cc")
  add_executable(upstream_stream_triad_on_fairway ${triad_sources})
  add_library(fairway_stream_triad_fixture SHARED ${triad_sources})
  target_compile_definitions(fairway_stream_triad_fixture PRIVATE FAIRWAY_STREAM_TRIAD_FIXTURE=1)
  set_target_properties(fairway_stream_triad_fixture PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
  get_directory_property(triad_thread_flags DIRECTORY "${HIGHWAY_SOURCE}" DEFINITION HWY_THREAD_FLAGS)
  foreach(triad_target upstream_stream_triad_on_fairway fairway_stream_triad_fixture)
    target_include_directories(${triad_target} PRIVATE
      "${src}" "${bin}")
    target_compile_features(${triad_target} PRIVATE cxx_std_17)
    target_compile_options(${triad_target} PRIVATE ${stock_flags} ${triad_thread_flags})
    target_link_libraries(${triad_target} PRIVATE
      hwy "${FAIRWAY_ORIGINAL_ALGO_LIB}" Threads::Threads ${CMAKE_DL_LIBS} m)
  endforeach()

  read_pinned(examples/benchmark.cc)
  fragment("class TwoArray {" "// Measures durations, verifies results" pinned_tutorial_inputs.inc)
  fragment("class BenchmarkDot :" "void RunBenchmarks()" pinned_tutorial_kernels.inc)
  string(FIND "${pinned}" "class BenchmarkDot :" tutorial_dot_begin)
  string(FIND "${pinned}" "void RunBenchmarks()" tutorial_kernels_end)
  math(EXPR tutorial_len "${tutorial_kernels_end} - ${tutorial_dot_begin}")
  string(SUBSTRING "${pinned}" ${tutorial_dot_begin} ${tutorial_len} tutorial_kernels)
  # Replace only the two measured bodies; keep each original constructor,
  # storage, verifier and its tolerance verbatim in the Rust class.
  string(REPLACE "BenchmarkDot" "RustDot" tutorial_rust "${tutorial_kernels}")
  string(REPLACE "BenchmarkDelta" "RustDelta" tutorial_rust "${tutorial_rust}")
  string(FIND "${tutorial_rust}" "    const ScalableTag<float> d;" tutorial_start)
  string(FIND "${tutorial_rust}" "  void Verify(size_t num_items)" tutorial_end)
  math(EXPR tutorial_delta "${tutorial_end} - ${tutorial_start}")
  string(SUBSTRING "${tutorial_rust}" ${tutorial_start} ${tutorial_delta} tutorial_body)
  string(REPLACE "${tutorial_body}" "    dot_ = fairway_tutorial_dot(a_.get(), b_, num_items);\n    return static_cast<FuncOutput>(dot_);\n  }\n" tutorial_rust "${tutorial_rust}")
  string(FIND "${tutorial_rust}" "#if HWY_TARGET == HWY_SCALAR" tutorial_start)
  string(SUBSTRING "${tutorial_rust}" ${tutorial_start} -1 tutorial_delta_tail)
  string(FIND "${tutorial_delta_tail}" "  void Verify(size_t num_items)" tutorial_delta)
  string(SUBSTRING "${tutorial_delta_tail}" 0 ${tutorial_delta} tutorial_body)
  string(REPLACE "${tutorial_body}" "    fairway_tutorial_delta(a_.get(), b_, num_items);\n    return static_cast<FuncOutput>(b_[num_items - 1]);\n  }\n" tutorial_rust "${tutorial_rust}")
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/pinned_tutorial_rust.inc" CONTENT "${tutorial_rust}\n")
  fixture(fairway_tutorial_fixture STOCK SOURCES tutorial-bench-fixture.cc LIBS ${algo_libs})

  read_pinned(examples/dot_product_mixed_precision.cc)
  fragment("  const size_t count = 10000025;" "  // Record start time"
    pinned_mixed_tutorial_setup.inc)
  fixture(fairway_mixed_tutorial_fixture STOCK SOURCES mixed-tutorial-fixture.cc LIBS ${algo_libs})

  read_pinned(examples/sum_array_advanced.cc)
  fragment("  const size_t count = 10'000;" "  auto test = "
    pinned_sum_tutorial_counts.inc)
  fragment("    hwy::AlignedVector<T> data(count);" "    const double t_scalar_0"
    pinned_sum_tutorial_input.inc)
  fixture(fairway_sum_tutorial_fixture STOCK SOURCES sum-tutorial-fixture.cc LIBS ${algo_libs})

  read_pinned(examples/dot_product_unroll.cc)
  fragment("  const size_t count = 10'000;" "  auto test = "
    pinned_unrolled_dot_counts.inc)
  fragment("    hwy::AlignedVector<T> data1(count);" "    const double t_scalar_0"
    pinned_unrolled_dot_input.inc)
  fragment("  if (test(float()" "
  printf("
    pinned_unrolled_dot_cases.inc)
  fixture(fairway_unrolled_dot_fixture BINARY_ONLY STOCK SOURCES unrolled-dot-fixture.cc LIBS ${algo_libs})

  read_pinned(examples/float_distribution.cc)
  string(FIND "${pinned}" "bool Verify(" distribution_verify_start)
  string(SUBSTRING "${pinned}" ${distribution_verify_start} -1 distribution_verify_tail)
  string(FIND "${distribution_verify_tail}" "int RunTests()" distribution_verify_end)
  string(SUBSTRING "${distribution_verify_tail}" 0 ${distribution_verify_end} distribution_verify)
  string(REPLACE "bool Verify(" "bool VerifyFairway(" distribution_verify "${distribution_verify}")
  string(REPLACE "float threshold) {" "float threshold, bool simd) {" distribution_verify "${distribution_verify}")
  string(REPLACE "HWY_DYNAMIC_DISPATCH(FloatDistributionSIMD)(\n      in, count, threshold_val, actual.data())"
    "fairway_float_distribution(in, count, threshold, actual.data(), simd)" distribution_verify "${distribution_verify}")
  # The substituted Rust boundary receives the floating threshold directly.
  string(REPLACE "  const uint8_t threshold_val = static_cast<uint8_t>(GetExponent(threshold));\n"
    "" distribution_verify "${distribution_verify}")
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/pinned_distribution_verify.inc" CONTENT "${distribution_verify}")
  fragment("  // 1. Empty input" "  printf(\"All tests PASSED" pinned_distribution_inputs.inc)
  fragment("  const size_t bench_size = 100'000;" "  printf(\"Benchmarking"
    pinned_distribution_bench.inc)
  fixture(fairway_distribution_fixture BINARY_ONLY STOCK SOURCES float-distribution-fixture.cc LIBS ${algo_libs})

  read_pinned(examples/game_of_life.cc)
  fragment("  const size_t nx = 512;" "  // Record start time"
    pinned_life_setup.inc)
  fragment("  ((iterations % 2) == 0)" "  PrintResults(true"
    pinned_life_verify.inc)
  fixture(fairway_life_fixture BINARY_ONLY STOCK SOURCES game-of-life-fixture.cc LIBS ${algo_libs})

  read_pinned(examples/mandelbrot.cc)
  fragment("  const size_t x_points =" "  AlignedVector<uint8_t> r_scalar"
    pinned_mandelbrot_setup.inc)
  fixture(fairway_mandelbrot_fixture BINARY_ONLY STOCK SOURCES mandelbrot-fixture.cc LIBS ${algo_libs})

  read_pinned(examples/sum_hex.cc)
  string(FIND "${pinned}" "bool TestOne(" sum_hex_test_start)
  string(SUBSTRING "${pinned}" ${sum_hex_test_start} -1 sum_hex_test_tail)
  string(FIND "${sum_hex_test_tail}" "int RunTests()" sum_hex_test_end)
  string(SUBSTRING "${sum_hex_test_tail}" 0 ${sum_hex_test_end} sum_hex_test)
  string(REPLACE "bool TestOne(const std::string& test_str)" "bool TestFairway(const std::string& test_str, bool simd)"
    sum_hex_test "${sum_hex_test}")
  string(REPLACE "CallSumHexSIMD(test_str.data(), test_str.length())"
    "fairway_sum_hex(reinterpret_cast<const uint8_t*>(test_str.data()), test_str.length(), simd)"
    sum_hex_test "${sum_hex_test}")
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/pinned_sum_hex_test.inc" CONTENT "${sum_hex_test}")
  fragment("  std::vector<std::string> test_cases;" "  printf(\"Validation PASSED"
    pinned_sum_hex_cases.inc)
  fragment("  const size_t bench_len = 10'000;" "  printf(\"Benchmarking"
    pinned_sum_hex_setup.inc)
  fixture(fairway_sum_hex_fixture BINARY_ONLY STOCK SOURCES sum-hex-fixture.cc LIBS ${algo_libs})
endif()

# A configured shim makes its original drivers available, not mandatory.
# Select a semicolon-separated default set or "all" for the legacy build.
set(FAIRWAY_DEFAULT_TARGETS fairway_highway CACHE STRING "Default adapter targets, or all")
if(NOT FAIRWAY_DEFAULT_TARGETS STREQUAL "all")
  get_property(adapters DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  foreach(target IN LISTS FAIRWAY_DEFAULT_TARGETS)
    if(NOT target IN_LIST adapters)
      message(FATAL_ERROR "Unavailable Fairway target: ${target}. Check the required shim.")
    endif()
  endforeach()
  foreach(target IN LISTS adapters)
    if(NOT target IN_LIST FAIRWAY_DEFAULT_TARGETS)
      set_property(TARGET ${target} PROPERTY EXCLUDE_FROM_ALL TRUE)
    endif()
  endforeach()
endif()
