cmake_minimum_required(VERSION 3.20)
project(meltune VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
find_package(Threads REQUIRED)

# header only - engines only need the include directory (and only "meltune/trace.h" in their eval)
add_library(meltune INTERFACE)
add_library(meltune::meltune ALIAS meltune)
target_include_directories(meltune INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(meltune INTERFACE cxx_std_20)
target_link_libraries(meltune INTERFACE Threads::Threads)

option(MELTUNE_BUILD_TOOLS "Build the meltune binary and the tests" ${PROJECT_IS_TOP_LEVEL})

if(MELTUNE_BUILD_TOOLS)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
  endif()

  add_executable(meltune-cli src/main.cpp)
  set_target_properties(meltune-cli PROPERTIES OUTPUT_NAME meltune)
  target_link_libraries(meltune-cli PRIVATE meltune)

  add_executable(meltune-spsa-sim tests/spsa_sim.cpp)
  target_link_libraries(meltune-spsa-sim PRIVATE meltune)

  if(PROJECT_IS_TOP_LEVEL)
    find_package(Catch2 3 QUIET)
    if(NOT Catch2_FOUND)
      include(FetchContent)
      FetchContent_Declare(Catch2 GIT_REPOSITORY https://github.com/catchorg/Catch2.git GIT_TAG v3.8.0 GIT_SHALLOW TRUE)
      FetchContent_MakeAvailable(Catch2)
    endif()

    enable_testing()

    add_executable(meltune-unit-tests
      tests/unit/test_trace.cpp
      tests/unit/test_trace_disabled.cpp
      tests/unit/test_dataset.cpp
      tests/unit/test_model.cpp
      tests/unit/test_optimizer.cpp
      tests/unit/test_parallel.cpp
      tests/unit/test_tuner.cpp
      tests/unit/test_options.cpp
      tests/unit/test_output.cpp
      tests/unit/test_spsa.cpp
      tests/unit/test_book.cpp
      tests/unit/test_header.cpp
      tests/unit/test_engine.cpp
      tests/unit/test_uci.cpp)
    target_link_libraries(meltune-unit-tests PRIVATE meltune Catch2::Catch2WithMain)
    add_test(NAME unit COMMAND meltune-unit-tests)

    add_executable(meltune-tunable-test tests/unit/test_tunable.cpp)
    target_link_libraries(meltune-tunable-test PRIVATE meltune Catch2::Catch2WithMain)
    add_test(NAME tunable COMMAND meltune-tunable-test)

    add_executable(meltune-tunable-test-spsa tests/unit/test_tunable.cpp)
    target_link_libraries(meltune-tunable-test-spsa PRIVATE meltune Catch2::Catch2WithMain)
    target_compile_definitions(meltune-tunable-test-spsa PRIVATE MELTUNE_SPSA)
    add_test(NAME tunable-spsa COMMAND meltune-tunable-test-spsa)

    add_test(NAME spsa-sim COMMAND meltune-spsa-sim --quick)

    add_executable(meltune-make-testdata tests/cli/make_testdata.cpp)
    target_link_libraries(meltune-make-testdata PRIVATE meltune)
    # the fake engine shares the unit tests' helpers, which include catch2's headers
    add_executable(meltune-fake-engine tests/cli/fake_engine.cpp)
    target_link_libraries(meltune-fake-engine PRIVATE meltune Catch2::Catch2)
    add_test(NAME cli COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/cli_test.sh $<TARGET_FILE:meltune-cli> $<TARGET_FILE:meltune-make-testdata>
      $<TARGET_FILE:meltune-fake-engine>)
  endif()

  install(TARGETS meltune-cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

install(DIRECTORY include/meltune DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS meltune EXPORT meltuneTargets)
install(EXPORT meltuneTargets NAMESPACE meltune:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/meltune)

include(CMakePackageConfigHelpers)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/meltuneConfig.cmake
  "include(CMakeFindDependencyMacro)\nfind_dependency(Threads)\ninclude(\${CMAKE_CURRENT_LIST_DIR}/meltuneTargets.cmake)\n")
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/meltuneConfigVersion.cmake COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/meltuneConfig.cmake ${CMAKE_CURRENT_BINARY_DIR}/meltuneConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/meltune)
