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

option(MELTUNE_BUILD_TOOLS "Build the meltune binary and self test" ${PROJECT_IS_TOP_LEVEL})

if(MELTUNE_BUILD_TOOLS)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
  endif()

  add_executable(meltune-cli src/main.cpp)
  set_target_properties(meltune-cli PROPERTIES OUTPUT_NAME meltune)
  target_link_libraries(meltune-cli PRIVATE meltune)

  add_executable(meltune-selftest tests/selftest.cpp)
  target_link_libraries(meltune-selftest PRIVATE meltune)

  enable_testing()
  add_test(NAME selftest COMMAND meltune-selftest)

  add_executable(meltune-spsa-sim tests/spsa_sim.cpp)
  target_link_libraries(meltune-spsa-sim PRIVATE meltune)
  add_test(NAME spsa-sim COMMAND meltune-spsa-sim --quick)

  add_executable(meltune-tunable-test tests/tunable_test.cpp)
  target_link_libraries(meltune-tunable-test PRIVATE meltune)
  add_test(NAME tunable COMMAND meltune-tunable-test)

  add_executable(meltune-tunable-test-spsa tests/tunable_test.cpp)
  target_link_libraries(meltune-tunable-test-spsa PRIVATE meltune)
  target_compile_definitions(meltune-tunable-test-spsa PRIVATE MELTUNE_SPSA)
  add_test(NAME tunable-spsa COMMAND meltune-tunable-test-spsa)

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
