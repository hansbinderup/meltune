project('meltune', 'cpp',
  version: '0.1.0',
  license: 'Apache-2.0',
  meson_version: '>=1.1',
  default_options: ['cpp_std=c++20', 'warning_level=3', 'buildtype=release'])

threads_dep = dependency('threads')

# header only - engines only need the include directory (and only "meltune/trace.h" in their eval)
meltune_dep = declare_dependency(
  include_directories: include_directories('include'),
  dependencies: threads_dep)
meson.override_dependency('meltune', meltune_dep)

install_subdir('include/meltune', install_dir: get_option('includedir'))

pkg = import('pkgconfig')
pkg.generate(name: 'meltune',
  description: 'Texel style tuner for hand crafted chess evaluations',
  subdirs: '.',
  libraries: ['-pthread'])

# the standalone tuner and the tests are only built when meltune is the main project
if not meson.is_subproject() or get_option('tools')
  meltune_exe = executable('meltune', 'src/main.cpp',
    dependencies: meltune_dep,
    install: true)

  # spsa method comparison - `meltune-spsa-sim --grid` sweeps the adam settings
  spsa_sim = executable('meltune-spsa-sim', 'tests/spsa_sim.cpp',
    dependencies: meltune_dep)
endif

if not meson.is_subproject()
  catch2_dep = dependency('catch2-with-main', version: '>=3.0', default_options: ['tests=false', 'install=false'])

  unit_tests = executable('meltune-unit-tests',
    'tests/unit/test_trace.cpp',
    'tests/unit/test_trace_disabled.cpp',
    'tests/unit/test_dataset.cpp',
    'tests/unit/test_model.cpp',
    'tests/unit/test_optimizer.cpp',
    'tests/unit/test_parallel.cpp',
    'tests/unit/test_tuner.cpp',
    'tests/unit/test_options.cpp',
    'tests/unit/test_output.cpp',
    'tests/unit/test_spsa.cpp',
    'tests/unit/test_book.cpp',
    'tests/unit/test_header.cpp',
    'tests/unit/test_engine.cpp',
    'tests/unit/test_uci.cpp',
    dependencies: [meltune_dep, catch2_dep])
  test('unit', unit_tests, timeout: 600, args: ['--reporter', 'console', '--durations', 'yes'])

  test('tunable', executable('meltune-tunable-test', 'tests/unit/test_tunable.cpp',
    dependencies: [meltune_dep, catch2_dep]))
  test('tunable-spsa', executable('meltune-tunable-test-spsa', 'tests/unit/test_tunable.cpp',
    dependencies: [meltune_dep, catch2_dep], cpp_args: ['-DMELTUNE_SPSA']))

  test('spsa-sim', spsa_sim, args: ['--quick'], timeout: 300)

  make_testdata = executable('meltune-make-testdata', 'tests/cli/make_testdata.cpp',
    dependencies: meltune_dep)
  # the fake engine shares the unit tests' helpers, which include catch2's headers
  fake_engine = executable('meltune-fake-engine', 'tests/cli/fake_engine.cpp',
    dependencies: [meltune_dep, catch2_dep.partial_dependency(compile_args: true, includes: true)])
  test('cli', find_program('sh'), args: [files('tests/cli/cli_test.sh'), meltune_exe, make_testdata, fake_engine], timeout: 300)
endif
