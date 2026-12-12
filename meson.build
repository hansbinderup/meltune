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

# the standalone tuner and the self test are only built when meltune is the main project
if not meson.is_subproject() or get_option('tools')
  meltune_exe = executable('meltune', 'src/main.cpp',
    dependencies: meltune_dep,
    install: true)

  selftest = executable('meltune-selftest', 'tests/selftest.cpp',
    dependencies: meltune_dep)
  test('selftest', selftest)

  spsa_sim = executable('meltune-spsa-sim', 'tests/spsa_sim.cpp',
    dependencies: meltune_dep)
  test('spsa-sim', spsa_sim, args: ['--quick'])

  test('tunable', executable('meltune-tunable-test', 'tests/tunable_test.cpp', dependencies: meltune_dep))
  test('tunable-spsa', executable('meltune-tunable-test-spsa', 'tests/tunable_test.cpp',
    dependencies: meltune_dep, cpp_args: ['-DMELTUNE_SPSA']))
endif
