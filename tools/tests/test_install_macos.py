#!/usr/bin/env python3
"""Exercise install-macos.sh failures and reruns without network or host installs.

These process mocks cover setup control flow, not native macOS acceptance.
The normal installer and tier verification run unchanged in a disposable tree.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

REPOSITORY = Path(__file__).resolve().parents[2]
DRIVER = r'''
import json, os, pathlib, sys
name = pathlib.Path(sys.argv[0]).name
args = sys.argv[1:]
root = pathlib.Path(os.environ['MAC_TEST_ROOT'])
with (root / 'calls.jsonl').open('a') as f:
    f.write(json.dumps([name, args]) + '\n')
fault = os.environ.get('MAC_TEST_FAULT', '')
def executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
def proxy(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(root / 'driver')
if name == 'uname':
    print(os.environ.get('MAC_TEST_OS', 'Darwin') if args == ['-s']
          else os.environ.get('MAC_TEST_ARCH', 'arm64'))
elif name == 'sw_vers': print(os.environ.get('MAC_TEST_VERSION', '15.0'))
elif name == 'sysctl':
    if args[-1] == 'sysctl.proc_translated': print(int(fault == 'rosetta'))
    else: print('SSE3 POPCNT')
elif name == 'xcode-select':
    if args == ['-p']:
        if fault in ('clt', 'dialog'): sys.exit(1)
        print(root / 'Apple tools')
    elif fault == 'dialog': sys.exit(1)
elif name == 'xcrun':
    if fault == 'sdk': sys.exit(1)
    if fault == 'licence':
        sys.stderr.write("You have not agreed to the Xcode license agreements, please run"
                         " 'sudo xcodebuild -license' from within a Terminal window to review"
                         " and agree to the Xcode license agreements.\n")
        sys.exit(69)
    print(root / ('SDK' if '--show-sdk-path' in args else 'fake bin/clang'))
elif name == 'clang':
    if fault == 'link': sys.exit(9)
    executable(pathlib.Path(args[args.index('-o') + 1]), '#!/bin/sh\nexit 0\n')
elif name == 'curl':
    path = pathlib.Path(args[args.index('-o') + 1])
    if fault == 'download':
        path.write_text('touch "' + str(root / 'PARTIAL_EXECUTED') + '"\n')
        sys.exit(22)
    path.write_text('"' + str(root / 'driver') + '" bootstrap "$@"\n')
elif name == 'driver' and args[0] == 'bootstrap':
    if fault == 'bootstrap': sys.exit(8)
    proxy(pathlib.Path(os.environ['CARGO_HOME']) / 'bin/rustup')
elif name == 'rustup':
    components = root / 'installed components.json'
    if args[:2] == ['component', 'list']:
        if not components.exists(): sys.exit(1)
        print('\n'.join(json.loads(components.read_text())))
    elif args[:2] == ['toolchain', 'install']:
        if fault == 'toolchain': sys.exit(7)
        host = args[2].split('-', 1)[1]
        requested = args[args.index('--component') + 1].split(',') if '--component' in args else []
        components.write_text(json.dumps([c + '-' + host for c in
                                         ['cargo', 'rustc', 'rust-std'] + requested]))
        for tool in ('cargo', 'rustc'):
            path = root / 'toolchain bin' / tool
            if not path.exists(): proxy(path)
    elif args[0] == 'which': print(root / 'toolchain bin' / args[-1])
elif name == 'rustc':
    if args == ['--version']: print('rustc ' + ('0.0.0' if fault == 'version' else '1.97.1') + ' (mock)')
    else: print('host: ' + ('x86_64' if os.environ.get('MAC_TEST_ARCH') == 'x86_64' else 'aarch64') + '-apple-darwin')
elif name == 'cargo':
    assert not any(k in os.environ for k in ('RUSTUP_TOOLCHAIN', 'CARGO_BUILD_TARGET', 'CARGO_ENCODED_RUSTFLAGS'))
    assert os.environ.get('RUSTC') == str(root / 'toolchain bin/rustc'), 'build did not use the verified compiler'
    assert args[0] == 'build' and '--release' in args and '--offline' in args and '--locked' in args
    if fault == 'build': sys.exit(6)
    executable(pathlib.Path(os.environ['CARGO_TARGET_DIR']) / 'release/janus',
        '#!/bin/sh\nif [ "${1-}" = --version ]; then\n'
        'printf "NNUE backend: scalar\\n"\nelse\n'
        'cat >/dev/null\nprintf "info string NNUE backend: scalar\\nuciok\\nreadyok\\n"\nfi\n')
else: raise SystemExit('unexpected command: ' + name)
'''


class SetupTest(unittest.TestCase):
    """Run every setup in paths with spaces; preserve unrelated user settings."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix='mac setup ')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.tree = self.root / 'Janus source'
        (self.tree / 'scripts/build').mkdir(parents=True)
        shutil.copyfile(REPOSITORY / 'install-macos.sh', self.tree / 'install-macos.sh')
        for name in ('build/install.sh', 'build/installer_common.sh', 'backend_tier.sh'):
            shutil.copyfile(REPOSITORY / 'scripts' / name, self.tree / 'scripts' / name)
        shutil.copyfile(REPOSITORY / 'rust-toolchain.toml', self.tree / 'rust-toolchain.toml')
        (self.root / 'SDK').mkdir()
        self.bin = self.root / 'fake bin'
        self.bin.mkdir()
        driver = self.root / 'driver'
        driver.write_text(f'#!{sys.executable}\n' + DRIVER)
        driver.chmod(0o755)
        for name in ('uname', 'sw_vers', 'sysctl', 'xcode-select', 'xcrun', 'clang', 'curl'):
            (self.bin / name).symlink_to(driver)
        # Real rustup must never be visible, even on a machine that has it.
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(('CARGO_', 'RUSTUP_', 'MAC_TEST_'))}
        self.env.update(PATH=f'{self.bin}:/usr/bin:/bin', MAC_TEST_ROOT=str(self.root),
                        HOME=str(self.root / 'user home'), CARGO_HOME=str(self.root / 'cargo home'),
                        CARGO_TARGET_DIR=str(self.root / 'build output'),
                        JANUS_APPLE_TOOLS_WAIT_SECONDS='1', JANUS_APPLE_TOOLS_POLL_SECONDS='1',
                        RUSTUP_TOOLCHAIN='unrelated', CARGO_BUILD_TARGET='wrong-target',
                        CARGO_ENCODED_RUSTFLAGS='wrong flags')
        self.env.pop('DESTDIR', None)
        self.env.pop('JANUS_INSTALL_PREFIX', None)

    def run_setup(self, fault: str = '', **updates: str) -> subprocess.CompletedProcess[str]:
        """Run from outside the tree using the real installer with mocked tools."""
        env = {**self.env, 'MAC_TEST_FAULT': fault, **updates}
        return subprocess.run(['/bin/bash', str(self.tree / 'install-macos.sh'),
                               '--prefix', str(self.root / 'installed release')],
                              cwd=self.root, env=env, text=True, capture_output=True, timeout=15)

    def calls(self) -> list[list]:
        """Read exact external commands requested by this setup."""
        return [json.loads(line) for line in (self.root / 'calls.jsonl').read_text().splitlines()]

    def test_fresh_install_and_rerun_reach_installed_engine(self) -> None:
        first = self.run_setup()
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        calls = self.calls()
        bootstrap = next(args for name, args in calls if name == 'driver')
        self.assertIn('--no-modify-path', bootstrap)
        self.assertIn('none', bootstrap)
        self.assertIn('https://sh.rustup.rs', next(a for n, a in calls if n == 'curl'))
        install = next(a for n, a in calls if n == 'rustup' and a[0] == 'toolchain')
        self.assertIn('1.97.1-aarch64-apple-darwin', install)
        self.assertIn('--no-self-update', install)
        self.assertIn('--profile', install)
        self.assertEqual(install[install.index('--profile') + 1], 'minimal')
        self.assertNotIn('--component', install)
        second = self.run_setup()
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        self.assertEqual(sum(n == 'curl' for n, _ in self.calls()), 1)
        self.assertIn('SUCCESS', second.stdout)
        self.assertFalse((Path(self.env['HOME']) / '.profile').exists())

    def test_existing_rustup_skips_bootstrap_and_builds_intel(self) -> None:
        (self.bin / 'rustup').symlink_to(self.root / 'driver')
        result = self.run_setup(MAC_TEST_ARCH='x86_64')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(any(n == 'curl' for n, _ in self.calls()))
        self.assertTrue(any('1.97.1-x86_64-apple-darwin' in a for n, a in self.calls() if n == 'rustup'))

    def test_complete_toolchain_reruns_without_downloads(self) -> None:
        first = self.run_setup()
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        # Installation fails when the download service is unavailable. Reusing
        # an installed pin must never invoke that network operation again.
        second = self.run_setup('toolchain')
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        self.assertEqual(sum(n == 'rustup' and a[:2] == ['toolchain', 'install']
                             for n, a in self.calls()), 1)
        self.assertIn('SUCCESS', second.stdout)

    def test_inherited_compiler_cannot_replace_the_verified_pin(self) -> None:
        result = self.run_setup(RUSTC=str(self.root / 'unrelated compiler'),
                                CARGO_BUILD_RUSTC=str(self.root / 'configured compiler'))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('SUCCESS', result.stdout)
        self.assertTrue(any(n == 'cargo' for n, _ in self.calls()))

    def test_missing_component_is_obtained_before_reusing_toolchain(self) -> None:
        first = self.run_setup()
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        components = self.root / 'installed components.json'
        installed = json.loads(components.read_text())
        components.write_text(json.dumps([c for c in installed if not c.startswith('rust-std-')]))
        offline = self.run_setup('toolchain')
        self.assertNotEqual(offline.returncode, 0)
        self.assertNotIn('SUCCESS', offline.stdout)
        repaired = self.run_setup()
        self.assertEqual(repaired.returncode, 0, repaired.stdout + repaired.stderr)
        self.assertIn('rust-std-aarch64-apple-darwin', json.loads(components.read_text()))
        self.assertEqual(self.run_setup('toolchain').returncode, 0)

    def test_apple_installer_request_exits_for_dialog_then_resumes(self) -> None:
        for fault in ('clt', 'sdk', 'dialog'):
            with self.subTest(fault=fault):
                result = self.run_setup(fault)
                self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
                self.assertIn('rerun', result.stderr)
        self.assertIn(['xcode-select', ['--install']], self.calls())
        self.assertFalse(any(n == 'curl' for n, _ in self.calls()))
        self.assertEqual(self.run_setup().returncode, 0)

    def test_an_unaccepted_xcode_licence_stops_before_the_wait(self) -> None:
        # No install window can accept the licence, so the run must not wait for one.
        result = self.run_setup('licence')
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn('sudo xcodebuild -license accept', result.stderr)
        self.assertIn('You have not agreed to the Xcode license agreements', result.stderr)
        self.assertNotIn('waiting for Apple', result.stdout)
        self.assertNotIn(['xcode-select', ['--install']], self.calls())
        self.assertFalse(any(n == 'curl' for n, _ in self.calls()))

    def test_failures_never_report_a_ready_release(self) -> None:
        for fault in ('link', 'download', 'bootstrap', 'toolchain', 'version', 'build'):
            with self.subTest(fault=fault):
                result = self.run_setup(fault)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn('SUCCESS', result.stdout)
                self.assertIn('FAILED', result.stderr)
        self.assertFalse((self.root / 'PARTIAL_EXECUTED').exists())

    def test_os_floors_refuse_before_installing_tools(self) -> None:
        for machine, version in (('x86_64', '10.11'), ('arm64', '10.15'), ('arm64', 'unknown')):
            with self.subTest(machine=machine, version=version):
                result = self.run_setup(MAC_TEST_ARCH=machine, MAC_TEST_VERSION=version)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('macOS', result.stderr)
        self.assertFalse(any(n in ('curl', 'rustup', 'xcode-select') for n, _ in self.calls()))
        supported = self.run_setup(MAC_TEST_ARCH='x86_64', MAC_TEST_VERSION='10.12')
        self.assertEqual(supported.returncode, 0, supported.stdout + supported.stderr)

    def test_default_command_installs_under_user_home(self) -> None:
        result = subprocess.run(['/bin/bash', str(self.tree / 'install-macos.sh')],
                                cwd=self.root, env=self.env, text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((Path(self.env['HOME']) / '.local/bin/janus').is_file())

    def test_printed_commands_name_a_prefix_from_the_environment(self) -> None:
        prefix = self.root / 'environment prefix'
        env = {**self.env, 'JANUS_INSTALL_PREFIX': str(prefix)}
        command = ['/bin/bash', str(self.tree / 'install-macos.sh')]
        failed = subprocess.run(command, cwd=self.root, env={**env, 'MAC_TEST_FAULT': 'build'},
                                text=True, capture_output=True, timeout=15)
        self.assertNotEqual(failed.returncode, 0, failed.stdout + failed.stderr)
        lines = failed.stderr.splitlines()
        rerun = lines[next(i for i, line in enumerate(lines) if 'continues from there:' in line) + 1]
        self.assertEqual(shlex.split(rerun), ['bash', 'install-macos.sh', '--prefix', str(prefix)])
        installed = subprocess.run(command, cwd=self.root, env=env, text=True,
                                   capture_output=True, timeout=15)
        self.assertEqual(installed.returncode, 0, installed.stdout + installed.stderr)
        self.assertTrue((prefix / 'bin/janus').is_file())
        uninstall = next(line for line in installed.stdout.splitlines()
                         if 'Uninstall:' in line).split('Uninstall:', 1)[1].strip()
        self.assertEqual(shlex.split(uninstall),
                         ['bash', 'install-macos.sh', '--uninstall', '--prefix', str(prefix)])
        # Typed where the variable is not set, it removes that same install.
        removed = subprocess.run(['/bin/bash', '-c', uninstall], cwd=self.tree, env=self.env,
                                 text=True, capture_output=True, timeout=15)
        self.assertEqual(removed.returncode, 0, removed.stdout + removed.stderr)
        self.assertFalse((prefix / 'bin/janus').exists())

    def test_unsupported_platform_and_rosetta_do_not_install(self) -> None:
        for updates in ({'MAC_TEST_OS': 'Linux'}, {'MAC_TEST_ARCH': 'i386'},
                        {'MAC_TEST_ARCH': 'x86_64', 'MAC_TEST_FAULT': 'rosetta'}):
            with self.subTest(updates=updates):
                env = {**self.env, **updates}
                result = subprocess.run(['/bin/bash', str(self.tree / 'install-macos.sh')],
                                        env=env, text=True, capture_output=True, timeout=15)
                self.assertNotEqual(result.returncode, 0)
        self.assertFalse(any(n in ('curl', 'rustup', 'xcode-select') for n, _ in self.calls()))


if __name__ == '__main__':
    unittest.main()
