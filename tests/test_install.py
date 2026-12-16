"""Portable install checks, using temporary checkouts and fake dependencies."""

import json
import os
from pathlib import Path
import shutil
import signal
import select
import subprocess
import sys
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parent.parent


class InstallTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.repo = self.base / "original checkout"
        self.repo.mkdir()
        for name in ("run.sh", "start-proxy.sh", "config.env.example", "requirements.txt",
                     "host/setup-host.sh", "host/service-run.sh", "host/render-service.py",
                     "host/local-nest-mini.service",
                     "host/helper-run.sh", "host/local-nest-network.service",
                     "host/render-network-service.py"):
            target = self.repo / name
            target.parent.mkdir(exist_ok=True)
            # No executable bits: entrypoints invoked with bash must still work.
            shutil.copyfile(ROOT / name, target)

    def run_command(self, *args, env=None):
        return subprocess.run(args, cwd=self.base, env=env, text=True,
                              capture_output=True, timeout=30)

    def move(self):
        destination = self.base / 'moved % checkout $HOME "quoted" \\ path'
        self.repo.rename(destination)
        self.repo = destination

    def make_env(self, relative):
        target = self.repo / relative
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(target)],
                       check=True, capture_output=True)
        python = target / "bin/python"
        site = Path(subprocess.check_output(
            [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True).strip())
        return python, site

    def test_unit_is_rendered_again_after_move_without_modifying_template(self):
        original = self.run_command(sys.executable, str(self.repo / "host/render-service.py"))
        self.assertEqual(original.returncode, 0, original.stderr)
        old_path = str(self.repo)
        self.assertIn(old_path, original.stdout)
        self.move()
        moved = self.run_command(sys.executable, str(self.repo / "host/render-service.py"))
        self.assertEqual(moved.returncode, 0, moved.stderr)
        self.assertNotIn(old_path, moved.stdout)
        self.assertIn('moved %% checkout $$HOME \\"quoted\\" \\\\ path', moved.stdout)
        self.assertNotIn("@SERVICE_RUN@", moved.stdout)
        self.assertEqual((self.repo / "host/local-nest-mini.service").read_bytes(),
                         (ROOT / "host/local-nest-mini.service").read_bytes())
        if shutil.which("systemd-analyze"):
            unit = self.base / "local-nest-mini.service"
            unit.write_text(moved.stdout)
            # The managed Nest unit now depends on the shared gateway.
            (self.base / "local-infra-gateway.service").write_text(
                "[Service]\nType=oneshot\nExecStart=/usr/bin/true\n")
            verified = self.run_command("systemd-analyze", "verify", str(unit))
            self.assertEqual(verified.returncode, 0, verified.stderr)

    def test_missing_configuration_explains_setup_before_sudo(self):
        self.move()
        result = self.run_command("bash", str(self.repo / "run.sh"), "install")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("copy config.env.example", result.stderr)
        self.assertNotIn("sudo", result.stderr)

    def test_network_unit_uses_moved_checkout_and_only_host_helper(self):
        self.move()
        result = self.run_command(sys.executable, str(self.repo / "host/render-network-service.py"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('host/helper-run.sh', result.stdout)
        self.assertNotIn('host/service-run.sh', result.stdout)
        self.assertNotIn('.venv', result.stdout)
        self.assertIn('Requires=local-infra-gateway.service', result.stdout)
        self.assertNotIn('@HELPER_RUN@', result.stdout)
        if shutil.which("systemd-analyze"):
            unit = self.base / 'local-nest-network.service'
            unit.write_text(result.stdout)
            (self.base / 'local-infra-gateway.service').write_text(
                '[Service]\nType=oneshot\nExecStart=/usr/bin/true\n')
            verified = self.run_command('systemd-analyze', 'verify', str(unit))
            self.assertEqual(verified.returncode, 0, verified.stderr)

    def test_container_helper_uses_stdlib_runtime_and_shared_gateway(self):
        self.move()
        (self.repo / 'config.env').write_text(
            'NEST_MAC=aa:bb:cc:dd:ee:ff\nPC_IP=192.0.2.2\n'
            'GATEWAY=192.0.2.1\nINTERFACE=test0\n')
        commands = self.base / 'commands'
        commands.mkdir()
        python = commands / 'python3'
        # Never execute real network redirection. Record the exec contract.
        python.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$CALLS"\n')
        python.chmod(0o755)
        calls = self.base / 'calls'
        result = self.run_command('bash', str(self.repo / 'host/helper-run.sh'),
            env=dict(os.environ, PATH=f'{commands}:{os.defpath}', CALLS=str(calls)))
        self.assertEqual(result.returncode, 0, result.stderr)
        invocations = calls.read_text().splitlines()
        self.assertEqual(invocations[0], '-')  # stdlib readiness check first
        self.assertIn('nest_network_helper.py', invocations[1])
        self.assertIn('--duration 0 --shared-http', invocations[1])
        self.assertIn('--nest-mac aa:bb:cc:dd:ee:ff', invocations[1])

    def test_stop_does_not_need_local_configuration(self):
        commands = self.base / "commands"
        commands.mkdir()
        for name, content in {
            "distrobox-host-exec": '#!/bin/bash\nexec "$@"\n',
            "sudo": '#!/bin/bash\nprintf "%s\\n" "$*" >> "$CALLS"\n',
        }.items():
            path = commands / name
            path.write_text(content)
            path.chmod(0o755)
        calls = self.base / "calls"
        env = dict(os.environ, PATH=f"{commands}:{os.defpath}", CALLS=str(calls))
        result = self.run_command("bash", str(self.repo / "run.sh"), "stop", env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("systemctl stop local-nest-mini.service", calls.read_text())

    def test_setup_and_proxy_ignore_stale_console_scripts_after_move(self):
        _, site = self.make_env(".venv")
        (site / "pychromecast.py").touch()
        package = site / "mitmproxy"
        (package / "tools").mkdir(parents=True)
        (package / "__init__.py").touch()
        (package / "tools/__init__.py").touch()
        (package / "tools/main.py").write_text(
            'import json, os, sys\nfrom pathlib import Path\n'
            'def mitmdump():\n'
            '    Path(os.environ["OUTPUT"]).write_text(json.dumps(sys.argv[1:]))\n')
        (package / "certs.py").write_text(
            'from pathlib import Path\nclass CertStore:\n'
            '    @staticmethod\n    def from_store(directory, *args):\n'
            '        directory = Path(directory)\n'
            '        directory.mkdir(parents=True, exist_ok=True)\n'
            '        (directory / "mitmproxy-ca.pem").write_text("test certificate")\n')
        for name in ("pip", "mitmdump"):
            launcher = self.repo / ".venv/bin" / name
            launcher.write_text(f"#!{self.repo}/missing-python\n")
            launcher.chmod(0o755)
        self.move()
        setup = self.run_command("bash", str(self.repo / "host/setup-host.sh"))
        self.assertEqual(setup.returncode, 0, setup.stderr)
        self.assertTrue((self.repo / "proxy-config/mitmproxy-ca.pem").is_file())
        output = self.base / "proxy-args.json"
        proxy = self.run_command("bash", str(self.repo / "start-proxy.sh"),
                                 env=dict(os.environ, OUTPUT=str(output)))
        self.assertEqual(proxy.returncode, 0, proxy.stderr)
        self.assertIn(str(self.repo / "nest_relay.py"), json.loads(output.read_text()))

    def test_missing_dependencies_use_python_module_pip(self):
        binary_dir = self.repo / ".venv/bin"
        binary_dir.mkdir(parents=True)
        python = binary_dir / "python"
        python.write_text('''#!/bin/bash
printf '%s\\n' "$*" >> "$CALLS"
if [[ "$*" == *'import mitmproxy'* ]]; then exit 1; fi
if [[ "$1" == -c && "$2" == *CertStore* ]]; then
  mkdir -p proxy-config
  echo 'test certificate' > proxy-config/mitmproxy-ca.pem
fi
''')
        python.chmod(0o755)
        calls = self.base / "calls"
        result = self.run_command("bash", str(self.repo / "host/setup-host.sh"),
                                  env=dict(os.environ, CALLS=str(calls)))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("-m pip install -r requirements.txt", calls.read_text())

    @staticmethod
    def wait_for_exec(pid, program, timeout=3):
        """Until the forked child runs program. Between fork and exec the child
        still has the supervisor's `trap 'exit 0' INT TERM`, which only marks the
        signal pending, and exec then drops it: a SIGTERM sent that early (by the
        test, or by cleanup() right after a fast stop signal) is lost, and
        `wait -n` or cleanup's `wait "$pid"` blocks for the whole `sleep 300`."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            name = subprocess.run(['ps', '-o', 'comm=', '-p', str(pid)], text=True,
                                  capture_output=True).stdout.strip()
            if Path(name).name == program:
                return
            time.sleep(.02)
        raise AssertionError(f'fixture child {pid} never started {program}')

    def supervise_fixture(self, child_command, stop_signal=None, stop_child=False):
        # Exercise the actual supervisor/cleanup blocks with private fixture
        # processes. Never launch the real proxy, models or network helper.
        # Fixture children get /dev/null for output so that none of them can hold
        # the pipes open and stall communicate().
        # service-run.sh removes the marker before starting; each run must create it.
        (self.repo / 'network-helper.stop').unlink(missing_ok=True)
        source = (self.repo / 'host/service-run.sh').read_text()
        start = source.index('assistant_pid=""')
        end = source.index('if [[ "$ASSISTANT_ENABLED" == 1 ]]; then', start)
        wait = source[source.index('pids=("$proxy_pid"'):]
        script = ('set -euo pipefail\n' + source[start:end]
                  + 'sleep 300 >/dev/null 2>&1 &\nproxy_pid=$!\n' + child_command
                  + '\nhelper_pid=$!\nprintf "READY %s %s\\n" "$proxy_pid" "$helper_pid"\n' + wait)
        proc = subprocess.Popen(['bash', '-c', script], cwd=self.repo, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True)
        try:
            readable, _, _ = select.select([proc.stdout], [], [], 3)
            self.assertTrue(readable, 'fixture did not become ready')
            ready = proc.stdout.readline().strip()
            self.assertTrue(ready.startswith('READY '), ready)
            proxy, helper = (int(pid) for pid in ready.split()[1:])
            if stop_child or stop_signal:
                # Signal only fully started children (see wait_for_exec).
                self.wait_for_exec(proxy, 'sleep')
                self.wait_for_exec(helper, 'sleep')
            if stop_child:
                os.kill(helper, signal.SIGTERM)
            elif stop_signal:
                proc.send_signal(stop_signal)
            output, error = proc.communicate(timeout=5)
            self.assertTrue((self.repo / 'network-helper.stop').exists())
            return proc.returncode, output, error
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=3)
            proc.stdout.close()
            proc.stderr.close()

    def test_supervisor_stop_signals_exit_cleanly(self):
        for sig in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(signal=sig):
                code, output, error = self.supervise_fixture('sleep 300 >/dev/null 2>&1 &',
                                                        stop_signal=sig)
                self.assertEqual(code, 0, error)
                self.assertNotIn('a service child exited', error)

    def test_supervisor_preserves_unexpected_child_failure(self):
        code, output, error = self.supervise_fixture("bash -c 'sleep .1; exit 7' >/dev/null 2>&1 &")
        self.assertEqual(code, 7, error)
        self.assertIn('a service child exited with status 7', error)

    def test_supervisor_does_not_mask_a_child_only_sigterm(self):
        code, output, error = self.supervise_fixture('sleep 300 >/dev/null 2>&1 &', stop_child=True)
        self.assertEqual(code, 143, error)
        self.assertIn('a service child exited with status 143', error)


if __name__ == "__main__":
    unittest.main()
