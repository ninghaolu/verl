"""Run the Eurus stdin/stdout verifier on a single Torch node."""

import argparse
import ctypes
import errno
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import tempfile
import threading
import time


MAX_REQUEST_BYTES = 16 * 1024 * 1024
MAX_OUTPUT_BYTES = 1024 * 1024
MAX_SECONDS = 10
WORKERS = 8

# Python and its loader need file reads, stdio, signals, memory allocation,
# and clocks. The program runs in a read-only filesystem with no host mounts.
PYTHON_SYSCALLS = """
access arch_prctl brk clock_getres clock_gettime clock_nanosleep close close_range
execve exit exit_group faccessat faccessat2 fcntl fstat futex getcwd getdents64
getegid geteuid getgid getgroups getpid getppid getrandom getrlimit getrusage
gettid gettimeofday getuid ioctl lseek lstat madvise mmap mprotect mremap munmap
nanosleep newfstatat open openat pread64 prlimit64 read readlink readlinkat readv
rseq rt_sigaction rt_sigprocmask rt_sigreturn sched_getaffinity set_robust_list
set_tid_address sigaltstack stat statx sysinfo times uname wait4 waitid write writev
""".split()


def write_seccomp_filter(path):
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_export_bpf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    allow = 0x7FFF0000
    default = 0x00050000 | errno.EPERM
    policy = lib.seccomp_init(default)
    if not policy:
        raise RuntimeError("Could not initialize seccomp")
    try:
        for name in PYTHON_SYSCALLS:
            number = lib.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and lib.seccomp_rule_add(policy, allow, number, 0) != 0:
                raise RuntimeError(f"Could not configure seccomp rule for {name}")
        with path.open("wb") as output:
            if lib.seccomp_export_bpf(policy, output.fileno()) != 0:
                raise RuntimeError("Could not export seccomp filter")
    finally:
        lib.seccomp_release(policy)


class PythonJudge:
    def __init__(self, work):
        self.work = work
        self.bwrap = shutil.which("bwrap")
        if self.bwrap is None:
            raise RuntimeError("Bubblewrap is required for the local Eurus verifier")
        self.policy = work / "python.seccomp"
        write_seccomp_filter(self.policy)

    def run(self, source, stdin, timeout):
        with tempfile.TemporaryDirectory(dir=self.work) as directory:
            program = Path(directory) / "submission.py"
            program.write_text(source, encoding="utf-8")
            with self.policy.open("rb") as seccomp, tempfile.TemporaryFile(dir=directory) as stdout, tempfile.TemporaryFile(dir=directory) as stderr:
                command = [
                    "/usr/bin/prlimit", "--as=536870912:536870912", f"--cpu={math.ceil(timeout) + 1}:{math.ceil(timeout) + 1}",
                    f"--fsize={MAX_OUTPUT_BYTES}:{MAX_OUTPUT_BYTES}", "--nofile=64:64", "--core=0:0", "--",
                    self.bwrap, "--unshare-user", "--unshare-all", "--disable-userns", "--assert-userns-disabled",
                    "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv",
                    "--setenv", "PATH", "/usr/bin", "--setenv", "LC_ALL", "C.UTF-8",
                    "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
                    "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/lib", "/lib",
                    "--proc", "/proc", "--dev", "/dev", "--ro-bind", str(program), "/submission.py",
                    "--remount-ro", "/", "--chdir", "/", "--seccomp", str(seccomp.fileno()),
                    "/usr/bin/python3", "-I", "-B", "-X", "utf8", "/submission.py",
                ]
                started = time.monotonic()
                try:
                    proc = subprocess.run(command, input=stdin.encode(), stdout=stdout, stderr=stderr, pass_fds=(seccomp.fileno(),), timeout=timeout)
                    status, return_code = "Finished", proc.returncode
                except subprocess.TimeoutExpired:
                    status, return_code = "TimeLimitExceeded", None
                stdout.seek(0)
                stderr.seek(0)
                return {
                    "status": status,
                    "return_code": return_code,
                    "execution_time": time.monotonic() - started,
                    "stdout": stdout.read().decode("utf-8", errors="replace"),
                    "stderr": stderr.read().decode("utf-8", errors="replace"),
                }

    def check_environment(self):
        probe = """
import os
import socket
import sys
from collections import deque

assert sys.version_info >= (3, 9)
assert not any(os.path.exists(path) for path in ('/projects', '/scratch', '/home'))
with open('/proc/net/dev') as devices:
    assert {line.split(':', 1)[0].strip() for line in devices.readlines()[2:]} <= {'lo'}
try:
    socket.socket()
except PermissionError:
    pass
else:
    raise RuntimeError('socket creation was allowed')
try:
    open('/should-not-exist', 'w')
except OSError:
    pass
else:
    raise RuntimeError('root filesystem was writable')
assert deque([4]).pop() == 4
print(int(input()) + 1)
"""
        result = self.run(probe, "41\n", 5)
        if result["return_code"] != 0 or result["stdout"] != "42\n":
            raise RuntimeError(f"Local isolation probe failed: {result}")
        if self.run("while True: pass", "", 0.5)["status"] != "TimeLimitExceeded":
            raise RuntimeError("Local isolation timeout probe failed")
        print("Local Bubblewrap verifier passed stdin/stdout, filesystem, network, and timeout probes", flush=True)


def serve(judge, ready_file):
    route = f"/{secrets.token_urlsafe(24)}/run_code"
    slots = threading.BoundedSemaphore(WORKERS)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def send_json(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            self.connection.settimeout(10)
            if not compare_digest(self.path.encode(), route.encode()):
                self.send_error(404)
                return
            if not slots.acquire(blocking=False):
                self.send_error(429)
                return
            try:
                try:
                    length = int(self.headers.get("Content-Length", "-1"))
                    if not 0 <= length <= MAX_REQUEST_BYTES:
                        raise ValueError("Invalid request size")
                    payload = json.loads(self.rfile.read(length))
                    program = payload["code"]
                    stdin = payload.get("stdin", "")
                    timeout = float(payload.get("run_timeout", MAX_SECONDS))
                    if payload["language"] != "python" or payload.get("files") or payload.get("fetch_files"):
                        raise ValueError("Expected a Python stdin/stdout request")
                    if not isinstance(program, str) or not isinstance(stdin, str) or not 0 < timeout <= MAX_SECONDS:
                        raise ValueError("Invalid code, stdin, or timeout")
                    program.encode()
                    stdin.encode()
                except (ValueError, TypeError, KeyError, AttributeError):
                    self.send_error(400)
                    return
                result = judge.run(program, stdin, timeout)
                status = "Success" if result["return_code"] == 0 else "Failed"
                self.send_json(200, {"status": status, "compile_result": None, "run_result": result})
            finally:
                slots.release()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        ready_file.write_text(f"http://127.0.0.1:{server.server_port}{route}\n", encoding="utf-8")
        print("Local verifier listening on loopback", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready-file", type=Path, help="Write the loopback URL to this private file after checking isolation")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stop_service)
    with tempfile.TemporaryDirectory(prefix="eurus-judge-") as directory:
        judge = PythonJudge(Path(directory))
        judge.check_environment()
        if args.ready_file is not None:
            serve(judge, args.ready_file)


def stop_service(_signum, _frame):
    raise SystemExit(0)


if __name__ == "__main__":
    main()
