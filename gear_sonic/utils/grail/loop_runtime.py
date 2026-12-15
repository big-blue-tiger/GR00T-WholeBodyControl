"""Process and single-GPU lifetime management for the GRAIL loop."""

from contextlib import contextmanager
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

LOG = logging.getLogger("grail.loop")
ROOT = Path(__file__).resolve().parents[3]


def memory_mib(gpu):
    result = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used,memory.free,memory.total",
         "--format=csv,noheader,nounits"], text=True, timeout=10,
    )
    used, free, total = map(int, result.strip().split(","))
    return used, free, total


@contextmanager
def child(command, env, log, cwd=ROOT):
    """Only signal this subprocess group. Forward cancellation to its workers."""
    command = list(map(str, command))
    LOG.info("launch %s", " ".join(command[:26]) + (" ..." if len(command) > 26 else ""))
    with log.open("ab", buffering=0) as stream:
        process = subprocess.Popen(command, env=env, cwd=cwd, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            yield process
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()


def wait_ready(process, path, timeout):
    deadline = time.monotonic() + timeout
    while not path.is_file():
        if process.poll() is not None:
            raise RuntimeError(f"child exited with {process.returncode} before {path.name}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"timeout waiting for {path.name}")
        time.sleep(0.5)


class MemoryLimit(RuntimeError):
    pass


class Runtime:
    def __init__(self, cfg, work, log):
        self.cfg, self.work, self.log = cfg, work, log
        self.budget = cfg["gpu_target_gib"] * 1024
        self.guard = self.server = None
        self.env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(cfg["gpu"]), PYTHONUNBUFFERED="1",
                        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        repo = Path(cfg["gr00t_repo"])
        # Isaac Sim bundles native extensions for a different Python version.
        self.train_env = dict(
            self.env, PYTHONPATH=os.pathsep.join([str(repo), str(ROOT)]),
            HF_HUB_CACHE=str(repo / "models/hf-cache"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
            GROOT_PATCH_MISTRAL="1", GROOT_HF_LOCAL_FIRST="1", NO_ALBUMENTATIONS_UPDATE="1",
        )

    @contextmanager
    def grail(self):
        size = self.cfg["grail_reserve_gib"]
        if not size:
            yield
            return
        used, free, total = memory_mib(self.cfg["gpu"])
        if min(free, self.budget - used, total - used) < (size + 2) * 1024:
            LOG.warning("insufficient headroom for %s GiB temporary allocation, keeping memory free", size)
            yield
            return
        ready = self.work / "allocation.ready"
        ready.unlink(missing_ok=True)
        # Check the original parent even after SIGKILL or a lost SSH session.
        command = [sys.executable, "-c", """
import os, pathlib, sys, time, torch
parent, size, ready = sys.argv[1:]
allocation = torch.empty(int(size) * 1024**3, dtype=torch.uint8, device='cuda')
pathlib.Path(ready).touch()
while os.getppid() == int(parent):
    time.sleep(1)
""", os.getpid(), size, ready]
        with child(command, self.env, self.log) as process:
            try:
                wait_ready(process, ready, 120)
                self.guard = process
                yield
            finally:
                self.guard = None
                ready.unlink(missing_ok=True)
        LOG.info("temporary allocation released, GPU used/free/total MiB %s", memory_mib(self.cfg["gpu"]))

    @contextmanager
    def policy(self, checkpoint):
        ready = self.work / "policy.ready"
        ready.unlink(missing_ok=True)
        cmd = [self.cfg["train_python"], "-m", "gear_sonic.scripts.run_gr00t_server",
               "--model-dir", checkpoint, "--gr00t-repo", self.cfg["gr00t_repo"],
               "--port", self.cfg["port"], "--ready-file", ready, "--device", "cuda:0"]
        if self.cfg["compile_policy"]:
            cmd.append("--compile")
        with child(cmd, self.train_env, self.log) as process:
            try:
                wait_ready(process, ready, 1200)
                self.server = process
                yield
            finally:
                self.server = None
                ready.unlink(missing_ok=True)

    def run(self, module, *args, training=False, adaptive=False, on_tick=None):
        python = self.cfg["train_python"] if training else sys.executable
        env = self.train_env if training else self.env
        cwd = self.cfg["gr00t_repo"] if training else ROOT
        peak, over, tick = 0, 0, 0
        command = [python, "-m", module, *args]
        with child(command, env, self.log, cwd) as process:
            while process.poll() is None:
                try:
                    process.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    pass
                used, free, _ = memory_mib(self.cfg["gpu"])
                peak = max(peak, used)
                over = over + 1 if used > self.budget else 0
                if tick % 30 == 0:
                    LOG.info("%s GPU used=%d free=%d peak=%d MiB", module, used, free, peak)
                if self.guard and self.guard.poll() is None and (over or free < 2048):
                    LOG.warning("releasing temporary allocation early")
                    self.guard.terminate()
                    self.guard.wait(timeout=15)
                if self.server and self.server.poll() is not None:
                    raise RuntimeError("GR00T server terminated during evaluation")
                if adaptive and (over >= 3 or free < 512):
                    raise MemoryLimit(f"GPU memory pressure at {used} MiB")
                if on_tick and tick % 10 == 0:
                    on_tick()
                tick += 1
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, list(map(str, command[:6])))
        LOG.info("%s finished, sampled peak %d MiB", module, peak)
        return peak
