"""Compare pinned PyTorch's import-time group capture in fresh real ranks."""

import os
import socket
import subprocess
import sys

WORKER = r'''
import gc
import importlib
import inspect
import json
import os
import sys
import weakref
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

rank, port, timing = sys.argv[1:]
rank, port = int(rank), int(port)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
os.environ['GLOO_SOCKET_IFNAME'] = 'lo'
if timing == 'before':
    importlib.import_module('torch.distributed.nn.functional')
dist.init_process_group('gloo', init_method=f'tcp://127.0.0.1:{port}',
                        world_size=2, rank=rank, timeout=timedelta(seconds=15))
functional = importlib.import_module('torch.distributed.nn.functional')
pg = dist.group.WORLD
ref = weakref.ref(pg)
captured = []
for name, function in vars(functional).items():
    if callable(function) and any(value is pg for value in getattr(inspect.unwrap(function), '__defaults__', ()) or ()):
        captured.append(name)
del pg
dist.barrier()
dist.destroy_process_group()
gc.collect()
native = []
for task in Path('/proc/self/task').iterdir():
    try:
        name = (task / 'comm').read_text().strip()
    except FileNotFoundError:
        continue
    if name in {'gloo_tcp_loop', 'pt_gloo_runloop', 'pt_tcpstore_uv'}:
        native.append(name)
print(json.dumps({'rank': rank, 'torch': torch.__version__, 'import_timing': timing,
                  'captured_function_defaults': sorted(captured),
                  'group_live_after_destroy': ref() is not None,
                  'retained_group_reference_count': sys.getrefcount(ref()) - 1 if ref() is not None else 0,
                  'native_group_threads_after_destroy': sorted(native)}, sort_keys=True), flush=True)
if timing == 'before':
    assert not captured and ref() is None and not native
else:
    assert len(captured) == 10 and ref() is not None and native
'''


def main():
    for timing in ("after", "before"):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        environment = os.environ.copy()
        environment.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        workers = []
        try:
            for rank in range(2):
                workers.append(
                    subprocess.Popen(
                        [sys.executable, "-c", WORKER, str(rank), str(port), timing],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        env=environment,
                    )
                )
            for worker in workers:
                output, error = worker.communicate(timeout=30)
                print(output, end="", flush=True)
                assert worker.returncode == 0, error
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.kill()
                worker.communicate(timeout=10)


if __name__ == "__main__":
    main()
