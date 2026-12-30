"""When does the TBG worker start? Needs no GPU, ComfyUI, torch or pip packages.

Run from the repo root: python tests/test_worker_startup.py

The real __init__.py and TBG/SERVERS controller run in a fresh interpreter.
ComfyUI, the node modules and the compiled worker app are replaced by stubs;
the stub worker is a real process that listens on a real port.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

STUBS = {
    # ComfyUI and third-party modules
    "folder_paths.py": """
        import os
        def get_temp_directory():
            return os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp")
    """,
    "comfy/__init__.py": "",
    "comfy/cli_args.py": """
        import os
        from types import SimpleNamespace
        args = SimpleNamespace(cpu=os.environ["TEST_CPU_MODE"] == "1")
    """,
    "comfy_api/__init__.py": "",
    "comfy_api/v0_0_2.py": "ComfyExtension = io = ui = None",
    "cloudpickle.py": "from pickle import dumps, loads",
    "torch.py": """
        from types import SimpleNamespace
        cuda = SimpleNamespace(is_available=lambda: False)
    """,
    # Parts of the pack that need torch or the compiled app
    "custom_nodes/tbg_pack/py/__init__.py": "",
    "custom_nodes/tbg_pack/py/api/__init__.py": "",
    "custom_nodes/tbg_pack/py/api/tbg_gguf_install_routes.py": "",
    "custom_nodes/tbg_pack/py/utils/__init__.py": "",
    "custom_nodes/tbg_pack/py/utils/version.py": "VERSION = 'test'",
    "custom_nodes/tbg_pack/py/v3/__init__.py": "",
    "custom_nodes/tbg_pack/py/v3/extension.py": "async def comfy_entrypoint(): pass",
    "custom_nodes/tbg_pack/TBG/__init__.py": "",
    "custom_nodes/tbg_pack/TBG/SERVERS/__init__.py": "",
    "custom_nodes/tbg_pack/TBG/CALLBACKS/__init__.py": "",
    "custom_nodes/tbg_pack/TBG/CALLBACKS/constants.py": "def get_tbg(tiler_id): pass",
    "custom_nodes/tbg_pack/TBG/SERVERS/WORKER_proxy.py": """
        import pickle, socket, struct, sys
        server = socket.create_server(("127.0.0.1", int(sys.argv[1])))
        while True:
            conn, _ = server.accept()
            with conn:
                head = conn.recv(8)
                if not head:
                    continue  # readiness check
                size, data = struct.unpack("!Q", head)[0], b""
                while len(data) < size:
                    chunk = conn.recv(size - len(data))
                    if not chunk:
                        sys.exit("client closed the connection early")
                    data += chunk
                reply = pickle.dumps("pong:" + pickle.loads(data)["method_name"])
                conn.sendall(struct.pack("!Q", len(reply)) + reply)
    """,
}

REAL_FILES = [
    "__init__.py",
    "TBG/SERVERS/WORKER_server.py",
    "TBG/SERVERS/COMFYUI_server.py",
]

PROBE = """
    import json, sys
    events = []
    def record(event, args):
        if event == "socket.bind":
            events.append("bind")
        elif event == "subprocess.Popen" and "WORKER_proxy.py" in str(args[1]):
            events.append("spawn")
    sys.addaudithook(record)

    import tbg_pack
    from tbg_pack.TBG.SERVERS.WORKER_server import WORKER, TBG_Controller

    at_import = list(events)
    running = TBG_Controller._worker_process is not None
    reply = WORKER.id(None).AnyClass.ping() if "call" in sys.argv else None
    print("RESULT " + json.dumps({
        "at_import": at_import,
        "running_after_import": running,
        "reply": reply,
        "spawns": events.count("spawn"),
    }))
"""


class WorkerStartupTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="tbg_test_"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        for name, source in {**STUBS, "probe.py": PROBE}.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(source), encoding="utf-8")
        for name in REAL_FILES:
            shutil.copyfile(REPO / name, self.root / "custom_nodes/tbg_pack" / name)

    def load_pack(self, *, cpu, call=False):
        env = dict(os.environ, TEST_CPU_MODE="1" if cpu else "0")
        env["PYTHONPATH"] = str(self.root / "custom_nodes")
        proc = subprocess.run(
            [sys.executable, str(self.root / "probe.py"), *(["call"] if call else [])],
            env=env, capture_output=True, text=True, encoding="utf-8", timeout=60,
        )
        # Exit code 0 also covers the atexit cleanup.
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)
        line = next(l for l in proc.stdout.splitlines() if l.startswith("RESULT "))
        return json.loads(line[len("RESULT "):])

    def test_cpu_mode_starts_nothing_at_import(self):
        result = self.load_pack(cpu=True)
        self.assertEqual(result["at_import"], [])
        self.assertFalse(result["running_after_import"])

    def test_cpu_mode_starts_worker_on_first_use(self):
        result = self.load_pack(cpu=True, call=True)
        self.assertEqual(result["at_import"], [])
        self.assertEqual(result["reply"], "pong:ping")
        self.assertEqual(result["spawns"], 1)

    def test_gpu_mode_starts_worker_at_import_and_reuses_it(self):
        result = self.load_pack(cpu=False, call=True)
        self.assertIn("spawn", result["at_import"])
        self.assertIn("bind", result["at_import"])
        self.assertTrue(result["running_after_import"])
        self.assertEqual(result["reply"], "pong:ping")
        self.assertEqual(result["spawns"], 1)


if __name__ == "__main__":
    unittest.main()
