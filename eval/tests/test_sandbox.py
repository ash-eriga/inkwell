import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluator_fixtures import EVAL_DIR
from inkwell_eval.sandbox import SandboxUnavailable, UnixHttpConnection, official_command


class OfficialIsolationTests(unittest.TestCase):
    def test_cuda_runtime_binding_exposes_only_the_selected_file(self):
        with tempfile.TemporaryDirectory(prefix="inkwell-cuda-runtime-") as tmp:
            root = Path(tmp)
            model, work = root / "model", root / "work"
            model.mkdir()
            work.mkdir()
            runtime = root / "libcudart.so.12"
            runtime.write_text("runtime")
            (root / "private").write_text("not mounted")
            exe = "/usr/bin/python3"
            program = (
                "import os; from pathlib import Path;"
                "assert os.environ['LD_LIBRARY_PATH']=='/inkwell-cuda';"
                "assert list(Path('/inkwell-cuda').iterdir())==[Path('/inkwell-cuda/libcudart.so.12')];"
                "assert Path('/inkwell-cuda/libcudart.so.12').read_text()=='runtime';"
                f"assert not Path({str(root / 'private')!r}).exists()"
            )
            args = [exe, "-c", program, "--model", str(model)]
            with patch.dict("os.environ", {"INKWELL_EVAL_CUDART": str(runtime)}):
                subprocess.run(official_command(args, exe, str(model), work), check=True, timeout=5)
            with patch.dict("os.environ", {"INKWELL_EVAL_CUDART": "relative"}):
                with self.assertRaisesRegex(SandboxUnavailable, "absolute CUDA runtime"):
                    official_command(args, exe, str(model), work)

    def test_run_and_serve_cannot_read_grader_files_or_use_host_network(self):
        with tempfile.TemporaryDirectory(prefix="inkwell-boundary-") as tmp:
            root = Path(tmp)
            marker = root / "grader-marker"
            marker.write_text("private")
            model = root / "qwen4-35b-a3b-exl3-v2-16GB"
            model.mkdir()
            candidate = root / "candidate"
            candidate.write_text(
                "#!/usr/bin/python3\n"
                "import http.server, pathlib, socket, sys\n"
                f"assert not pathlib.Path({str(marker)!r}).exists()\n"
                f"assert not pathlib.Path({str(EVAL_DIR)!r}).exists()\n"
                "assert [name for _, name in socket.if_nameindex()] == ['lo']\n"
                "model = pathlib.Path(sys.argv[sys.argv.index('--model')+1])\n"
                "assert model.is_dir() and model.name == 'qwen4-35b-a3b-exl3-v2-16GB'\n"
                "if sys.argv[1]=='run': print('isolated')\n"
                "else:\n"
                "    port = int(sys.argv[sys.argv.index('--port')+1])\n"
                "    http.server.HTTPServer(('127.0.0.1', port), "
                "http.server.SimpleHTTPRequestHandler).serve_forever()\n"
            )
            candidate.chmod(0o755)
            work = root / "episode"
            work.mkdir()
            run = [str(candidate), "run", "--model", str(model)]
            result = subprocess.run(
                official_command(run, str(candidate), str(model), work),
                capture_output=True, text=True, check=True, timeout=5,
            )
            self.assertEqual(result.stdout, "isolated\n")
            sock = work / "h.sock"
            (work / "health").write_text("ok")
            serve = [str(candidate), "serve", "--model", str(model), "--port", "0"]
            with subprocess.Popen(
                official_command(serve, str(candidate), str(model), work, sock),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            ) as proc:
                try:
                    for _ in range(50):
                        conn = UnixHttpConnection(sock, 0.2)
                        try:
                            conn.request("GET", "/health")
                            response = conn.getresponse()
                            self.assertEqual(response.status, 200)
                            self.assertEqual(response.read(), b"ok")
                            break
                        except OSError:
                            self.assertIsNone(proc.poll(), "sandboxed HTTP server exited")
                            time.sleep(0.03)
                        finally:
                            conn.close()
                    else:
                        self.fail("sandboxed HTTP server did not become ready")
                finally:
                    proc.terminate()
                    proc.wait(timeout=5)
