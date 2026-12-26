"""Exercise the installer with tiny local image layers, without Docker or a GPU."""

import hashlib
import io
import json
import tarfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tests.fixtures import TemporaryWorkspace
from tool import install_nurec as installer


class NuRecInstallTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        tmp = Path(self.stack.enter_context(TemporaryWorkspace())).resolve()
        self.deps = tmp / "deps with spaces"
        self.root = self.deps / "nurec" / installer.VERSION
        self.image = tmp / "cache"
        self.image.mkdir()
        self.stack.enter_context(redirect_stdout(io.StringIO()))

    def make_image(self):
        main = installer.MAIN
        parts = {
            0: {"usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2": b"loader"},
            5: {"usr/local/cuda/compat/libcuda.so.1": b"compat"},
            7: {main / "_run.venv/bin/python3": b"python"},
            30: {
                installer.VERSION_FILE: b'file = Path("/version_file.yaml")',
                main / "configs/apps/prod/Hyperion-8.1/car2sim_lidarfree.yaml": b"recipe",
            },
            32: {"version_file.yaml": b"version"},
        }
        digests = []
        for index in range(33):
            data = io.BytesIO()
            with tarfile.open(fileobj=data, mode="w:gz") as layer:
                for name, content in parts.get(index, {}).items():
                    member = tarfile.TarInfo(str(name))
                    member.size = len(content)
                    layer.addfile(member, io.BytesIO(content))
            digest = hashlib.sha256(data.getvalue()).hexdigest()
            (self.image / digest).write_bytes(data.getvalue())
            digests.append("sha256:" + digest)
        manifest = {"layers": [{"digest": d} for d in digests]}
        (self.image / "manifest.json").write_text(json.dumps(manifest))
        order = "".join(d + "\n" for d in digests).encode()
        self.stack.enter_context(
            patch.object(installer, "LAYER_ORDER", hashlib.sha256(order).hexdigest())
        )
        return self.image / digests[0][7:]

    def test_install_offline_and_reuse(self):
        self.make_image()
        with patch.object(installer, "download") as download:
            self.assertEqual(installer.install(self.deps, self.image), self.root)
            self.assertIn(installer.LOCAL_VERSION, (self.root / installer.VERSION_FILE).read_text())
            self.assertEqual(installer.install(self.deps), self.root)
            download.assert_not_called()

    def test_corruption_rejected_before_extraction(self):
        self.make_image().write_bytes(b"broken")
        with (
            patch.object(installer, "unpack") as unpack,
            self.assertRaisesRegex(ValueError, "SHA-256"),
        ):
            installer.install(self.deps, self.image)
        unpack.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_existing_incomplete_directory_is_preserved(self):
        self.root.mkdir(parents=True)
        marker = self.root / "user-file"
        marker.write_text("keep")
        with self.assertRaises(ValueError):
            installer.install(self.deps)
        self.assertEqual(marker.read_text(), "keep")

    def test_failed_unpack_leaves_no_installation(self):
        self.make_image()
        with (
            patch.object(installer, "unpack", side_effect=OSError("full")),
            self.assertRaises(OSError),
        ):
            installer.install(self.deps, self.image)
        self.assertEqual(list(self.root.parent.iterdir()), [])

    def test_changed_layer_order_is_rejected(self):
        self.make_image()
        path = self.image / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["layers"].reverse()
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "linux/amd64"):
            installer.install(self.deps, self.image)
        self.assertFalse(self.root.exists())

    def test_download_uses_skopeo_directory_transport(self):
        with patch("subprocess.run") as run:
            installer.download(self.image)
        command = run.call_args.args[0]
        self.assertEqual(command[0], "skopeo")
        self.assertEqual(command[-2:], ["docker://" + installer.IMAGE, f"dir:{self.image}"])
        self.assertTrue(run.call_args.kwargs["check"])
