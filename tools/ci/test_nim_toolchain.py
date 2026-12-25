"""Offline regression tests for the pinned x86 archive installer.

Fixtures replace only the digests in a disposable copy of the script, so
real SHA-256, tar extraction, failure handling and subprocesses are tested
without downloading the production compiler. The workflow also compiles a
real smoke program with the actual official binary.
"""
import hashlib
import io
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import unittest

SOURCE = Path(__file__).with_name("setup_nim_x86.sh")
FAKE_NIM = r'''#!/usr/bin/env bash
set -eu
if [[ "$1" == --version ]]; then
    echo "Nim Compiler Version ${FAKE_NIM_VERSION:-2.4.0} [Linux: amd64]"
    echo "git hash: ${FAKE_NIM_HASH:-14991af742d0833503741fd9a0918133d1bcf8a4}"
elif [[ "$1" == c ]]; then
    for arg in "$@"; do
        if [[ "$arg" == -o:* ]]; then
            printf '#!/bin/sh\necho "%s"\n' "${FAKE_NIM_SMOKE:-NIMML}" > "${arg#-o:}"
            chmod +x "${arg#-o:}"
            exit 0
        fi
    done
    exit 2
else
    exit 2
fi
'''.encode()
FAKE_CURL = r'''#!/usr/bin/env bash
set -eu
out=
while (( $# > 1 )); do
    if [[ "$1" == --output ]]; then out=$2; shift 2; else shift; fi
done
url=$1
echo "$url" >> "$CALLS"
if [[ "$url" == *version-2-4* ]]; then
    mode=$PRIMARY_MODE; file=$PRIMARY_FILE
else
    mode=$FALLBACK_MODE; file=$FALLBACK_FILE
fi
case "$mode" in
    valid) cp "$file" "$out" ;;
    corrupt) printf '<html>unavailable</html>' > "$out" ;;
    http) exit 22 ;;
    *) exit 99 ;;
esac
'''


def fixture(path, marker):
    with tarfile.open(path, "w:xz") as tar:
        for name, content, mode in [
            ("bin/nim", FAKE_NIM, 0o755),
            ("lib/system.nim", marker, 0o644),
            ("config/nim.cfg", b"", 0o644),
        ]:
            info = tarfile.TarInfo("nim-2.4.0/" + name)
            info.size = len(content)
            info.mode = mode
            tar.addfile(info, io.BytesIO(content))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ToolchainTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.primary = self.root / "primary.tar.xz"
        self.fallback = self.root / "fallback.tar.xz"
        source = SOURCE.read_text()
        for name, sha in [("primary", fixture(self.primary, b"primary")),
                          ("fallback", fixture(self.fallback, b"fallback"))]:
            source, changed = re.subn(
                rf"(?m)^readonly {name}_digest=[0-9a-f]{{64}}$",
                f"readonly {name}_digest={sha}", source)
            self.assertEqual(changed, 1)
        self.script = self.root / "setup.sh"
        self.script.write_text(source)
        curl = self.root / "curl"
        curl.write_text(FAKE_CURL)
        curl.chmod(0o755)
        self.archive = self.root / "cache" / "nim.tar.xz"
        self.dest = self.root / "install"
        self.calls = self.root / "calls"
        self.env = dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ["PATH"],
                        CALLS=str(self.calls), PRIMARY_FILE=str(self.primary),
                        FALLBACK_FILE=str(self.fallback), PRIMARY_MODE="valid",
                        FALLBACK_MODE="valid")

    def invoke(self, *args, success=True, **env):
        result = subprocess.run(["bash", str(self.script), *map(str, args)],
                                env=dict(self.env, **env), text=True, capture_output=True)
        self.assertEqual(result.returncode == 0, success,
                         f"{result.returncode}: {result.stdout}\n{result.stderr}")
        return result

    def test_primary_cache_and_install(self):
        self.invoke("fetch", self.archive)
        self.assertEqual(self.archive.read_bytes(), self.primary.read_bytes())
        self.invoke("fetch", self.archive, PRIMARY_MODE="http", FALLBACK_MODE="http")
        self.assertEqual(len(self.calls.read_text().splitlines()), 1)
        self.invoke("install", self.archive, self.dest, "smoke")
        self.assertEqual((self.dest / "lib/system.nim").read_bytes(), b"primary")
        self.assertFalse((self.dest / ".smoke").exists())
        self.invoke("install", self.archive, self.dest, success=False)

    def test_corrupt_cache_and_primary_fallback(self):
        self.archive.parent.mkdir()
        self.archive.write_bytes(b"bad cache")
        self.invoke("fetch", self.archive, PRIMARY_MODE="corrupt")
        self.assertEqual(self.archive.read_bytes(), self.fallback.read_bytes())
        self.assertEqual(len(self.calls.read_text().splitlines()), 2)
        self.invoke("install", self.archive, self.dest, "smoke")

    def test_both_fail_closed(self):
        self.invoke("fetch", self.archive, PRIMARY_MODE="http", FALLBACK_MODE="corrupt",
                    success=False)
        self.assertFalse(self.archive.exists())
        self.assertFalse(list(self.archive.parent.glob("*.partial.*")))

    def test_reject_modified_artifact_and_compiler(self):
        self.archive.parent.mkdir()
        self.archive.write_bytes(b"bad artifact")
        self.invoke("install", self.archive, self.dest, success=False)
        self.invoke("fetch", self.archive)
        for override in ({"FAKE_NIM_VERSION": "2.4.2"}, {"FAKE_NIM_HASH": "deadbeef"},
                         {"FAKE_NIM_SMOKE": "wrong"}):
            self.invoke("install", self.archive, self.dest, "smoke", success=False, **override)
            self.assertFalse(self.dest.exists())
            self.assertFalse(list(self.root.glob(".nimml-nim.*")))


if __name__ == "__main__":
    unittest.main()
