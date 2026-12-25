# SPDX-License-Identifier: GPL-3.0-or-later
#
# Builds the release files of Simple Bevel into dist/:
#   simple_bevel-<version>.zip  the add-on, for Blender 3.6 to 5.3 (an extension from 4.2 on)
#   SHA256SUMS.txt              its checksum, in `sha256sum` format
#
# Usage (from anywhere, Python 3.10+, nothing to install):
#   python packaging/build_release.py                 build and check
#   python packaging/build_release.py --expect 1.2.0  also check that this is the version built
#   python packaging/build_release.py --blender "C:/Program Files/Blender Foundation/Blender 4.5/blender.exe"
#                                                     also let Blender (4.2+) validate the zip
#
# The zip is reproducible: the same files give the same bytes on any machine whose Python has
# the same zlib (its entries carry a fixed date, 1980-01-01, unless SOURCE_DATE_EPOCH says
# otherwise), so anyone can check the published checksum by building again. A Python with
# another zlib (zlib-ng, for example) compresses differently; the files inside stay the same.
#
# Authors: Iurii Kruglov & Claude (Anthropic)

import argparse
import ast
import hashlib
import os
import re
import subprocess
import sys
import time
import zipfile

ADDON = "simple_bevel"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(ROOT, ADDON)
README = os.path.join(ROOT, "README.md")
DIST = os.path.join(ROOT, "dist")


def fail(msg):
    sys.exit("build_release: ERROR: " + msg)


def bl_info_of(source_text):
    """bl_info of the add-on, read without running it."""
    for node in ast.parse(source_text).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "bl_info" for t in node.targets):
            return ast.literal_eval(node.value)
    fail("no bl_info in %s/__init__.py" % ADDON)


def manifest_field(text, key):
    m = re.search(r'^%s\s*=\s*"([^"]*)"' % re.escape(key), text, re.M)
    return m.group(1) if m else None


def build_date():
    """Entry date for the zip: SOURCE_DATE_EPOCH if set, else 1980-01-01 (the first date a zip
    can hold), so that the bytes depend on the files only."""
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if not epoch:
        return (1980, 1, 1, 0, 0, 0)
    return time.gmtime(max(int(float(epoch)), 315532800))[:6]


def add(zf, name, data, date):
    zi = zipfile.ZipInfo(name, date_time=date)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.create_system = 3                     # the same bytes on every platform
    zi.external_attr = 0o100644 << 16
    zf.writestr(zi, data, compresslevel=9)


def main():
    ap = argparse.ArgumentParser(description="Build the release files into dist/.")
    ap.add_argument("--expect", metavar="X.Y.Z", help="fail unless this is the version built (e.g. the tag without 'v')")
    ap.add_argument("--blender", metavar="PATH", help="a Blender 4.2+ executable to validate the zip with")
    args = ap.parse_args()

    names = sorted(f for f in os.listdir(SOURCE) if f.endswith((".py", ".toml")))
    for need in ("__init__.py", "blender_manifest.toml"):
        if need not in names:
            fail("missing %s/%s" % (ADDON, need))
    files = {}
    for f in names:
        with open(os.path.join(SOURCE, f), "rb") as fh:
            files[f] = fh.read().replace(b"\r\n", b"\n")            # git may check out CRLF on Windows
    text = {f: data.decode("utf-8") for f, data in files.items()}
    mtext = text["blender_manifest.toml"]

    # --- checks -------------------------------------------------------------------------------
    for f in names:
        if f.endswith(".py"):
            compile(text[f], f, "exec")                             # valid Python
            if not text[f].startswith("# SPDX-License-Identifier: GPL-3.0-or-later"):
                fail("%s lacks its SPDX license line" % f)
        if re.search(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}", text[f]):
            fail("an e-mail address is in %s" % f)
    if sys.version_info >= (3, 11):
        import tomllib
        tomllib.loads(mtext)                                        # valid TOML
    version = ".".join(str(v) for v in bl_info_of(text["__init__.py"])["version"])
    if manifest_field(mtext, "version") != version:
        fail("version %s in bl_info, %s in the manifest" % (version, manifest_field(mtext, "version")))
    if args.expect and args.expect.lstrip("v") != version:
        fail("expected version %s, the files say %s" % (args.expect, version))
    if manifest_field(mtext, "id") != ADDON:
        fail("extension id %r differs from the folder name %r" % (manifest_field(mtext, "id"), ADDON))
    if '"SPDX:GPL-3.0-or-later"' not in mtext:
        fail("the manifest lacks the GPL-3.0-or-later license")
    if os.path.isfile(README):
        with open(README, encoding="utf-8") as fh:
            m = re.search(r"\*\*Version:\*\*\s*([0-9.]+)", fh.read())
        if m and m.group(1) != version:
            print("build_release: warning: README.md says version %s" % m.group(1))

    # --- build --------------------------------------------------------------------------------
    os.makedirs(DIST, exist_ok=True)
    zip_path = os.path.join(DIST, "%s-%s.zip" % (ADDON, version))
    date = build_date()
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in names:
            add(zf, "%s/%s" % (ADDON, f), files[f], date)
    with zipfile.ZipFile(zip_path) as zf:                           # read back
        if zf.testzip() is not None or any(zf.read("%s/%s" % (ADDON, f)) != files[f] for f in names):
            fail("the zip doesn't read back as written")
    with open(zip_path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    with open(os.path.join(DIST, "SHA256SUMS.txt"), "w", newline="\n") as fh:
        fh.write("%s  %s\n" % (digest, os.path.basename(zip_path)))

    # --- optional: Blender's own check of the extension ----------------------------------------
    if args.blender:
        r = subprocess.run([args.blender, "--factory-startup", "--command", "extension", "validate", zip_path],
                           capture_output=True, text=True)
        print((r.stdout + r.stderr).strip())
        if r.returncode != 0:
            fail("Blender did not accept the zip")

    print("Simple Bevel %s (zip entries dated %04d-%02d-%02d)" % ((version,) + tuple(date[:3])))
    print("  dist/%s  %d bytes  sha256 %s" % (os.path.basename(zip_path), os.path.getsize(zip_path), digest))


if __name__ == "__main__":
    main()
