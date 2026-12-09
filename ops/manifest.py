"""Checksummed file manifest: proves the code that runs on the pod is the code that was tested.

  python3 manifest.py make ROOT > MANIFEST       (local, before shipping)
  python3 manifest.py verify ROOT MANIFEST       (pod, before launch; exit 1 on any problem)

28 Nov 2026: a piped copy left run_pod.sh as 0 bytes on the pod and nobody noticed.
verify() rejects missing files, size or hash mismatches, and empty files (except __init__.py).
Standard library only: it runs with the pod's system python3, before any venv exists.
"""
import hashlib, os, sys

SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git", "results", "data"}
EMPTY_OK = {"__init__.py", "py.typed"}


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make(root):
    lines = []
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
        for fn in sorted(files):
            if fn.endswith(".pyc") or fn == ".DS_Store":
                continue
            p = os.path.join(d, fn)
            rel = os.path.relpath(p, root)
            lines.append(f"{_sha(p)}  {os.path.getsize(p)}  {rel}")
    return lines


def verify(root, manifest_lines):
    errors = []
    for line in manifest_lines:
        if not line.strip():
            continue
        sha, size, rel = line.split("  ", 2)
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            errors.append(f"missing: {rel}")
            continue
        actual = os.path.getsize(p)
        if actual == 0 and os.path.basename(rel) not in EMPTY_OK:
            errors.append(f"empty: {rel}")
        elif actual != int(size):
            errors.append(f"size {actual} != {size}: {rel}")
        elif _sha(p) != sha:
            errors.append(f"sha256 mismatch: {rel}")
    if not [l for l in manifest_lines if l.strip()]:
        errors.append("manifest is empty")
    return errors


if __name__ == "__main__":
    if sys.argv[1] == "make":
        lines = make(sys.argv[2])
        bad = [l for l in lines if l.split("  ")[1] == "0" and os.path.basename(l.split("  ", 2)[2]) not in EMPTY_OK]
        if bad:
            sys.exit("refusing to ship empty files:\n" + "\n".join(bad))
        print("\n".join(lines))
    elif sys.argv[1] == "verify":
        errs = verify(sys.argv[2], open(sys.argv[3]).read().splitlines())
        for e in errs:
            print("MANIFEST", e)
        print(f"manifest: {'FAIL' if errs else 'OK'}")
        sys.exit(1 if errs else 0)
    elif sys.argv[1] == "check":        # "sha256  path" lines: reviewed third-party files
        lines = [l.split("  ", 1) for l in open(sys.argv[3]).read().splitlines() if l.strip()]
        bad = [rel for sha, rel in lines if _sha(os.path.join(sys.argv[2], rel)) != sha]
        sys.exit(1 if bad or not lines else 0)
    else:
        sys.exit(__doc__)
