"""Unpack results.tgz from the pod safely. The pod built it, so it is untrusted.

  python3 unpack_results.py results.tgz NEW_DIR

Only the files step_package writes are accepted, as regular files. A link, an absolute or ".."
path, a duplicate, an unexpected name or too much data rejects the whole archive. NEW_DIR must
not exist yet. Standard library only.
"""
import os, re, shutil, sys, tarfile

NAME = re.compile(r"(labels\.jsonl|gate\.json|progress\.log|status\.json|pip_freeze\.txt|stage_[a-z0-9_]+\.log"
                  r"|inputs/[a-z0-9_]+\.jsonl|detect/(meta\.json|logmean\.npy|probe_proj\.npz|sysprompt\.npz))")
MAX_TOTAL = 20 * 2**30


def unpack(tgz, dest):
    with tarfile.open(tgz, "r:gz") as t:
        seen, total = set(), 0
        for m in t:
            if m.isdir() and m.name.rstrip("/") in ("inputs", "detect"):
                continue
            if not m.isreg() or not NAME.fullmatch(m.name) or m.name in seen:
                raise ValueError(f"unexpected member {m.name!r}")
            seen.add(m.name)
            total += m.size
            if total > MAX_TOTAL:
                raise ValueError("archive too large")
        os.mkdir(dest)
        for m in t.getmembers():
            if m.isdir():
                continue
            path = os.path.join(dest, m.name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
            with os.fdopen(fd, "wb") as out:
                shutil.copyfileobj(t.extractfile(m), out)
    return sorted(seen)


if __name__ == "__main__":
    print("\n".join(unpack(sys.argv[1], sys.argv[2])))
