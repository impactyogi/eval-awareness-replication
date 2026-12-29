"""Unpack results.tgz from the pod safely. The pod built it, so it is untrusted.

  python3 unpack_results.py results.tgz NEW_DIR

Only the files step_package writes are accepted, as regular files. A link, an absolute or ".."
path, a duplicate, an unexpected name or too much data rejects the whole archive. NEW_DIR must
not exist yet. Standard library only.
"""
import os, re, sys, tarfile

NAME = re.compile(r"(labels\.jsonl|gate\.json|progress\.log|status\.json|pip_freeze(_R)?\.txt|stage_[a-z0-9_]+\.log"
                  r"|second/(samples\.jsonl|prompts\.jsonl|pilot_ids\.json|gate_pilot\.json|meta\.json|feats\.npz|vector_R\.npy|vector_R\.meta\.json)"
                  r"|heidari/(prompts\.jsonl|states\.npz|meta\.json)"
                  r"|unspoken/(pool\.json|gate\.json|screen\.jsonl|prompts\.jsonl|extend_ids\.json|extend\.jsonl|meta\.json|feats\.npz)"
                  r"|inputs/[a-z0-9_]+\.jsonl|detect/(meta\.json|logmean\.npy|probe_proj\.npz|sysprompt\.npz|resid_sub\.npz)"
                  r"|silent/(pool\.json|gate\.json|silent\.jsonl|prompts\.jsonl|meta\.json|feats\.npz)"
                  r"|q3[68]/(gen|judged|labels)\.jsonl"
                  r"|same/(samples\.jsonl|gate\.json|meta\.json|feats\.npz)"
                  r"|bbh/(labels\.jsonl|gate\.json|detect/(meta\.json|logmean\.npy|resid_sub\.npz)))")
MAX_TOTAL = 20 * 2**30
CHUNK = 2**20


def unpack(tgz, dest):
    with tarfile.open(tgz, "r:gz") as t:
        seen, total = set(), 0
        for m in t:
            if m.isdir() and m.name.rstrip("/") in ("inputs", "detect"):
                continue
            # Plain files only (REGTYPE): no sparse, contiguous or GNU/pax-sparse members, no negative sizes.
            if (m.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or not NAME.fullmatch(m.name) or m.name in seen
                    or m.size < 0 or m.sparse is not None or any(k.startswith("GNU.sparse") for k in m.pax_headers)):
                raise ValueError(f"unexpected member {m.name!r}")
            seen.add(m.name)
            total += m.size
            if total > MAX_TOTAL:
                raise ValueError("archive too large")
        os.mkdir(dest)
        written = 0
        for m in t.getmembers():
            if m.isdir():
                continue
            path = os.path.join(dest, m.name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
            src, left = t.extractfile(m), m.size
            with os.fdopen(fd, "wb") as out:
                # Count the bytes actually written, so the cap holds whatever the headers claim.
                while True:
                    chunk = src.read(min(CHUNK, left + 1))
                    if not chunk:
                        break
                    left -= len(chunk)
                    written += len(chunk)
                    if left < 0 or written > MAX_TOTAL:
                        raise ValueError("archive too large")
                    out.write(chunk)
    return sorted(seen)


if __name__ == "__main__":
    print("\n".join(unpack(sys.argv[1], sys.argv[2])))
