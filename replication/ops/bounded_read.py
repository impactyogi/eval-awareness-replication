"""Run a command and pass on its stdout, limited in time and size.

  python3 bounded_read.py MAX_BYTES TIMEOUT_S -- CMD...

Exit 1 (and print nothing) if the command fails, runs too long or writes too much. The status
reads over SSH use it, so a hostile pod cannot hang the operator's machine or fill its disk.
Standard library only.
"""
import os, selectors, signal, subprocess, sys, time


def read(cmd, max_bytes, timeout_s):
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    buf, ok, end = b"", False, time.monotonic() + timeout_s
    sel = selectors.DefaultSelector()
    sel.register(p.stdout, selectors.EVENT_READ)
    try:
        while True:
            left = end - time.monotonic()
            if left <= 0 or not sel.select(left):
                break
            chunk = os.read(p.stdout.fileno(), 65536)
            if not chunk:
                ok = p.wait(timeout=max(0.1, end - time.monotonic())) == 0
                break
            buf += chunk
            if len(buf) > max_bytes:
                break
    except subprocess.TimeoutExpired:
        pass
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        p.wait()
    return buf if ok else None


if __name__ == "__main__":
    out = read(sys.argv[4:], int(sys.argv[1]), float(sys.argv[2]))
    if out is None:
        sys.exit(1)
    sys.stdout.buffer.write(out)
