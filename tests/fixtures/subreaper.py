# Run a command as a child subreaper (Linux prctl PR_SET_CHILD_SUBREAPER) that reaps its
# orphans only every <seconds>, as a slow init or CI runner may. tests/app-bundle.ts runs
# hung-dev-app.ts under it: the hung app becomes an orphan here, and once killed it stays a
# zombie until the next reap. Exits with the command's exit code.
# Usage: python3 -I subreaper.py <seconds> <command...>
import ctypes, os, subprocess, sys, time

PR_SET_CHILD_SUBREAPER = 36
if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
    sys.exit(f"prctl(PR_SET_CHILD_SUBREAPER) failed: errno {ctypes.get_errno()}")
main = subprocess.Popen(sys.argv[2:])
code = None
while code is None:
    time.sleep(float(sys.argv[1]))
    while True:
        try:
            pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            break
        if pid == main.pid:
            code = os.waitstatus_to_exitcode(status)
sys.exit(code)
