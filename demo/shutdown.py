"""One exit path for the OOD lab apps (ood_lab.py and ood_lab_qt.py): Ctrl+C, SIGTERM, window close, --max-seconds."""
from __future__ import annotations

import os
import threading
import time


class Shutdown:
    """The single exit path. Ctrl+C, SIGTERM, closing either window, --max-seconds and an unexpected error all end in
    request(): the main loop stops, the recording is finalised, the timing line is printed, and run_gui leaves through
    os._exit (GLFW exit race, see CLAUDE.md). A second request, or a shutdown slower than GRACE_S, forces the exit."""
    GRACE_S = 5.0

    def __init__(self):
        self.event = threading.Event()
        self.reason = None
        self.count = 0

    @property
    def requested(self):
        return self.event.is_set()

    def install(self):
        """Route SIGINT / SIGTERM here instead of raising KeyboardInterrupt at an arbitrary line of the main loop."""
        import signal

        def handler(signum, _frame):
            self.request(signal.Signals(signum).name)

        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)
        return self

    def _watchdog(self):
        time.sleep(self.GRACE_S)
        os.write(2, f"ood_lab: shutdown took more than {self.GRACE_S:.0f} s, forcing exit\n".encode())
        os._exit(1)

    def request(self, reason):
        """Runs in the main thread: from the signal handler (between two bytecodes, possibly in the middle of a print)
        or from a window-close callback."""
        # TODO(human): escalation policy. First request: remember the reason, tell the user how to force, start the
        # watchdog (threading.Thread(target=self._watchdog, daemon=True)). Any later request: force exit at once.
        self.reason = self.reason or reason
        self.event.set()
