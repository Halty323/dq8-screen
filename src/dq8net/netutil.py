"""Shared HTTP plumbing for the two servers in this package.

Both the work-unit server and the volunteer's control panel are
ThreadingHTTPServers talking to browsers, and a browser disconnects whenever a
tab is closed, reloaded, or tired of waiting. socketserver's default reaction to
that is to print a stack trace, which is right for a program whose connections
are supposed to last and wrong for these two.
"""

from __future__ import annotations

import sys
from http.server import ThreadingHTTPServer

# Everything a peer going away can raise out of a socket write or read.
DISCONNECTED = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError,
                TimeoutError)


class TolerantHTTPServer(ThreadingHTTPServer):
    """A server that treats a client hanging up as an event, not an error.

    Anything else still prints: a real bug in a handler must not be hidden by
    the thing that hides the noise.
    """

    daemon_threads = True
    #: counted rather than printed, so the panel can show it if it ever matters
    disconnects = 0

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, DISCONNECTED):
            type(self).disconnects += 1
            return
        super().handle_error(request, client_address)
