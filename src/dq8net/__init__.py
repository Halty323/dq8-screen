"""dq8net: the volunteer-compute layer around the dq8screen campaigns.

Three pieces, no third-party dependencies in the server and nothing but numpy
and pyyaml in the worker:

  dq8net.protocol  what a work unit is, how it is hashed, and how two workers'
                   answers are compared.
  dq8net.server    the work-unit server: campaigns, leases, deadlines,
                   redundancy, spiked known-answer units, and a read-only web
                   dashboard.
  dq8net.worker    the volunteer client: a headless loop and a desktop app with
                   a local UI.

The client contains no science. It verifies a payload hash, fetches
content-addressed inputs, and calls into dq8screen, which is the same code the
published campaigns ran.
"""

__version__ = "0.1.0"
