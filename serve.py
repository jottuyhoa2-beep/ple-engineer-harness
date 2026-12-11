# Copyright 2026. Licensed under the Apache License, Version 2.0.
"""WebSocket entry point: serves the engineering agent in harness.py."""

import harness
import taskbridge

if __name__ == "__main__":
  taskbridge.run(harness.solve)
