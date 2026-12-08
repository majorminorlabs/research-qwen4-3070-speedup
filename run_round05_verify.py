#!/usr/bin/env python3
"""Round-05 wrapper around the frozen Atomic harness, with a new output root."""
import os
import run_round04_atomic as harness

harness.OUTROOT = harness.ROOT / "results" / "round-05-verify"
raise SystemExit(harness.main())
