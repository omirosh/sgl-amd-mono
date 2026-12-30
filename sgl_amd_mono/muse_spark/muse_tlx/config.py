# SPDX-License-Identifier: Apache-2.0
"""Muse Spark TLX implementation constants."""

# A mailbox poll retry on MI350X takes at least 0.12 us, so this allows about 8 s.
DEFAULT_RETRIES = 1 << 26
