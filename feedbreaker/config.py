"""
Numbers I use for the threshold at merchant and company level
Every row will have the config version logged for tracking of what values uses
"""

CONFIG_VERSION = "v1"

# Level 1 - merchant vs its own normal
QUIET_CUTOFF = 0.30        # merchant is "quiet" if today's sales < 30% of its own normal
BASELINE_WEEKS = 8         # normal = median of the last 8 same weekdays (clean days only)
MIN_NORMAL_TXNS = 5        # skip merchants whose normal is too small to judge

# Level 2 - partner as a whole
FREEZE_THRESHOLD = 0.40    # freeze a partner if >= 40% of its eligible merchants are quiet