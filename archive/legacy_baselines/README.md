# Retired baseline sources

This archive preserves EAGLE-Time, Zebra, SWIFT and PRISM at `9fcf569`.
Paths mirror the project root. The active trainers and evaluators do not
import these files. EAGLE-Hybrid still uses the Time network in the active
tree; the archived EAGLE copy includes the original standalone branches.

For reproduction, use `git worktree add --detach ../coreness-legacy 9fcf569`
to restore the matching shared dataset, training and evaluation code.
See `third_party/README.md` here for source provenance and build notes.
Datasets, local builds, checkpoints and results are not packaged here.
