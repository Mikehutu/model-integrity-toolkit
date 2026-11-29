"""Model integrity toolkit — completeness-aware baseline + verify for local model stores.

The point of this package: a digest is not a baseline. `weightprobe hash` will
happily return a plausible digest for a 2-of-48-shard snapshot, for an empty
directory, and for a diffusers repo whose weights live in subdirectories. This
tool refuses to record or verify a digest until completeness is proven from the
shard index, and it fails closed when it cannot prove anything.
"""

__version__ = "0.1.0"
