"""RIGEL analysis layer.

The testable Python side of the repo: it ingests the per-cell CSVs the Objective-C++ harness
emits and provides run provenance (this module), sweep-config validation, the float64 checksum
gate, roofline/stats, and plotting. The harness runs the experiments; this layer makes their
outputs citable and reproducible (provenance + reproducibility).
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
