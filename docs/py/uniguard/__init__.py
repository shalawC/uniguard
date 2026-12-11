"""uniguard: defenses against Unicode-based text steganography.

Main entry points:

* :func:`scan`     - report hidden or look-alike characters and a risk score;
* :func:`sanitize` - remove or fold them under a chosen policy.
"""

from .confusables import Confusables, load_confusables
from .sanitizer import POLICIES, Policy, SanitizeResult, custom_policy, sanitize
from .scanner import Finding, ScanReport, scan

__version__ = "0.1.0"

__all__ = [
    "Confusables", "Finding", "POLICIES", "Policy", "SanitizeResult", "ScanReport",
    "custom_policy", "load_confusables", "sanitize", "scan",
]
