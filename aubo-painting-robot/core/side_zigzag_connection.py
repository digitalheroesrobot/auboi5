"""Stable Standard Waypoint Side Surface connector entry point.

The point-interpolation implementation has been replaced by regional
coverage sweeps. ATX and other painting methods do not call this module.
"""
from core.side_regional_sweep import connect
