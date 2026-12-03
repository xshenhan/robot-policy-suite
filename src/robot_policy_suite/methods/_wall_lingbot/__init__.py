"""Shared support for the WALL and LingBot upstream trainers (a helper package, not a method).

`launch` builds their launch plans, `upstream_entry` runs inside their training processes and `stats`
computes WALL's normalization statistics; the `wall` and `lingbot` packages register the methods. The
leading underscore marks a package of shared code that defines no backend.
"""
