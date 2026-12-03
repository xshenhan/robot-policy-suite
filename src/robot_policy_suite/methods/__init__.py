"""Policy methods: one sub-package per policy family (see docs/extending.md for the layout).

Each `methods/<name>/__init__.py` defines `BACKEND` (or `BACKENDS`) and stays free of heavyweight
imports; `robot_policy_suite.backends` discovers the backends by importing these packages. Packages
whose name starts with an underscore (`_lerobot_vla`, `_wall_lingbot`) define no backend: they hold code
that several methods share.
"""
