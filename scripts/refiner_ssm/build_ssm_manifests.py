"""Deprecated legacy manifest builder.

This repository now supports a strict TartanAir-only SSM contract via:
  scripts/refiner_ssm/build_joint_ssm_manifest.py
"""

from __future__ import annotations

import argparse

_DEPRECATION_MSG = (
    "scripts/refiner_ssm/build_ssm_manifests.py is deprecated and disabled. "
    "Use scripts/refiner_ssm/build_joint_ssm_manifest.py for strict TartanAir SSM manifests."
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Deprecated. Use scripts/refiner_ssm/build_joint_ssm_manifest.py instead."
    )
    p.add_argument("--out-dir")
    p.add_argument("--hypersim-root")
    return p.parse_args()


def _sequence_entry(*_args, **_kwargs):
    raise SystemExit(_DEPRECATION_MSG)


def main() -> None:
    raise SystemExit(_DEPRECATION_MSG)


if __name__ == "__main__":
    main()
