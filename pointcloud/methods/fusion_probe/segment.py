"""Fusion probe (DINO + Utonia) on point clouds (ArCH). Run with .venv-utonia. Implementation: segkit/methods/fusion_probe.py."""
from segkit.methods.fusion_probe import main

if __name__ == "__main__":
    main(dataset="arch", classes="arch", points=200_000)
