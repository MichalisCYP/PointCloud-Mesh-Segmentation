"""Fusion probe (DINO + Utonia) on meshes (ANNFASS). Run with .venv-utonia. Implementation: segkit/methods/fusion_probe.py."""
from segkit.methods.fusion_probe import main

if __name__ == "__main__":
    main(dataset="annfass", classes="annfass", points=120_000)
