"""Utonia probe on point clouds (ArCH). Run with .venv-utonia. Implementation: segkit/methods/utonia_probe.py."""
from segkit.methods.utonia_probe import main

if __name__ == "__main__":
    main(dataset="arch", classes="arch", points=200_000)
