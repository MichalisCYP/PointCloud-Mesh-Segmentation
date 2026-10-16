"""Utonia probe on meshes (ANNFASS). Run with .venv-utonia. Implementation: segkit/methods/utonia_probe.py."""
from segkit.methods.utonia_probe import main

if __name__ == "__main__":
    main(dataset="annfass", classes="annfass", points=80_000)
