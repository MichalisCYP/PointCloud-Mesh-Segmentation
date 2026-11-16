"""Utonia fine-tuned end to end on meshes (ANNFASS). Run with .venv-utonia. Implementation: segkit/methods/utonia_finetune.py."""
from segkit.methods.utonia_finetune import main

if __name__ == "__main__":
    main(dataset="annfass", classes="annfass", points=120_000)
