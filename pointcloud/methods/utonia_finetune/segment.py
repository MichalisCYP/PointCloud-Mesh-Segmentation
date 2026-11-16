"""Utonia fine-tuned end to end on point clouds (ArCH). Run with .venv-utonia. Implementation: segkit/methods/utonia_finetune.py."""
from segkit.methods.utonia_finetune import main

if __name__ == "__main__":
    main(dataset="arch", classes="arch", points=200_000)
