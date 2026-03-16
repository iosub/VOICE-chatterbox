from argparse import ArgumentParser
from pathlib import Path

import torch

from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from chatterbox.tts import ChatterboxTTS
from chatterbox.tts_turbo import ChatterboxTurboTTS


def parse_args():
    parser = ArgumentParser(
        description="Create a persistent Chatterbox voice preset (.pt) from a reference WAV file."
    )
    parser.add_argument("reference_audio", type=Path, help="Path to the reference WAV/FLAC audio.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("conds.pt"),
        help="Output .pt file path. Defaults to ./conds.pt",
    )
    parser.add_argument(
        "--model",
        choices=["tts", "turbo", "multilingual"],
        default="tts",
        help="Model family to prepare conditionals for.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu", "mps"],
        default="auto",
        help="Execution device. Defaults to auto.",
    )
    parser.add_argument(
        "--exaggeration",
        type=float,
        default=0.5,
        help="Exaggeration value used while preparing the preset.",
    )
    return parser.parse_args()


def resolve_device(requested_device: str) -> str:
    if requested_device != "auto":
        return requested_device

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_name: str, device: str):
    if model_name == "tts":
        return ChatterboxTTS.from_pretrained(device=device)
    if model_name == "turbo":
        return ChatterboxTurboTTS.from_pretrained(device=device)
    return ChatterboxMultilingualTTS.from_pretrained(device=device)


def main():
    args = parse_args()
    reference_audio = args.reference_audio.resolve()
    output_path = args.output.resolve()

    if not reference_audio.exists():
        raise FileNotFoundError(f"Reference audio not found: {reference_audio}")

    device = resolve_device(args.device)
    print(f"Loading {args.model} model on {device}...")
    model = load_model(args.model, device)

    print(f"Preparing conditionals from {reference_audio}...")
    model.prepare_conditionals(str(reference_audio), exaggeration=args.exaggeration)
    model.conds.save(output_path)

    print(f"Saved voice preset to {output_path}")


if __name__ == "__main__":
    main()