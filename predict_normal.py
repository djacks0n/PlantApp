import argparse
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

from dataset import CLASS_NAMES, NUM_CLASSES, eval_transform


def load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify a plant image with the trained normal model."
    )
    parser.add_argument("image", type=Path, help="Path to the image to classify")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).with_name("normal_model.pth"),
        help="Model weights file (default: normal_model.pth next to this script)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of most likely classes to show (default: 3)",
    )
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)

    image = Image.open(args.image).convert("RGB")
    image_tensor = eval_transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        probabilities = torch.softmax(model(image_tensor), dim=1)[0]
        scores, indices = probabilities.topk(min(args.top_k, NUM_CLASSES))

    print(f"Device: {device}")
    for score, index in zip(scores.cpu().tolist(), indices.cpu().tolist()):
        print(f"{CLASS_NAMES[index]}: {score:.1%}")


if __name__ == "__main__":
    main()
