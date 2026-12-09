import os
import random

from PIL import ImageOps

#inv even, native odd
PAIRS = [
    ("Ailanthus altissima", "Rhus copallinum"),
    ("Elaeagnus umbellata", "Asimina triloba"),
    ("Rubus phoenicolasius", "Rubus occidentalis"),
    ("Lonicera japonica", "Campsis radicans"),
    ("Hedera helix", "Parthenocissus quinquefolia"),
    ("Persicaria perfoliata", "Persicaria sagittata"),
    ("Alliaria petiolata", "Geum canadense"),
    ("Ficaria verna", "Packera aurea"),
]
CLASS_NAMES = [name for pair in PAIRS for name in pair]

COMMON_NAMES = {
    "Ailanthus altissima": "Tree-of-Heaven",
    "Rhus copallinum": "Winged Sumac",
    "Elaeagnus umbellata": "Autumn Olive",
    "Asimina triloba": "Pawpaw",
    "Rubus phoenicolasius": "Wineberry",
    "Rubus occidentalis": "Black Raspberry",
    "Lonicera japonica": "Japanese Honeysuckle",
    "Campsis radicans": "Trumpet Creeper",
    "Hedera helix": "English Ivy",
    "Parthenocissus quinquefolia": "Virginia Creeper",
    "Persicaria perfoliata": "Mile-a-minute",
    "Persicaria sagittata": "Arrow-leaved Tearthumb",
    "Alliaria petiolata": "Garlic Mustard",
    "Geum canadense": "White Avens",
    "Ficaria verna": "Lesser Celandine",
    "Packera aurea": "Golden Ragwort",
}

MODEL_PATH = "lookalike_model.pth"
_model = None
_transform = None


def using_real_model():
    return os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 0


def _load_model():
    global _model, _transform
    import torch
    import torch.nn as nn
    from torchvision import models, transforms

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()

    _transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    _model = model


def predict(image):
    """image: a PIL image. Returns the top species and how sure the model is."""
    if using_real_model():
        import torch
        if _model is None:
            _load_model()
        image = ImageOps.exif_transpose(image).convert("RGB")
        with torch.no_grad():
            probs = torch.softmax(_model(_transform(image).unsqueeze(0)), dim=1)[0]
        index = probs.argmax().item()
        confidence = probs[index].item()
        model_used = MODEL_PATH
    else:
        #stand-in until a real .pth is in the folder
        index = random.randrange(len(CLASS_NAMES))
        confidence = random.uniform(0.55, 0.99)
        model_used = "stand-in"

    species = CLASS_NAMES[index]
    look_alike = CLASS_NAMES[index + 1 if index % 2 == 0 else index - 1]
    return {
        "species": species,
        "common_name": COMMON_NAMES[species],
        "is_invasive": index % 2 == 0,
        "confidence": round(confidence, 4),
        "look_alike": look_alike,
        "model_used": model_used,
    }
