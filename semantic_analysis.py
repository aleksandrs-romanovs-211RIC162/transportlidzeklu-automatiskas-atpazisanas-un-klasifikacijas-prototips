from time import perf_counter

import cv2
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from image_analysis import crop_by_bbox


SEMANTIC_MODEL = "google/siglip-base-patch16-224"
SEMANTIC_DEVICE = "cpu"

WEATHER_LABELS = {
    "clear": "clear dry weather",
    "rain": "rainy weather",
    "snow": "snowy weather",
    "fog": "foggy weather",
    "overcast": "overcast cloudy weather",
}

LIGHTING_LABELS = {
    "day": "a daytime scene",
    "dusk": "a dusk or twilight scene",
    "night": "a night time scene",
}

VEHICLE_VIEW_LABELS = {
    "front": "the front view of a vehicle",
    "rear": "the rear view of a vehicle",
    "front_side": "a front-side three-quarter view of a vehicle",
    "rear_side": "a rear-side three-quarter view of a vehicle",
    "side": "the side view of a vehicle",
}

PLATE_VIEW_LABELS = {
    "frontal": "a front-facing license plate",
    "moderate_angle": "a license plate viewed at a moderate angle",
    "strong_angle": "a license plate viewed at a strong perspective angle",
}

PLATE_VISIBILITY_LABELS = {
    "clear": "a fully visible and readable license plate",
    "partial": "a partially occluded license plate",
    "difficult": "a difficult-to-see license plate",
}


def to_pil(image):
    """Pārveido OpenCV BGR attēlu uz PIL RGB attēlu."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def initialize_semantic_model():
    """Inicializē SigLIP modeli un tā procesoru."""
    start = perf_counter()

    processor = AutoProcessor.from_pretrained(
        SEMANTIC_MODEL
    )
    model = AutoModel.from_pretrained(
        SEMANTIC_MODEL
    )

    model.to(SEMANTIC_DEVICE)
    model.eval()

    return (
        model,
        processor,
        perf_counter() - start,
    )


def classify_zero_shot(
    image,
    labels,
    model,
    processor,
):
    """Nosaka klasi ar augstāko modeļa novērtējumu no dotajiem teksta aprakstiem."""
    keys = list(labels.keys())

    texts = [
        f"This is a photo of {labels[key]}."
        for key in keys
    ]

    inputs = processor(
        text=texts,
        images=to_pil(image),
        padding="max_length",
        return_tensors="pt",
    )

    inputs = {
        name: tensor.to(SEMANTIC_DEVICE)
        for name, tensor in inputs.items()
    }

    with torch.no_grad():
        output = model(**inputs)

    probabilities = torch.sigmoid(
        output.logits_per_image
    )[0].cpu().tolist()

    scores = {
        key: float(score)
        for key, score in zip(keys, probabilities)
    }

    best_label = max(
        scores,
        key=scores.get,
    )

    return {
        "label": best_label,
        "score": scores[best_label],
        "all_scores": scores,
    }


def analyze_semantics(
    image,
    core_result,
    model,
    processor,
):
    """Novērtē laikapstākļus, apgaismojumu, transportlīdzekļa skatu un numura zīmes redzamību."""
    start = perf_counter()

    result = {
        "status": "",
        "reason": "",
        "weather": None,
        "lighting": None,
        "vehicle_view": None,
        "plate_view": None,
        "plate_visibility": None,
        "semantic_time": None,
    }

    try:
        # Laikapstākļu un apgaismojuma semantiskā novērtēšana pilnā attēlā.
        result["weather"] = classify_zero_shot(
            image,
            WEATHER_LABELS,
            model,
            processor,
        )

        result["lighting"] = classify_zero_shot(
            image,
            LIGHTING_LABELS,
            model,
            processor,
        )

        vehicle = core_result.get("vehicle") or {}
        plate = core_result.get("plate") or {}

        vehicle_crop, _ = crop_by_bbox(
            image,
            vehicle.get("bbox"),
        )

        plate_crop, _ = crop_by_bbox(
            image,
            plate.get("bbox_global"),
        )

        if vehicle_crop is None:
            result["status"] = "partial"
            result["reason"] = "vehicle_crop_missing"
            return result

        # Transportlīdzekļa skata kategorijas noteikšana tā attēla izgriezumā.
        result["vehicle_view"] = classify_zero_shot(
            vehicle_crop,
            VEHICLE_VIEW_LABELS,
            model,
            processor,
        )

        if plate_crop is None:
            result["status"] = "partial"
            result["reason"] = "plate_crop_missing"
            return result

        # Numura zīmes skata kategorijas un redzamības semantiskā novērtēšana.
        result["plate_view"] = classify_zero_shot(
            plate_crop,
            PLATE_VIEW_LABELS,
            model,
            processor,
        )

        result["plate_visibility"] = classify_zero_shot(
            plate_crop,
            PLATE_VISIBILITY_LABELS,
            model,
            processor,
        )

        result["status"] = "success"
        result["reason"] = ""

        return result

    except Exception as error:
        result["status"] = "error"
        result["reason"] = f"{type(error).__name__}: {error}"
        return result

    finally:
        result["semantic_time"] = perf_counter() - start