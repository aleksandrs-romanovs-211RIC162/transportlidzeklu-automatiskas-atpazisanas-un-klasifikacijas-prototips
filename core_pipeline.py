from pathlib import Path
from statistics import mean
from time import perf_counter
import re

import cv2
from fast_plate_ocr import LicensePlateRecognizer
from open_image_models import create_detector
from openpyxl import load_workbook
from ultralytics import YOLO


# Projekta ceļi un modeļu iestatījumi
PROJECT_DIR = Path(__file__).resolve().parent

VEHICLE_MODEL = "yolo26n.pt"
VEHICLE_CLASS_IDS = {2, 5, 7}

PLATE_MODEL = "yolo-v9-s-608-license-plate-end2end"
PLATE_CONFIDENCE = 0.25

OCR_MODEL = "cct-s-v2-global-model"
OCR_DEVICE = "cpu"


# Ievades datu nolasīšana un pārbaude
def read_input_records(file_path):
    """Nolasa attēlu sarakstu no ievades Excel faila."""
    workbook = load_workbook(file_path, read_only=True, data_only=True)
    sheet = workbook.active
    headers = [cell.value for cell in sheet[1]]

    required = {"sample_id", "image_file"}
    missing = required - set(headers)

    if missing:
        workbook.close()
        raise ValueError(f"Failā {Path(file_path).name} trūkst kolonnas: {sorted(missing)}")

    records = []
    seen_ids = set()

    for values in sheet.iter_rows(min_row=2, values_only=True):
        row = dict(zip(headers, values))

        if row.get("sample_id") is None:
            continue

        sample_id = str(row["sample_id"]).strip().zfill(3)

        if sample_id in seen_ids:
            workbook.close()
            raise ValueError(f"Atkārtots sample_id: {sample_id}")

        seen_ids.add(sample_id)
        records.append({"sample_id": sample_id, "image_file": str(row.get("image_file", "")).strip()})

    workbook.close()
    return records


def new_core_result(sample_id, image_file):
    """Izveido sākotnējo rezultāta struktūru vienam attēlam."""
    return {
        "sample_id": sample_id,
        "image_file": image_file,
        "status": "",
        "reason": "",
        "vehicle": None,
        "plate": None,
        "ocr": None,
        "plate_result": None,
        "timing": {
            "input_time": None,
            "vehicle_detection_time": None,
            "plate_detection_time": None,
            "ocr_time": None,
            "normalization_validation_time": None,
            "plate_crop_save_time": None,
            "total_processing_time": None,
        },
    }


def load_image(image_file):
    """Pārbauda attēla ceļu un nolasa attēlu ar OpenCV."""
    start = perf_counter()

    if not str(image_file).strip():
        return None, "input_error", "empty_image_path", perf_counter() - start

    path = Path(image_file)
    if not path.is_absolute():
        path = PROJECT_DIR / path

    if not path.exists() or not path.is_file():
        return None, "input_error", "file_not_found", perf_counter() - start

    image = cv2.imread(str(path))

    if image is None:
        return (None, "invalid_image", "image_cannot_be_read", perf_counter() - start)

    return image, "success", "", perf_counter() - start


def clip_bbox(bbox, width, height):
    """Ierobežo koordinātas attēla robežās."""
    if bbox is None or len(bbox) != 4:
        return None

    x1, y1, x2, y2 = [int(value) for value in bbox]

    x1 = max(0, min(width, x1))
    y1 = max(0, min(height, y1))
    x2 = max(0, min(width, x2))
    y2 = max(0, min(height, y2))

    if x2 <= x1 or y2 <= y1:
        return None

    return [x1, y1, x2, y2]


def crop_by_bbox(image, bbox):
    """Izgriež attēla daļu pēc dotajām koordinātām."""
    height, width = image.shape[:2]
    clipped = clip_bbox(bbox, width, height)

    if clipped is None:
        return None, None

    x1, y1, x2, y2 = clipped
    return image[y1:y2, x1:x2].copy(), clipped


# Transportlīdzekļu un numura zīmju noteikšana
def detect_vehicles(model, image):
    """Atrod transportlīdzekļus un sagatavo to parametrus."""
    start = perf_counter()

    image_height, image_width = image.shape[:2]
    image_area = image_width * image_height
    vehicles = []

    for model_result in model(image, verbose=False):
        for box in model_result.boxes:
            class_id = int(box.cls[0])

            if class_id not in VEHICLE_CLASS_IDS:
                continue

            bbox = clip_bbox(box.xyxy[0].tolist(), image_width, image_height)

            if bbox is None:
                continue

            x1, y1, x2, y2 = bbox
            confidence = float(box.conf[0])
            bbox_area = (x2 - x1) * (y2 - y1)
            area_ratio = bbox_area / image_area

            vehicles.append(
                {
                    "vehicle_id": f"vehicle_{len(vehicles) + 1}",
                    "vehicle_type": model_result.names[class_id],
                    "confidence": confidence,
                    "bbox": bbox,
                    "area_ratio": area_ratio,
                    "primary_score": confidence * area_ratio,
                }
            )

    return vehicles, perf_counter() - start


def select_primary_vehicle(vehicles):
    """Izvēlas galveno transportlīdzekli pēc modeļa ticamības un laukuma attiecības."""
    if not vehicles:
        return None

    return max(vehicles, key=lambda item: item["primary_score"])


def detect_plates(detector, vehicle_crop):
    """Meklē numura zīmes izvēlētā transportlīdzekļa izgriezumā."""
    start = perf_counter()
    plates = []

    for detection in detector.predict(vehicle_crop):
        bbox = detection.bounding_box

        plates.append(
            {
                "label": detection.label,
                "confidence": float(detection.confidence),
                "bbox_vehicle": [
                    int(bbox.x1),
                    int(bbox.y1),
                    int(bbox.x2),
                    int(bbox.y2),
                ],
            }
        )

    plates.sort(key=lambda item: item["confidence"], reverse=True)

    for index, plate in enumerate(plates, start=1):
        plate["plate_id"] = f"plate_{index}"

    return plates, perf_counter() - start


def plate_bbox_to_global(vehicle_bbox, plate_bbox):
    """Pārveido numura koordinātas uz pilnā attēla koordinātām."""
    vehicle_x1, vehicle_y1, _, _ = vehicle_bbox
    plate_x1, plate_y1, plate_x2, plate_y2 = plate_bbox

    return [vehicle_x1 + plate_x1, vehicle_y1 + plate_y1, vehicle_x1 + plate_x2, vehicle_y1 + plate_y2]


# OCR, teksta normalizācija un formāta pārbaude
def recognize_plate(recognizer, plate_file):
    """Veic OCR un saglabā arī atsevišķu simbolu ticamības vērtības."""
    start = perf_counter()

    prediction = recognizer.run_one(str(plate_file), return_confidence=True)

    ocr_time = perf_counter() - start
    raw_text = prediction.plate or ""

    if prediction.char_probs is None:
        confidences = []
    else:
        confidences = [float(value) for value in prediction.char_probs.tolist()[:len(raw_text)]]

    characters = []

    for index, character in enumerate(raw_text):
        confidence = confidences[index] if index < len(confidences) else None

        characters.append({"position": index + 1, "character": character, "confidence": confidence})

    region_confidence = prediction.region_prob
    if region_confidence is not None:
        region_confidence = float(region_confidence)

    return {
        "raw_text": raw_text,
        "mean_character_confidence": mean(confidences) if confidences else None,
        "minimum_character_confidence": min(confidences) if confidences else None,
        "characters": characters,
        "region": prediction.region,
        "region_confidence": region_confidence,
        "ocr_time": ocr_time,
    }


def normalize_plate_text(raw_text):
    """Normalizē OCR tekstu, neveicot neskaidru simbolu labošanu."""
    uppercase_text = str(raw_text or "").strip().upper()
    compact_text = re.sub(r"[\s-]+", "", uppercase_text)
    normalized_plate = compact_text

    match = re.fullmatch("([A-Z]+)([0-9]+)", compact_text)

    if match:
        normalized_plate = f"{match.group(1)}-{match.group(2)}"

    return {
        "uppercase_text": uppercase_text,
        "compact_text": compact_text,
        "normalized_plate": normalized_plate,
    }


def validate_latvian_plate(compact_text):
    """Pārbauda, vai rezultāts atbilst prototipā atbalstītajiem formātiem."""
    if not compact_text:
        return {"is_valid": False, "status": "invalid", "format_type": "", "reason": "empty_ocr_text"}

    if not re.fullmatch(r"[A-Z0-9]+", compact_text):
        return {
            "is_valid": False,
            "status": "invalid",
            "format_type": "",
            "reason": "unsupported_characters",
        }

    if re.fullmatch(r"[A-Z]{2}[1-9][0-9]{0,3}", compact_text):
        return {
            "is_valid": True,
            "status": "valid",
            "format_type": "lv_general_motor_vehicle_pattern",
            "reason": "two_letters_and_1_to_4_digits",
        }

    if re.fullmatch(r"[A-Z][1-9][0-9]{0,3}", compact_text):
        return {
            "is_valid": True,
            "status": "valid",
            "format_type": "lv_single_letter_numeric_pattern",
            "reason": "one_letter_and_1_to_4_digits",
        }

    return {
        "is_valid": False,
        "status": "invalid",
        "format_type": "unsupported",
        "reason": "does_not_match_supported_latvian_general_pattern",
    }


def initialize_core_models():
    """Inicializē transportlīdzekļu, numura zīmju un OCR modeļus."""
    start = perf_counter()

    vehicle_model_file = Path(VEHICLE_MODEL)
    if not vehicle_model_file.is_absolute():
        vehicle_model_file = PROJECT_DIR / vehicle_model_file

    vehicle_model = YOLO(str(vehicle_model_file))
    vehicle_time = perf_counter() - start

    start = perf_counter()
    plate_detector = create_detector(
        PLATE_MODEL,
        conf_thresh=PLATE_CONFIDENCE,
        providers=["CPUExecutionProvider"],
    )
    plate_time = perf_counter() - start

    start = perf_counter()
    ocr_recognizer = LicensePlateRecognizer(OCR_MODEL, device=OCR_DEVICE)
    ocr_time = perf_counter() - start

    initialization = {"vehicle_model": vehicle_time, "plate_model": plate_time, "ocr_model": ocr_time}

    return (vehicle_model, plate_detector, ocr_recognizer, initialization)


# Galvenā apstrādes secība vienam ierakstam
def process_core_record(
    record,
    vehicle_model,
    plate_detector,
    ocr_recognizer,
    plates_dir,
):
    """Izpilda galveno atpazīšanas secību vienam attēlam."""
    start = perf_counter()

    sample_id = record["sample_id"]
    image_file = record["image_file"]

    result = new_core_result(sample_id, image_file)
    image = None

    try:
        image, input_status, input_reason, input_time = load_image(image_file)
        result["timing"]["input_time"] = input_time

        if image is None:
            result["status"] = input_status
            result["reason"] = input_reason
            return result, image

        # 1. Transportlīdzekļa atrašana un galvenā objekta izvēle
        vehicles, vehicle_time = detect_vehicles(vehicle_model, image)
        result["timing"]["vehicle_detection_time"] = vehicle_time

        primary_vehicle = select_primary_vehicle(vehicles)

        if primary_vehicle is None:
            result["status"] = "no_vehicle"
            result["reason"] = "primary_vehicle_not_found"
            return result, image

        result["vehicle"] = {**primary_vehicle, "detected_vehicle_count": len(vehicles)}

        vehicle_crop, vehicle_bbox = crop_by_bbox(image, primary_vehicle["bbox"])

        if vehicle_crop is None:
            result["status"] = "processing_error"
            result["reason"] = "invalid_vehicle_crop"
            return result, image

        result["vehicle"]["bbox"] = vehicle_bbox

        # 2. Reģistrācijas numura zīmes noteikšana izvēlētā transportlīdzekļa attēla apgabalā
        plate_candidates, plate_time = detect_plates(plate_detector, vehicle_crop)
        result["timing"]["plate_detection_time"] = plate_time

        if not plate_candidates:
            result["status"] = "plate_not_found"
            result["reason"] = "no_plate_detection"
            return result, image

        selected_plate = dict(plate_candidates[0])

        plate_crop, plate_bbox = crop_by_bbox(vehicle_crop, selected_plate["bbox_vehicle"])

        if plate_crop is None:
            result["status"] = "processing_error"
            result["reason"] = "invalid_plate_crop"
            return result, image

        selected_plate["bbox_vehicle"] = plate_bbox
        selected_plate["bbox_global"] = plate_bbox_to_global(vehicle_bbox, plate_bbox)
        selected_plate["candidate_count"] = len(plate_candidates)
        selected_plate["candidates"] = [dict(candidate) for candidate in plate_candidates]

        result["plate"] = selected_plate

        # 3. Reģistrācijas numura zīmes attēla apgabala saglabāšana PNG formātā bez papildu priekšapstrādes
        plate_file = plates_dir / f"{sample_id}_plate_raw.png"
        save_start = perf_counter()

        if not cv2.imwrite(str(plate_file), plate_crop):
            result["status"] = "save_error"
            result["reason"] = "plate_crop_save_failed"
            result["timing"]["plate_crop_save_time"] = perf_counter() - save_start
            return result, image

        result["timing"]["plate_crop_save_time"] = perf_counter() - save_start
        result["plate"]["raw_crop_file"] = str(plate_file)

        # 4. Reģistrācijas numura teksta atpazīšana no saglabātā attēla, izmantojot OCR modeli
        try:
            ocr_result = recognize_plate(ocr_recognizer, plate_file)
        except Exception as error:
            result["status"] = "ocr_error"
            result["reason"] = f"{type(error).__name__}: {error}"
            return result, image

        result["ocr"] = ocr_result
        result["timing"]["ocr_time"] = ocr_result["ocr_time"]

        # 5. OCR rezultāta normalizācija un atbilstības pārbaude atbalstītajiem reģistrācijas numuru formātiem
        normalization_start = perf_counter()

        normalized = normalize_plate_text(ocr_result["raw_text"])
        validation = validate_latvian_plate(normalized["compact_text"])

        result["timing"]["normalization_validation_time"] = perf_counter() - normalization_start

        result["plate_result"] = {
            "uppercase_text": normalized["uppercase_text"],
            "compact_text": normalized["compact_text"],
            "normalized_plate": normalized["normalized_plate"],
            "is_valid": validation["is_valid"],
            "validation_status": validation["status"],
            "format_type": validation["format_type"],
            "validation_reason": validation["reason"],
        }

        if ocr_result["raw_text"] == "":
            result["status"] = "ocr_empty"
            result["reason"] = "empty_ocr_text"
        else:
            result["status"] = "success"
            result["reason"] = ""

        return result, image

    except Exception as error:
        result["status"] = "processing_error"
        result["reason"] = f"{type(error).__name__}: {error}"
        return result, image

    finally:
        result["timing"]["total_processing_time"] = perf_counter() - start