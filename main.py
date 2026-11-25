from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from time import perf_counter
import csv
import json

import cv2
import torch

from core_pipeline import (
    OCR_DEVICE,
    OCR_MODEL,
    PLATE_CONFIDENCE,
    PLATE_MODEL,
    VEHICLE_MODEL,
    initialize_core_models,
    process_core_record,
    read_input_records,
)
from image_analysis import analyze_image
from result_analysis import RULES_VERSION, build_extended_result, create_visualization
from semantic_analysis import (
    SEMANTIC_DEVICE,
    SEMANTIC_MODEL,
    analyze_semantics,
    initialize_semantic_model,
)


# Projekta ceļi un rezultātu faili
PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "experiment" / "input_data_final_test.xlsx"

RESULTS_DIR = PROJECT_DIR / "results" / "final_test"
PLATES_DIR = RESULTS_DIR / "plates"
JSON_DIR = RESULTS_DIR / "json"
VISUALIZATIONS_DIR = RESULTS_DIR / "visualizations"

LOGS_DIR = PROJECT_DIR / "logs"
CSV_FILE = LOGS_DIR / "final_test_results.csv"
SUMMARY_FILE = LOGS_DIR / "final_test_summary.txt"


# Kolonnas, kas tiek saglabātas kopējā CSV failā
CSV_FIELDS = [
    "sample_id",
    "image_file",
    "status",
    "reason",
    "detected_vehicle_count",
    "vehicle_type",
    "vehicle_confidence",
    "vehicle_bbox",
    "vehicle_primary_score",
    "plate_candidate_count",
    "plate_confidence",
    "plate_bbox_vehicle",
    "plate_bbox_global",
    "ocr_raw_text",
    "normalized_plate",
    "validation_status",
    "format_type",
    "validation_reason",
    "mean_character_confidence",
    "minimum_character_confidence",
    "weather_estimate",
    "lighting_estimate",
    "vehicle_view_estimate",
    "plate_view_estimate",
    "plate_visibility_estimate",
    "vehicle_area_percent",
    "vehicle_size_level",
    "plate_area_percent",
    "plate_size_level",
    "plate_position",
    "plate_tilt_degrees",
    "plate_quality_score",
    "plate_quality_level",
    "plate_readability_level",
    "brightness",
    "brightness_level",
    "contrast",
    "contrast_level",
    "image_sharpness_score",
    "image_sharpness_level",
    "plate_sharpness_score",
    "plate_sharpness_level",
    "result_reliability_score",
    "result_reliability_level",
    "core_pipeline_time",
    "diagnostics_time",
    "semantic_time",
    "visualization_time",
    "extended_processing_time",
    "json_save_time",
    "total_record_time",
    "json_file",
    "visualization_file",
]


def prepare_directories():
    """Izveido mapes, kurās tiks saglabāti apstrādes rezultāti."""
    directories = [
        RESULTS_DIR,
        PLATES_DIR,
        JSON_DIR,
        VISUALIZATIONS_DIR,
        LOGS_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def empty_image_diagnostics():
    """Atgriež tukšu diagnostikas rezultātu, ja attēls nav pieejams."""
    return {
        "status": "not_available",
        "reason": "image_not_available",
        "image_quality": None,
        "plate_quality": None,
        "geometry": None,
        "plate_tilt": {
            "degrees": None,
            "line_count": 0,
            "method": "hough_horizontal_lines",
        },
        "plate_position": "n/a",
        "vehicle_box": None,
        "plate_box": None,
        "diagnostics_time": 0.0,
    }


def empty_semantic_result():
    """Atgriež tukšu semantisko rezultātu, ja attēls nav pieejams."""
    return {
        "status": "not_available",
        "reason": "image_not_available",
        "weather": None,
        "lighting": None,
        "vehicle_view": None,
        "plate_view": None,
        "plate_visibility": None,
        "semantic_time": 0.0,
    }


def save_json_result(result):
    """Saglabā viena attēla pilno rezultātu JSON failā."""
    output_file = JSON_DIR / f'{result["sample_id"]}_result.json'
    temp_file = output_file.with_suffix(".json.tmp")

    # Vispirms rakstām pagaidu failu un pārbaudām, vai JSON var nolasīt.
    with temp_file.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=4)

    with temp_file.open("r", encoding="utf-8") as file:
        json.load(file)

    temp_file.replace(output_file)
    return str(output_file)


def get_label(semantic_result, field_name):
    field = semantic_result.get(field_name) or {}
    return field.get("label", "")


def flatten_result(result):
    """Pārvērš pilno rezultātu vienā rindā CSV failam."""
    vehicle = result.get("vehicle") or {}
    plate = result.get("plate") or {}
    ocr = result.get("ocr") or {}
    plate_result = result.get("plate_result") or {}

    diagnostics = result.get("diagnostics") or {}
    diagnostic_vehicle = diagnostics.get("vehicle") or {}
    diagnostic_plate = diagnostics.get("plate") or {}
    scene = diagnostics.get("scene") or {}
    quality = diagnostics.get("image_quality") or {}
    reliability = diagnostics.get("diagnostic_reliability") or {}

    semantic = result.get("semantic") or {}
    timing = result.get("extended_timing") or {}

    return {
        "sample_id": result["sample_id"],
        "image_file": result["image_file"],
        "status": result["status"],
        "reason": result["reason"],
        "detected_vehicle_count": vehicle.get("detected_vehicle_count", ""),
        "vehicle_type": vehicle.get("vehicle_type", ""),
        "vehicle_confidence": vehicle.get("confidence", ""),
        "vehicle_bbox": vehicle.get("bbox", ""),
        "vehicle_primary_score": vehicle.get("primary_score", ""),
        "plate_candidate_count": plate.get("candidate_count", ""),
        "plate_confidence": plate.get("confidence", ""),
        "plate_bbox_vehicle": plate.get("bbox_vehicle", ""),
        "plate_bbox_global": plate.get("bbox_global", ""),
        "ocr_raw_text": ocr.get("raw_text", ""),
        "normalized_plate": plate_result.get("normalized_plate", ""),
        "validation_status": plate_result.get("validation_status", ""),
        "format_type": plate_result.get("format_type", ""),
        "validation_reason": plate_result.get("validation_reason", ""),
        "mean_character_confidence": ocr.get("mean_character_confidence", ""),
        "minimum_character_confidence": ocr.get("minimum_character_confidence", ""),
        "weather_estimate": scene.get("weather_estimate", ""),
        "lighting_estimate": scene.get("lighting_estimate", ""),
        "vehicle_view_estimate": get_label(semantic, "vehicle_view"),
        "plate_view_estimate": get_label(semantic, "plate_view"),
        "plate_visibility_estimate": get_label(semantic, "plate_visibility"),
        "vehicle_area_percent": diagnostic_vehicle.get("area_percent", ""),
        "vehicle_size_level": diagnostic_vehicle.get("size_level", ""),
        "plate_area_percent": diagnostic_plate.get("area_percent", ""),
        "plate_size_level": diagnostic_plate.get("size_level", ""),
        "plate_position": diagnostic_plate.get("position", ""),
        "plate_tilt_degrees": diagnostic_plate.get("tilt_degrees", ""),
        "plate_quality_score": diagnostic_plate.get("quality_score", ""),
        "plate_quality_level": diagnostic_plate.get("quality_level", ""),
        "plate_readability_level": diagnostic_plate.get("readability_level", ""),
        "brightness": quality.get("brightness", ""),
        "brightness_level": quality.get("brightness_level", ""),
        "contrast": quality.get("contrast", ""),
        "contrast_level": quality.get("contrast_level", ""),
        "image_sharpness_score": quality.get("image_sharpness_score", ""),
        "image_sharpness_level": quality.get("image_sharpness_level", ""),
        "plate_sharpness_score": quality.get("plate_sharpness_score", ""),
        "plate_sharpness_level": quality.get("plate_sharpness_level", ""),
        "result_reliability_score": reliability.get("score", ""),
        "result_reliability_level": reliability.get("level", ""),
        "core_pipeline_time": timing.get("core_pipeline_time", ""),
        "diagnostics_time": timing.get("diagnostics_time", ""),
        "semantic_time": timing.get("semantic_time", ""),
        "visualization_time": timing.get("visualization_time", ""),
        "extended_processing_time": timing.get("extended_processing_time", ""),
        "json_save_time": result.get("json_save_time", ""),
        "total_record_time": result.get("total_record_time", ""),
        "json_file": result.get("json_file", ""),
        "visualization_file": result.get("visualization_file", ""),
    }


def save_csv(results):
    """Saglabā visu attēlu rezultātus vienā CSV failā."""
    with CSV_FILE.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for result in results:
            writer.writerow(flatten_result(result))


def numeric_times(results, field_name):
    """Atlasa korektas skaitliskās laika vērtības kopsavilkumam."""
    values = []

    for result in results:
        timing = result.get("extended_timing") or {}
        value = timing.get(field_name)

        if isinstance(value, (int, float)):
            values.append(float(value))

    return values


def build_summary(results, initialization):
    """Izveido teksta kopsavilkumu par visu apstrādes izpildi."""
    total = len(results)
    status_counts = Counter(result["status"] for result in results)
    successful = [result for result in results if result["status"] == "success"]

    core_times = numeric_times(results, "core_pipeline_time")
    diagnostic_times = numeric_times(results, "diagnostics_time")
    semantic_times = numeric_times(results, "semantic_time")
    visualization_times = numeric_times(results, "visualization_time")
    extended_times = numeric_times(results, "extended_processing_time")

    record_times = [
        result["total_record_time"]
        for result in results
        if isinstance(result.get("total_record_time"), (int, float))
    ]

    lines = [
        "TRANSPORTLĪDZEKĻU AUTOMĀTISKĀS ATPAZĪŠANAS UN KLASIFIKĀCIJAS PROTOTIPS",
        "=" * 72,
        f"Ievades fails: {INPUT_FILE}",
        f"Ierakstu skaits: {total}",
        "",
        "MODEĻI",
        f"Transportlīdzekļu modelis: {VEHICLE_MODEL}",
        f"Numura zīmju modelis: {PLATE_MODEL}",
        f"Numura zīmju slieksnis: {PLATE_CONFIDENCE}",
        f"OCR modelis: {OCR_MODEL}",
        f"OCR ierīce: {OCR_DEVICE}",
        f"Semantiskais modelis: {SEMANTIC_MODEL}",
        f"Semantiskā ierīce: {SEMANTIC_DEVICE}",
        "",
        "PROGRAMMATŪRAS VERSIJAS",
        f"OpenCV: {cv2.__version__}",
        f"Ultralytics: {version('ultralytics')}",
        f"open-image-models: {version('open-image-models')}",
        f"fast-plate-ocr: {version('fast-plate-ocr')}",
        f"onnxruntime: {version('onnxruntime')}",
        f"Transformers: {version('transformers')}",
        f"PyTorch: {torch.__version__}",
        "",
        "MODEĻU INICIALIZĀCIJA",
        f'Transportlīdzekļu modelis: {initialization["vehicle_model"]:.3f} s',
        f'Numura zīmju modelis: {initialization["plate_model"]:.3f} s',
        f'OCR modelis: {initialization["ocr_model"]:.3f} s',
        f'Semantiskais modelis: {initialization["semantic_model"]:.3f} s',
        "",
        "STATUSI",
    ]

    for status in sorted(status_counts):
        lines.append(f"{status}: {status_counts[status]}")

    lines.extend([
        "",
        f"Pilnībā veiksmīgi ieraksti: {len(successful)}/{total}",
        f"Diagnostikas noteikumu versija: {RULES_VERSION}",
        "",
        "APSTRĀDES LAIKS",
    ])

    if core_times:
        lines.append(f"Vidējais pamatkonveijera laiks: {mean(core_times):.3f} s")

    if diagnostic_times:
        lines.append(f"Vidējais attēla diagnostikas laiks: {mean(diagnostic_times):.3f} s")

    if semantic_times:
        lines.append(f"Vidējais semantiskās analīzes laiks: {mean(semantic_times):.3f} s")

    if visualization_times:
        lines.append(f"Vidējais vizualizācijas laiks: {mean(visualization_times):.3f} s")

    if extended_times:
        lines.append(
            "Vidējais paplašinātās apstrādes laiks pirms JSON saglabāšanas: "
            f"{mean(extended_times):.3f} s"
        )
        lines.append(
            "Mediānais paplašinātās apstrādes laiks pirms JSON saglabāšanas: "
            f"{median(extended_times):.3f} s"
        )

    if record_times:
        lines.append(f"Vidējais pilnais ieraksta laiks: {mean(record_times):.3f} s")
        lines.append(f"Mediānais pilnais ieraksta laiks: {median(record_times):.3f} s")

    lines.extend(["", "REZULTĀTI PA IERAKSTIEM"])

    for result in results:
        vehicle = result.get("vehicle") or {}
        plate_result = result.get("plate_result") or {}
        diagnostics = result.get("diagnostics") or {}
        reliability = diagnostics.get("diagnostic_reliability") or {}

        lines.append(
            f'{result["sample_id"]}: '
            f'status={result["status"]}; '
            f'vehicle={vehicle.get("vehicle_type", "")}; '
            f'plate={plate_result.get("normalized_plate", "")}; '
            f'reliability={reliability.get("level", "n/a")}'
        )

    lines.extend([
        "",
        "PIEZĪMES",
        "Etalona dati šajā programmā netiek izmantoti.",
        "Programma apstrādā visus norādītā ievades faila ierakstus.",
        "RAW OCR teksts tiek saglabāts atsevišķi no normalizētā rezultāta.",
        "Semantiskie lauki ir modeļa novērtējumi, nevis izmērīta precizitāte.",
        (
            "Diagnostic reliability ir integrēts diagnostikas rādītājs, "
            "nevis pareizības varbūtība."
        ),
        (
            "development_v1 sliekšņus neatļauts pielāgot pēc neatkarīgās "
            "testa kopas rezultātiem."
        ),
    ])

    return "\n".join(lines)


def print_record_result(result):
    """Izvada galveno informāciju par vienu apstrādāto attēlu."""
    vehicle = result.get("vehicle") or {}
    plate_result = result.get("plate_result") or {}
    diagnostics = result.get("diagnostics") or {}
    reliability = diagnostics.get("diagnostic_reliability") or {}
    timing = result.get("extended_timing") or {}

    print(f'Statuss: {result["status"]}')

    if result["reason"]:
        print(f'Iemesls: {result["reason"]}')

    if vehicle:
        print(
            "Transportlīdzeklis: "
            f'{vehicle.get("vehicle_type", "")}; '
            f'confidence={vehicle.get("confidence", 0.0):.4f}'
        )

    if plate_result:
        print(
            "Numura zīme: "
            f'{plate_result.get("normalized_plate", "")}; '
            f'validācija={plate_result.get("validation_status", "")}'
        )

    print(
        "Reliability: "
        f'{reliability.get("level", "n/a")}; '
        f'score={reliability.get("score", 0.0):.3f}'
    )
    print(
        "Paplašinātās apstrādes laiks: "
        f'{timing.get("extended_processing_time", 0.0):.3f} s'
    )
    print(f'Pilnais ieraksta laiks: {result.get("total_record_time", 0.0):.3f} s')


def main():
    """Palaiž pilnu attēlu apstrādes secību."""
    prepare_directories()

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Nav atrasts ievades fails: {INPUT_FILE}")

    records = read_input_records(INPUT_FILE)

    if not records:
        raise ValueError("Ievades failā nav datu ierakstu.")

    print("PROTOTIPA ATTĒLU APSTRĀDE")
    print("=" * 72)
    print(f"Ierakstu skaits: {len(records)}")
    print("Etalona dati: NETIEK IZMANTOTI")
    print()

    # Modeļi tiek inicializēti vienu reizi pirms visu attēlu apstrādes.
    print("Pamatmodeļu inicializācija...")
    vehicle_model, plate_detector, ocr_recognizer, core_initialization = initialize_core_models()

    print("Semantiskā modeļa inicializācija...")
    semantic_model, semantic_processor, semantic_init_time = initialize_semantic_model()

    initialization = {
        **core_initialization,
        "semantic_model": semantic_init_time,
    }

    results = []

    # Katrs ieraksts tiek apstrādāts secīgi un rezultāts tiek saglabāts atsevišķi.
    for index, record in enumerate(records, start=1):
        print()
        print("-" * 72)
        print(f'[{index}/{len(records)}] ID: {record["sample_id"]}')
        print(f'Attēls: {record["image_file"]}')

        record_start = perf_counter()

        core_result, image = process_core_record(
            record,
            vehicle_model,
            plate_detector,
            ocr_recognizer,
            PLATES_DIR,
        )

        core_pipeline_time = core_result["timing"]["total_processing_time"]

        # Ja attēls nav pieejams, diagnostikas moduļiem tiek izmantots tukšs rezultāts.
        if image is None:
            image_diagnostics = empty_image_diagnostics()
            semantic_result = empty_semantic_result()
        else:
            image_diagnostics = analyze_image(image, core_result)
            semantic_result = analyze_semantics(
                image,
                core_result,
                semantic_model,
                semantic_processor,
            )

        result = build_extended_result(core_result, image_diagnostics, semantic_result)

        result["extended_timing"] = {
            "core_pipeline_time": core_pipeline_time,
            "diagnostics_time": image_diagnostics.get("diagnostics_time", 0.0),
            "semantic_time": semantic_result.get("semantic_time", 0.0),
            "visualization_time": None,
            "extended_processing_time": None,
        }

        visualization_start = perf_counter()

        if image is not None:
            try:
                visualization_file = create_visualization(
                    image,
                    result,
                    VISUALIZATIONS_DIR / f'{record["sample_id"]}_final.jpg',
                )
                result["visualization_file"] = visualization_file
            except Exception as error:
                result["visualization_file"] = ""

                if result["status"] == "success":
                    result["status"] = "save_error"
                    result["reason"] = (
                        "visualization_save_failed; "
                        f"{type(error).__name__}: {error}"
                    )
        else:
            result["visualization_file"] = ""

        result["extended_timing"]["visualization_time"] = perf_counter() - visualization_start
        result["extended_timing"]["extended_processing_time"] = perf_counter() - record_start

        json_start = perf_counter()

        try:
            result["json_file"] = save_json_result(result)
        except Exception as error:
            previous_status = result["status"]
            result["json_file"] = ""
            result["status"] = "save_error"
            result["reason"] = (
                "json_save_failed; "
                f"previous_status={previous_status}; "
                f"{type(error).__name__}: {error}"
            )

        result["json_save_time"] = perf_counter() - json_start
        result["total_record_time"] = perf_counter() - record_start

        results.append(result)
        print_record_result(result)

    # Pēc visu attēlu apstrādes tiek saglabāts kopējais CSV un kopsavilkums.
    save_csv(results)
    summary = build_summary(results, initialization)
    SUMMARY_FILE.write_text(summary, encoding="utf-8")

    print()
    print("=" * 72)
    print(summary)
    print()
    print("=" * 72)
    print("Prototipa attēlu apstrāde pabeigta.")
    print(f"CSV: {CSV_FILE}")
    print(f"Kopsavilkums: {SUMMARY_FILE}")
    print(f"Rezultāti: {RESULTS_DIR}")


if __name__ == "__main__":
    main()