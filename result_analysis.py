import cv2
import numpy as np


RULES_VERSION = 'development_v1'
VEHICLE_SIZE_SMALL = 40.0
VEHICLE_SIZE_LARGE = 60.0
PLATE_SIZE_SMALL = 0.25
PLATE_SIZE_LARGE = 0.70
BRIGHTNESS_LOW = 95.0
BRIGHTNESS_HIGH = 132.0
CONTRAST_LOW = 54.0
CONTRAST_HIGH = 69.0
IMAGE_SHARPNESS_LOW = 100.0
IMAGE_SHARPNESS_HIGH = 380.0
PLATE_SHARPNESS_LOW = 200.0
PLATE_SHARPNESS_HIGH = 1500.0
PLATE_QUALITY_LOW = 0.35
PLATE_QUALITY_HIGH = 0.70
RELIABILITY_MEDIUM = 0.60
RELIABILITY_HIGH = 0.80
STRONG_TILT_DEGREES = 15.0
REFERENCE_PLATE_BLUR = 359.99
REFERENCE_PLATE_CONTRAST = 45.72
REFERENCE_PLATE_AREA = 0.003382
PANEL_BACKGROUND = (38, 38, 38)
PANEL_TEXT = (245, 245, 245)
VEHICLE_BOX_COLOR = (0, 0, 220)
VEHICLE_LABEL_COLOR = (0, 0, 175)
PLATE_BOX_COLOR = (0, 180, 0)
PLATE_LABEL_COLOR = (0, 135, 0)


# Palīgfunkcijas diagnostikas līmeņu noteikšanai
def limit(value, minimum=0.0, maximum=1.0):
    return max(minimum, min(maximum, value))


def level_three(value, low_limit, high_limit):
    if value is None:
        return 'n/a'
    if value < low_limit:
        return 'low'
    if value < high_limit:
        return 'medium'
    return 'high'


def vehicle_size_level(area_percent):
    if area_percent is None:
        return 'n/a'
    if area_percent < VEHICLE_SIZE_SMALL:
        return 'small'
    if area_percent < VEHICLE_SIZE_LARGE:
        return 'medium'
    return 'large'


def plate_size_level(area_percent):
    if area_percent is None:
        return 'n/a'
    if area_percent < PLATE_SIZE_SMALL:
        return 'small'
    if area_percent < PLATE_SIZE_LARGE:
        return 'medium'
    return 'large'


def brightness_level(value):
    if value is None:
        return 'n/a'
    if value < BRIGHTNESS_LOW:
        return 'low'
    if value < BRIGHTNESS_HIGH:
        return 'normal'
    return 'high'


def contrast_level(value):
    if value is None:
        return 'n/a'
    if value < CONTRAST_LOW:
        return 'low'
    if value < CONTRAST_HIGH:
        return 'normal'
    return 'high'


def plate_quality_level(score):
    if score is None:
        return 'n/a'
    if score < PLATE_QUALITY_LOW:
        return 'low'
    if score < PLATE_QUALITY_HIGH:
        return 'medium'
    return 'high'


def reliability_level(score):
    if score is None:
        return 'n/a'
    if score < RELIABILITY_MEDIUM:
        return 'low'
    if score < RELIABILITY_HIGH:
        return 'medium'
    return 'high'


def plate_readability_level(quality_score, tilt_degrees):
    quality = plate_quality_level(quality_score)
    if quality == 'low':
        readability = 'difficult'
    elif quality == 'medium':
        readability = 'acceptable'
    elif quality == 'high':
        readability = 'good'
    else:
        return 'n/a'
    if tilt_degrees is None:
        return readability
    if abs(float(tilt_degrees)) > STRONG_TILT_DEGREES:
        if readability == 'good':
            return 'acceptable'
        if readability == 'acceptable':
            return 'difficult'
    return readability


def bbox_text(box):
    if not box:
        return 'n/a'
    return (
        f"x={box.get('x', '-')}, "
        f"y={box.get('y', '-')}, "
        f"w={box.get('width', '-')}, "
        f"h={box.get('height', '-')}"
    )


# Numura zīmes kvalitātes un diagnostiskās uzticamības rādītāju aprēķins
def calculate_plate_quality(image_diagnostics):
    plate_quality = image_diagnostics.get('plate_quality') or {}
    geometry = image_diagnostics.get('geometry') or {}
    blur = plate_quality.get('blur_score')
    contrast = plate_quality.get('contrast')
    area = geometry.get('plate_area_ratio_image')
    if blur is None or contrast is None or area is None:
        return None
    blur_part = limit(blur / (2 * REFERENCE_PLATE_BLUR))
    contrast_part = limit(contrast / (2 * REFERENCE_PLATE_CONTRAST))
    size_part = limit(area / (2 * REFERENCE_PLATE_AREA))
    return 0.4 * blur_part + 0.3 * contrast_part + 0.3 * size_part


def calculate_reliability(core_result, plate_quality_score):
    plate = core_result.get('plate') or {}
    ocr = core_result.get('ocr') or {}
    plate_result = core_result.get('plate_result') or {}
    plate_confidence = plate.get('confidence')
    ocr_confidence = ocr.get('mean_character_confidence')
    if plate_confidence is None:
        plate_confidence = 0.0
    if ocr_confidence is None:
        ocr_confidence = 0.0
    validation_score = 1.0 if plate_result.get('validation_status') == 'valid' else 0.0
    if plate_quality_score is None:
        plate_quality_score = 0.0
    # Diagnostiskais rādītājs nav pareizas atpazīšanas varbūtība.
    score = (
        0.25 * plate_confidence
        + 0.35 * ocr_confidence
        + 0.20 * validation_score
        + 0.20 * plate_quality_score
    )
    score = limit(score)
    return (score, reliability_level(score))


def semantic_label(semantic_result, field_name):
    field = semantic_result.get(field_name) or {}
    return field.get('label', 'n/a')


# Atpazīšanas rezultāta papildināšana ar attēla un semantiskās diagnostikas datiem
def build_extended_result(core_result, image_diagnostics, semantic_result):
    vehicle = core_result.get('vehicle') or {}
    plate = core_result.get('plate') or {}
    ocr = core_result.get('ocr') or {}
    plate_result = core_result.get('plate_result') or {}
    image_quality = image_diagnostics.get('image_quality') or {}
    plate_quality = image_diagnostics.get('plate_quality') or {}
    geometry = image_diagnostics.get('geometry') or {}
    tilt = image_diagnostics.get('plate_tilt') or {}
    vehicle_area_percent = geometry.get('vehicle_area_ratio')
    if vehicle_area_percent is not None:
        vehicle_area_percent *= 100.0
    plate_area_percent = geometry.get('plate_area_ratio_image')
    if plate_area_percent is not None:
        plate_area_percent *= 100.0
    quality_score = calculate_plate_quality(image_diagnostics)
    reliability_score, reliability_name = calculate_reliability(core_result, quality_score)
    final_result = dict(core_result)
    final_result['diagnostics'] = {
        'status': image_diagnostics.get('status', ''),
        'reason': image_diagnostics.get('reason', ''),
        'vehicle': {
            'type': vehicle.get('vehicle_type', ''),
            'confidence': vehicle.get('confidence'),
            'detected_count': vehicle.get('detected_vehicle_count'),
            'view_estimate': semantic_label(semantic_result, 'vehicle_view'),
            'area_percent': vehicle_area_percent,
            'size_level': vehicle_size_level(vehicle_area_percent),
            'box': image_diagnostics.get('vehicle_box'),
            'box_text': bbox_text(image_diagnostics.get('vehicle_box')),
        },
        'plate': {
            'text': plate_result.get('normalized_plate', ''),
            'detection_confidence': plate.get('confidence'),
            'ocr_mean_confidence': ocr.get('mean_character_confidence'),
            'validation_status': plate_result.get('validation_status', ''),
            'position': image_diagnostics.get('plate_position', 'n/a'),
            'area_percent': plate_area_percent,
            'size_level': plate_size_level(plate_area_percent),
            'tilt_degrees': tilt.get('degrees'),
            'tilt_line_count': tilt.get('line_count', 0),
            'quality_score': quality_score,
            'quality_level': plate_quality_level(quality_score),
            'readability_level': plate_readability_level(
                quality_score, tilt.get('degrees')
            ),
            'visibility_estimate': semantic_label(semantic_result, 'plate_visibility'),
            'view_estimate': semantic_label(semantic_result, 'plate_view'),
            'box': image_diagnostics.get('plate_box'),
            'box_text': bbox_text(image_diagnostics.get('plate_box')),
        },
        'scene': {
            'weather_estimate': semantic_label(semantic_result, 'weather'),
            'lighting_estimate': semantic_label(semantic_result, 'lighting'),
        },
        'image_quality': {
            'brightness': image_quality.get('brightness'),
            'brightness_level': brightness_level(image_quality.get('brightness')),
            'contrast': image_quality.get('contrast'),
            'contrast_level': contrast_level(image_quality.get('contrast')),
            'image_sharpness_score': image_quality.get('blur_score'),
            'image_sharpness_level': level_three(
                image_quality.get('blur_score'),
                IMAGE_SHARPNESS_LOW,
                IMAGE_SHARPNESS_HIGH,
            ),
            'plate_sharpness_score': plate_quality.get('blur_score'),
            'plate_sharpness_level': level_three(
                plate_quality.get('blur_score'),
                PLATE_SHARPNESS_LOW,
                PLATE_SHARPNESS_HIGH,
            ),
        },
        'diagnostic_reliability': {
            'score': reliability_score,
            'level': reliability_name,
        },
        'diagnostic_rules': {
            'version': RULES_VERSION,
        },
    }
    final_result['semantic'] = semantic_result
    return final_result


# Palīgfunkcijas vizualizācijas teksta sagatavošanai
def format_value(value, digits=2):
    if value is None:
        return 'n/a'
    return f'{float(value):.{digits}f}'


def join_parts(*parts):
    clean_parts = [str(part).strip() for part in parts if str(part).strip()]
    return '; '.join(clean_parts)


def text_scale(text, max_width, start=0.58):
    scale = start
    while scale > 0.4:
        width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
        if width <= max_width:
            return scale
        scale -= 0.02
    return scale


def draw_object_label(image, text, x, y, color):
    scale = text_scale(text, image.shape[1] - 20, 0.58)
    (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = max(0, min(image.shape[1] - text_width - 12, x))
    y = max(text_height + 10, min(image.shape[0] - 5, y))
    cv2.rectangle(image, (x, y - text_height - 8), (x + text_width + 10, y + baseline + 3), color, -1)
    cv2.putText(image, text, (x + 5, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_line(image, text, x, y, width):
    scale = text_scale(text, width, 0.58)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, PANEL_TEXT, 1, cv2.LINE_AA)


def create_canvas(original):
    photo_height, photo_width = original.shape[:2]
    if photo_width < 1500:
        panel_height = 310
    else:
        panel_height = 285
    canvas = np.full((photo_height + panel_height, photo_width, 3), PANEL_BACKGROUND, dtype=np.uint8)
    canvas[:photo_height, :photo_width] = original
    return (canvas, photo_height)


def information_lines(result):
    diagnostics = result.get('diagnostics') or {}
    vehicle = diagnostics.get('vehicle') or {}
    plate = diagnostics.get('plate') or {}
    scene = diagnostics.get('scene') or {}
    quality = diagnostics.get('image_quality') or {}
    reliability = diagnostics.get('diagnostic_reliability') or {}
    extended_timing = result.get('extended_timing') or {}
    left = [
        join_parts(
            f"Vehicle: {vehicle.get('type', '')}",
            f"detection {format_value(vehicle.get('confidence'), 3)}",
            f"view estimate {vehicle.get('view_estimate', 'n/a')}",
        ),
        f"Vehicle size: {vehicle.get('size_level', 'n/a')} "
        f"({format_value(vehicle.get('area_percent'))}% of image)",
        f"Vehicle box: {vehicle.get('box_text', 'n/a')}",
        join_parts(
            f"Plate: {plate.get('text', '')}",
            f"detection {format_value(plate.get('detection_confidence'), 3)}",
            f"OCR {format_value(plate.get('ocr_mean_confidence'), 3)}",
            plate.get('validation_status', ''),
        ),
        join_parts(
            f"Plate size: {plate.get('size_level', 'n/a')} "
            f"({format_value(plate.get('area_percent'), 3)}%)",
            f"position {plate.get('position', 'n/a')}",
        ),
        join_parts(
            f"Plate tilt: {format_value(plate.get('tilt_degrees'))} deg",
            f"quality {plate.get('quality_level', 'n/a')} "
            f"({format_value(plate.get('quality_score'), 3)})",
            f"readability {plate.get('readability_level', 'n/a')}",
        ),
    ]
    right = [
        join_parts(
            f"Weather estimate: {scene.get('weather_estimate', 'n/a')}",
            f"lighting estimate: {scene.get('lighting_estimate', 'n/a')}",
        ),
        join_parts(
            f"Plate estimates: visibility {plate.get('visibility_estimate', 'n/a')}",
            f"view {plate.get('view_estimate', 'n/a')}",
        ),
        f"Brightness: {format_value(quality.get('brightness'))} "
        f"({quality.get('brightness_level', 'n/a')})",
        f"Contrast: {format_value(quality.get('contrast'))} "
        f"({quality.get('contrast_level', 'n/a')})",
        join_parts(
            f"Sharpness: image {quality.get('image_sharpness_level', 'n/a')} "
            f"({format_value(quality.get('image_sharpness_score'))})",
            f"plate {quality.get('plate_sharpness_level', 'n/a')} "
            f"({format_value(quality.get('plate_sharpness_score'))})",
        ),
        join_parts(
            f"Reliability: {reliability.get('level', 'n/a')} "
            f"({format_value(reliability.get('score'), 3)})",
            f"core pipeline time "
            f"{format_value(extended_timing.get('core_pipeline_time'), 3)} s",
        ),
    ]
    return (left, right)


# Ierobežojošo taisnstūru un informācijas paneļa attēlošana
def draw_boxes(canvas, photo_height, result):
    diagnostics = result.get('diagnostics') or {}
    vehicle = diagnostics.get('vehicle') or {}
    plate = diagnostics.get('plate') or {}
    vehicle_box = vehicle.get('box') or {}
    plate_box = plate.get('box') or {}
    if vehicle_box:
        x1 = int(vehicle_box['x'])
        y1 = int(vehicle_box['y'])
        x2 = x1 + int(vehicle_box['width'])
        y2 = y1 + int(vehicle_box['height'])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), VEHICLE_BOX_COLOR, 3)
        label = join_parts(
            str(vehicle.get('type', '')).upper(),
            f"conf {format_value(vehicle.get('confidence'), 3)}",
            f"view est. {vehicle.get('view_estimate', 'n/a')}",
        )
        draw_object_label(canvas, label, x1, min(y2 + 27, photo_height - 6), VEHICLE_LABEL_COLOR)
    if plate_box:
        x1 = int(plate_box['x'])
        y1 = int(plate_box['y'])
        x2 = x1 + int(plate_box['width'])
        y2 = y1 + int(plate_box['height'])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), PLATE_BOX_COLOR, 3)
        label = join_parts(
            plate.get('text', ''),
            f"OCR {format_value(plate.get('ocr_mean_confidence'), 3)}",
            plate.get('validation_status', ''),
        )
        draw_object_label(canvas, label, x1, min(y2 + 27, photo_height - 6), PLATE_LABEL_COLOR)


def draw_information(canvas, photo_height, result):
    left, right = information_lines(result)
    width = canvas.shape[1]
    margin = 20
    gap = 35
    column_width = (width - margin * 2 - gap) // 2
    left_x = margin
    right_x = margin + column_width + gap
    y_start = photo_height + 34
    line_step = 38
    for index, line in enumerate(left):
        draw_line(canvas, line, left_x, y_start + index * line_step, column_width)
    for index, line in enumerate(right):
        draw_line(canvas, line, right_x, y_start + index * line_step, column_width)


def create_visualization(image, result, output_file):
    canvas, photo_height = create_canvas(image)
    draw_boxes(canvas, photo_height, result)
    draw_information(canvas, photo_height, result)
    if not cv2.imwrite(str(output_file), canvas):
        raise IOError(f'Neizdevās saglabāt vizualizāciju: {output_file}')
    return str(output_file)