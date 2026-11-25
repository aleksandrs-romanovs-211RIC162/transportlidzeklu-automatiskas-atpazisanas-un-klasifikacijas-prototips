from statistics import median
from time import perf_counter
import math

import cv2
import numpy as np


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


def bbox_xywh(bbox):
    """Pārveido bbox formātu no x1,y1,x2,y2 uz x,y,width,height."""
    if bbox is None:
        return None

    x1, y1, x2, y2 = bbox

    return {
        "x": x1,
        "y": y1,
        "width": x2 - x1,
        "height": y2 - y1,
    }


def calculate_quality_metrics(image):
    """Aprēķina attēla spilgtuma, kontrasta un asuma rādītājus."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return {
        "brightness": float(np.mean(gray)),
        "contrast": float(np.std(gray)),
        "blur_score": float(
            cv2.Laplacian(gray, cv2.CV_64F).var()
        ),
    }


def normalize_line_angle(angle):
    """Pārnes līnijas leņķi diapazonā no -90 līdz 90 grādiem."""
    while angle <= -90:
        angle += 180

    while angle > 90:
        angle -= 180

    return angle


def estimate_plate_tilt(plate_crop):
    """Novērtē numura zīmes slīpumu pēc noteikto līniju leņķu mediānas."""
    if plate_crop is None or plate_crop.size == 0:
        return None, 0

    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)

    # Numura zīmes attēls tiek palielināts, ja tā platums ir mazāks par 80 pikseļiem.
    if gray.shape[1] < 80:
        scale = 80 / gray.shape[1]
        gray = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 50, 150)

    min_line_length = max(
        20,
        int(gray.shape[1] * 0.25),
    )

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=20,
        minLineLength=min_line_length,
        maxLineGap=12,
    )

    if lines is None:
        return None, 0

    horizontal_angles = []
    lines = np.asarray(lines).reshape(-1, 4)

    for line in lines:
        x1, y1, x2, y2 = [int(value) for value in line]

        dx = x2 - x1
        dy = y2 - y1

        if dx == 0 and dy == 0:
            continue

        angle = math.degrees(math.atan2(dy, dx))
        angle = normalize_line_angle(angle)

        if abs(angle) <= 30:
            horizontal_angles.append(angle)

    if not horizontal_angles:
        return None, 0

    return (
        float(median(horizontal_angles)),
        len(horizontal_angles),
    )


def bbox_size(bbox):
    """Atgriež bbox platumu, augstumu un laukumu."""
    x1, y1, x2, y2 = bbox

    width = x2 - x1
    height = y2 - y1

    return width, height, width * height


def calculate_geometry(image, vehicle_bbox, plate_bbox):
    """Aprēķina transportlīdzekļa un numura zīmes ģeometriskos rādītājus."""
    image_height, image_width = image.shape[:2]
    image_area = image_width * image_height

    vehicle_width, vehicle_height, vehicle_area = bbox_size(vehicle_bbox)
    plate_width, plate_height, plate_area = bbox_size(plate_bbox)

    return {
        "image_width": image_width,
        "image_height": image_height,
        "vehicle_width_px": vehicle_width,
        "vehicle_height_px": vehicle_height,
        "vehicle_area_ratio": vehicle_area / image_area,
        "plate_width_px": plate_width,
        "plate_height_px": plate_height,
        "plate_aspect_ratio": (
            plate_width / plate_height
            if plate_height > 0
            else None
        ),
        "plate_area_ratio_image": plate_area / image_area,
        "plate_area_ratio_vehicle": (
            plate_area / vehicle_area
            if vehicle_area > 0
            else None
        ),
    }


def calculate_plate_position(vehicle_bbox, plate_bbox):
    """Nosaka numura zīmes pozīciju transportlīdzekļa ierobežojošā taisnstūra deviņās zonās."""
    vx1, vy1, vx2, vy2 = vehicle_bbox
    px1, py1, px2, py2 = plate_bbox

    vehicle_width = vx2 - vx1
    vehicle_height = vy2 - vy1

    plate_center_x = ((px1 + px2) / 2 - vx1) / vehicle_width
    plate_center_y = ((py1 + py2) / 2 - vy1) / vehicle_height

    if plate_center_x < 0.33:
        horizontal = "left"
    elif plate_center_x > 0.67:
        horizontal = "right"
    else:
        horizontal = "center"

    if plate_center_y < 0.33:
        vertical = "upper"
    elif plate_center_y > 0.67:
        vertical = "lower"
    else:
        vertical = "middle"

    return f"{vertical}_{horizontal}"


def analyze_image(image, core_result):
    """Apvieno attēla kvalitātes un ģeometrijas diagnostiku."""
    start = perf_counter()

    result = {
        "status": "",
        "reason": "",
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
        "diagnostics_time": None,
    }

    try:
        # Visam attēlam tiek aprēķināti spilgtuma, kontrasta un asuma rādītāji.
        result["image_quality"] = calculate_quality_metrics(image)

        vehicle = core_result.get("vehicle") or {}
        plate = core_result.get("plate") or {}

        vehicle_bbox = vehicle.get("bbox")
        plate_bbox = plate.get("bbox_global")

        if vehicle_bbox is None:
            result["status"] = "partial"
            result["reason"] = "vehicle_bbox_missing"
            return result

        if plate_bbox is None:
            result["status"] = "partial"
            result["reason"] = "plate_bbox_missing"
            return result

        image_height, image_width = image.shape[:2]

        vehicle_bbox = clip_bbox(
            vehicle_bbox,
            image_width,
            image_height,
        )
        plate_bbox = clip_bbox(
            plate_bbox,
            image_width,
            image_height,
        )

        if vehicle_bbox is None:
            result["status"] = "error"
            result["reason"] = "invalid_vehicle_bbox"
            return result

        if plate_bbox is None:
            result["status"] = "error"
            result["reason"] = "invalid_plate_bbox"
            return result

        result["geometry"] = calculate_geometry(
            image,
            vehicle_bbox,
            plate_bbox,
        )

        result["vehicle_box"] = bbox_xywh(vehicle_bbox)
        result["plate_box"] = bbox_xywh(plate_bbox)

        result["plate_position"] = calculate_plate_position(
            vehicle_bbox,
            plate_bbox,
        )

        # Numura izgriezumam tiek aprēķināti atsevišķi kvalitātes rādītāji.
        plate_crop, _ = crop_by_bbox(image, plate_bbox)

        if plate_crop is None:
            result["status"] = "error"
            result["reason"] = "invalid_plate_crop"
            return result

        result["plate_quality"] = calculate_quality_metrics(
            plate_crop
        )

        tilt_degrees, line_count = estimate_plate_tilt(
            plate_crop
        )

        result["plate_tilt"]["degrees"] = tilt_degrees
        result["plate_tilt"]["line_count"] = line_count

        result["status"] = "success"
        result["reason"] = ""

        return result

    except Exception as error:
        result["status"] = "error"
        result["reason"] = f"{type(error).__name__}: {error}"
        return result

    finally:
        result["diagnostics_time"] = perf_counter() - start