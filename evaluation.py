from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean, median
import csv
import re

from openpyxl import load_workbook


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_GROUND_TRUTH = PROJECT_DIR / 'experiment' / 'ground_truth_final_test.xlsx'
DEFAULT_PREDICTIONS = PROJECT_DIR / 'logs' / 'final_test_results.csv'
DEFAULT_OUTPUT_DIR = PROJECT_DIR / 'results' / 'evaluation'


# Ierakstu identifikatoru un numura zīmju teksta normalizācija pirms salīdzināšanas
def normalize_sample_id(value):
    return str(value).strip().zfill(3)


def canonical_plate(value):
    text = str(value or '').strip().upper()
    return re.sub(r'[\s-]+', '', text)


def read_ground_truth(file_path):
    workbook = load_workbook(file_path, read_only=True, data_only=True)
    sheet = workbook.active
    headers = [cell.value for cell in sheet[1]]
    required = {'sample_id', 'vehicle_type_gt', 'plate_gt'}
    missing = required - set(headers)
    if missing:
        workbook.close()
        raise ValueError(f'Ground Truth failā trūkst kolonnas: {sorted(missing)}')
    records = {}
    for values in sheet.iter_rows(min_row=2, values_only=True):
        row = dict(zip(headers, values))
        if row.get('sample_id') is None:
            continue
        sample_id = normalize_sample_id(row['sample_id'])
        if sample_id in records:
            workbook.close()
            raise ValueError(f'Ground Truth failā atkārtojas sample_id: {sample_id}')
        vehicle_type = str(row.get('vehicle_type_gt') or '').strip().lower()
        plate = str(row.get('plate_gt') or '').strip().upper()
        if not vehicle_type:
            workbook.close()
            raise ValueError(f'Nav vehicle_type_gt ierakstam {sample_id}')
        if not plate:
            workbook.close()
            raise ValueError(f'Nav plate_gt ierakstam {sample_id}')
        records[sample_id] = {'sample_id': sample_id, 'vehicle_type_gt': vehicle_type, 'plate_gt': plate}
    workbook.close()
    if not records:
        raise ValueError('Ground Truth failā nav datu ierakstu.')
    return records


def read_predictions(file_path):
    records = {}
    with Path(file_path).open('r', encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        required = {
            'sample_id',
            'status',
            'vehicle_type',
            'normalized_plate',
            'plate_candidate_count',
            'ocr_raw_text',
            'validation_status',
            'total_record_time',
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Prognožu CSV failā trūkst kolonnas: {sorted(missing)}')
        for row in reader:
            sample_id = normalize_sample_id(row['sample_id'])
            if sample_id in records:
                raise ValueError(f'Prognožu failā atkārtojas sample_id: {sample_id}')
            records[sample_id] = row
    if not records:
        raise ValueError('Prognožu CSV failā nav datu ierakstu.')
    return records

# Levenshtein attālums CER aprēķinam
def edit_distance(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for row_index, ref_char in enumerate(reference, start=1):
        current = [row_index]
        for col_index, pred_char in enumerate(prediction, start=1):
            insertion = current[col_index - 1] + 1
            deletion = previous[col_index] + 1
            substitution = previous[col_index - 1] + (ref_char != pred_char)
            current.append(min(insertion, deletion, substitution))
        previous = current
    return previous[-1]


def parse_int(value, default=0):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def parse_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

# Etalondatu un prototipa prognožu salīdzināšana pēc sample_id
def evaluate(ground_truth, predictions):
    gt_ids = set(ground_truth)
    prediction_ids = set(predictions)
    missing_predictions = sorted(gt_ids - prediction_ids)
    extra_predictions = sorted(prediction_ids - gt_ids)
    rows = []
    for sample_id in sorted(gt_ids):
        gt = ground_truth[sample_id]
        pred = predictions.get(sample_id, {})
        vehicle_gt = gt['vehicle_type_gt']
        vehicle_pred = str(pred.get('vehicle_type') or '').strip().lower()
        plate_gt = canonical_plate(gt['plate_gt'])
        plate_pred = canonical_plate(pred.get('normalized_plate'))
        distance = edit_distance(plate_gt, plate_pred)
        reference_length = len(plate_gt)
        sample_cer = distance / reference_length if reference_length > 0 else None
        vehicle_correct = vehicle_pred == vehicle_gt
        plate_exact = plate_pred == plate_gt
        joint_correct = vehicle_correct and plate_exact
        rows.append({
            'sample_id': sample_id,
            'status': pred.get('status', 'missing_prediction'),
            'vehicle_type_gt': vehicle_gt,
            'vehicle_type_pred': vehicle_pred,
            'vehicle_correct': vehicle_correct,
            'plate_gt': gt['plate_gt'],
            'plate_pred': pred.get('normalized_plate', ''),
            'plate_gt_canonical': plate_gt,
            'plate_pred_canonical': plate_pred,
            'plate_exact_match': plate_exact,
            'edit_distance': distance,
            'gt_character_count': reference_length,
            'sample_cer': sample_cer,
            'plate_candidate_found': parse_int(pred.get('plate_candidate_count')) > 0,
            'ocr_text_present': bool(canonical_plate(pred.get('ocr_raw_text'))),
            'validation_status': pred.get('validation_status', ''),
            'joint_correct': joint_correct,
            'total_record_time': parse_float(pred.get('total_record_time')),
        })
    return (rows, missing_predictions, extra_predictions)


def percent(part, total):
    if total == 0:
        return 0.0
    return 100.0 * part / total

# Klasifikācijas, numura teksta sakritības, CER un apstrādes laika rādītāju apkopošana
def build_summary(rows, missing_predictions, extra_predictions):
    total = len(rows)
    vehicle_correct = sum((row['vehicle_correct'] for row in rows))
    plate_exact = sum((row['plate_exact_match'] for row in rows))
    joint_correct = sum((row['joint_correct'] for row in rows))
    plate_candidates = sum((row['plate_candidate_found'] for row in rows))
    ocr_present = sum((row['ocr_text_present'] for row in rows))
    total_edits = sum((row['edit_distance'] for row in rows))
    total_characters = sum((row['gt_character_count'] for row in rows))
    corpus_cer = total_edits / total_characters if total_characters > 0 else 0.0
    status_counts = Counter((row['status'] for row in rows))
    class_names = sorted({row['vehicle_type_gt'] for row in rows})
    record_times = [row['total_record_time'] for row in rows if row['total_record_time'] is not None]
    lines = [
        'TRANSPORTLĪDZEKĻU ATPAZĪŠANAS UN KLASIFIKĀCIJAS PROTOTIPA NOVĒRTĒJUMS',
        '=' * 72,
        f'Ground Truth ieraksti: {total}',
        f'Trūkstošas prognozes: {len(missing_predictions)}',
        f'Papildu prognozes bez Ground Truth: {len(extra_predictions)}',
        '',
        'GALVENIE RĀDĪTĀJI',
        f'Vehicle Accuracy: {vehicle_correct}/{total} = {percent(vehicle_correct, total):.2f}%',
        f'Plate Exact Match: {plate_exact}/{total} = {percent(plate_exact, total):.2f}%',
        f'CER: {total_edits}/{total_characters} = {100.0 * corpus_cer:.2f}%',
        f'Vehicle + Plate Exact Match: {joint_correct}/{total} = {percent(joint_correct, total):.2f}%',
        '',
        'PAPILDU RĀDĪTĀJI',
        f'Plate candidate atrasts: {plate_candidates}/{total} = {percent(plate_candidates, total):.2f}%',
        f'OCR teksts iegūts: {ocr_present}/{total} = {percent(ocr_present, total):.2f}%',
        '',
        'VEHICLE ACCURACY PA KLASĒM',
    ]
    for class_name in class_names:
        class_rows = [row for row in rows if row['vehicle_type_gt'] == class_name]
        correct = sum((row['vehicle_correct'] for row in class_rows))
        lines.append(f'{class_name}: {correct}/{len(class_rows)} = {percent(correct, len(class_rows)):.2f}%')
    lines.extend([
        '',
        'PIPELINE STATUSI',
    ])
    for status, count in sorted(status_counts.items()):
        lines.append(f'{status}: {count}')
    if record_times:
        lines.extend([
            '',
            'APSTRĀDES LAIKS',
            f'Vidējais total_record_time: {mean(record_times):.3f} s',
            f'Mediānais total_record_time: {median(record_times):.3f} s',
        ])
    lines.extend([
        '',
        'NOVĒRTĒŠANAS METODIKA',
        'Prototipa atpazīšanas rezultāti tiek salīdzināti ar atsevišķi saglabātiem etalondatiem (Ground Truth).',
        'Etalondatu un prognožu ierakstu sasaistīšanai tiek izmantots sample_id.',
        'Transportlīdzekļa klasifikācijas precizitāte tiek noteikta, salīdzinot prognozēto un etalona klasi.',
        'Numura zīmju teksti tiek salīdzināti, ignorējot burtu reģistru, atstarpes un defises.',
        'CER tiek aprēķināts kā kopējais Levenshtein attālums, dalīts ar etalona numuru simbolu kopskaitu.',
        'Trūkstošās prognozes tiek iekļautas novērtējumā kā neatbilstoši rezultāti.',
        'Numura zīmes kandidāta noteikšana norāda uz detekcijas esamību, nevis lokalizācijas precizitāti.',
    ])
    if missing_predictions:
        lines.extend([
            '',
            'TRŪKSTOŠIE SAMPLE_ID',
            ', '.join(missing_predictions),
        ])
    if extra_predictions:
        lines.extend([
            '',
            'PAPILDU SAMPLE_ID',
            ', '.join(extra_predictions),
        ])
    return '\n'.join(lines)

# Detalizēto rezultātu saglabāšana CSV failā
def save_details(rows, output_file):
    fieldnames = [
        'sample_id',
        'status',
        'vehicle_type_gt',
        'vehicle_type_pred',
        'vehicle_correct',
        'plate_gt',
        'plate_pred',
        'plate_gt_canonical',
        'plate_pred_canonical',
        'plate_exact_match',
        'edit_distance',
        'gt_character_count',
        'sample_cer',
        'plate_candidate_found',
        'ocr_text_present',
        'validation_status',
        'joint_correct',
        'total_record_time',
    ]
    with output_file.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_arguments():
    parser = ArgumentParser(description='Salīdzina prototipa prognozes ar Ground Truth datiem.')
    parser.add_argument('--ground-truth', type=Path, default=DEFAULT_GROUND_TRUTH)
    parser.add_argument('--predictions', type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()

# Eksperimenta rezultātu novērtēšana, izmantojot saglabātās prognozes un etalondatus
def main():
    args = parse_arguments()
    if not args.ground_truth.exists():
        raise FileNotFoundError(f'Nav atrasts Ground Truth fails: {args.ground_truth}')
    if not args.predictions.exists():
        raise FileNotFoundError(f'Nav atrasts prognožu fails: {args.predictions}')
    args.output.mkdir(parents=True, exist_ok=True)
    ground_truth = read_ground_truth(args.ground_truth)
    predictions = read_predictions(args.predictions)
    rows, missing_predictions, extra_predictions = evaluate(ground_truth, predictions)
    details_file = args.output / 'evaluation_details.csv'
    summary_file = args.output / 'evaluation_summary.txt'
    save_details(rows, details_file)
    summary = build_summary(rows, missing_predictions, extra_predictions)
    summary_file.write_text(summary, encoding='utf-8')
    print(summary)
    print()
    print(f'Detalizētie rezultāti: {details_file}')
    print(f'Kopsavilkums: {summary_file}')


if __name__ == '__main__':
    main()