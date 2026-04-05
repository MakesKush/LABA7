from __future__ import annotations

import argparse
import csv
import json
import math
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEFAULT_FONT_PATH = "/usr/share/fonts/truetype/noto/NotoSansUgaritic-Regular.ttf"
# Полный угаритский алфавит из диапазона Unicode U+10380..U+1039D (30 символов)
UGIRITIC_ALPHABET = "".join(chr(codepoint) for codepoint in range(0x10380, 0x1039E))


@dataclass(frozen=True)
class SymbolFeatures:
    """Нормализованные признаки символа.

    Признаки:
    - масса
    - координаты центра тяжести (x, y)
    - осевые моменты инерции Ix, Iy, I45, I135
    """

    mass: float
    x_center: float
    y_center: float
    i_x: float
    i_y: float
    i_45: float
    i_135: float

    def as_array(self) -> np.ndarray:
        return np.array(
            [
                self.mass,
                self.x_center,
                self.y_center,
                self.i_x,
                self.i_y,
                self.i_45,
                self.i_135,
            ],
            dtype=float,
        )


@dataclass(frozen=True)
class SegmentedSymbol:
    """Символ, выделенный из строки.

    Координаты задаются в системе исходного изображения.
    image.shape == (height, width)
    """

    x1: int
    y1: int
    x2: int
    y2: int
    image: np.ndarray


@dataclass(frozen=True)
class TemplateSymbol:
    """Эталонный символ алфавита."""

    char: str
    codepoint: str
    name: str
    image: np.ndarray
    features: SymbolFeatures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ЛР7. Классификация угаритских символов по нормализованным признакам"
    )
    parser.add_argument(
        "--font-path",
        default=DEFAULT_FONT_PATH,
        help="Путь к шрифту Noto Sans Ugaritic",
    )
    parser.add_argument(
        "--base-font-size",
        type=int,
        default=64,
        help="Размер шрифта для эталонных символов и исходной строки",
    )
    parser.add_argument(
        "--experiment-font-size",
        type=int,
        default=56,
        help="Размер шрифта для эксперимента с другой кеглью",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=200,
        help="Порог бинаризации",
    )
    parser.add_argument(
        "--merge-gap",
        type=int,
        default=8,
        help="Максимальный горизонтальный зазор для склейки частей одного символа",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Каталог для результатов",
    )
    return parser.parse_args()


def render_text(text: str, font_path: str, font_size: int, margin: int = 20) -> Image.Image:
    """Рендерит строку шрифтом в градациях серого."""
    font = ImageFont.truetype(font_path, font_size)
    bbox = font.getbbox(text)
    width = bbox[2] - bbox[0] + 2 * margin
    height = bbox[3] - bbox[1] + 2 * margin

    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)
    draw.text((margin - bbox[0], margin - bbox[1]), text, fill=0, font=font)
    return image


def to_binary(image: Image.Image, threshold: int) -> np.ndarray:
    """Преобразует полутоновое изображение в бинарное: объект=1, фон=0."""
    gray = np.array(image, dtype=np.uint8)
    return (gray < threshold).astype(np.uint8)


def segment_symbols(binary: np.ndarray, merge_gap: int = 8, min_width: int = 2) -> list[SegmentedSymbol]:
    """Сегментирует строку на символы по вертикальному профилю.

    Для угаритских символов некоторые части могут быть разделены узкими пустыми зазорами,
    поэтому соседние фрагменты с зазором < merge_gap объединяются.
    """
    column_profile = binary.sum(axis=0)

    raw_segments: list[tuple[int, int]] = []
    start: int | None = None
    for column_index, value in enumerate(column_profile):
        if value > 0 and start is None:
            start = column_index
        elif value == 0 and start is not None:
            raw_segments.append((start, column_index))
            start = None
    if start is not None:
        raw_segments.append((start, binary.shape[1]))

    if not raw_segments:
        return []

    merged_segments: list[tuple[int, int]] = []
    current_start, current_end = raw_segments[0]
    for next_start, next_end in raw_segments[1:]:
        if next_start - current_end < merge_gap:
            current_end = next_end
        else:
            merged_segments.append((current_start, current_end))
            current_start, current_end = next_start, next_end
    merged_segments.append((current_start, current_end))

    result: list[SegmentedSymbol] = []
    for x1, x2 in merged_segments:
        if x2 - x1 < min_width:
            continue
        cropped = binary[:, x1:x2]
        non_zero_rows = np.where(cropped.sum(axis=1) > 0)[0]
        if len(non_zero_rows) == 0:
            continue
        y1 = int(non_zero_rows[0])
        y2 = int(non_zero_rows[-1] + 1)
        result.append(
            SegmentedSymbol(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                image=cropped[y1:y2, :],
            )
        )
    return result


def calculate_features(binary_symbol: np.ndarray) -> SymbolFeatures:
    """Вычисляет признаки символа.

    binary_symbol.shape == (height, width)
    Символ считается черным объектом на белом фоне, поэтому объектные пиксели равны 1.
    Все признаки дополнительно приведены к безразмерному виду, чтобы уменьшить
    зависимость от размера изображения.
    """
    height, width = binary_symbol.shape
    ys, xs = np.where(binary_symbol > 0)

    if len(xs) == 0:
        return SymbolFeatures(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    area = float(len(xs))
    total_pixels = float(height * width)
    x_mean = float(xs.mean())
    y_mean = float(ys.mean())

    x_shift = xs - x_mean
    y_shift = ys - y_mean

    mass = area / total_pixels
    x_center = x_mean / max(width - 1, 1)
    y_center = y_mean / max(height - 1, 1)

    i_x = float((y_shift**2).sum() / (area * max(height - 1, 1) ** 2))
    i_y = float((x_shift**2).sum() / (area * max(width - 1, 1) ** 2))

    diagonal_scale = max((height - 1) ** 2 + (width - 1) ** 2, 1)
    i_45 = float((0.5 * ((y_shift - x_shift) ** 2).sum()) / (area * diagonal_scale))
    i_135 = float((0.5 * ((y_shift + x_shift) ** 2).sum()) / (area * diagonal_scale))

    return SymbolFeatures(mass, x_center, y_center, i_x, i_y, i_45, i_135)


def min_max_normalize(values: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    """Min-max нормализация с защитой от деления на ноль."""
    denominators = np.where(maxs - mins == 0, 1.0, maxs - mins)
    return (values - mins) / denominators


def similarity_from_distance(distance: float) -> float:
    """Преобразует расстояние в меру близости.

    По условию задания нулевому расстоянию соответствует единичная близость,
    поэтому используется формула s = 1 / (1 + d).
    """
    return 1.0 / (1.0 + distance)


def unicode_name(char: str) -> str:
    return unicodedata.name(char, "UNKNOWN")


def codepoint(char: str) -> str:
    return f"U+{ord(char):04X}"


def build_templates(
    alphabet: str,
    font_path: str,
    font_size: int,
    threshold: int,
    merge_gap: int,
) -> tuple[list[TemplateSymbol], np.ndarray, np.ndarray]:
    """Готовит эталонные изображения и диапазоны для нормализации признаков."""
    templates: list[TemplateSymbol] = []
    feature_rows: list[np.ndarray] = []

    for char in alphabet:
        rendered = render_text(char, font_path=font_path, font_size=font_size)
        binary = to_binary(rendered, threshold)
        segments = segment_symbols(binary, merge_gap=merge_gap)
        if not segments:
            raise RuntimeError(f"Не удалось сегментировать эталонный символ {char!r}")
        # Для отдельного символа должен быть один сегмент. На всякий случай берем самый широкий.
        segment = max(segments, key=lambda item: item.x2 - item.x1)
        features = calculate_features(segment.image)
        templates.append(
            TemplateSymbol(
                char=char,
                codepoint=codepoint(char),
                name=unicode_name(char),
                image=segment.image,
                features=features,
            )
        )
        feature_rows.append(features.as_array())

    feature_matrix = np.vstack(feature_rows)
    mins = feature_matrix.min(axis=0)
    maxs = feature_matrix.max(axis=0)
    return templates, mins, maxs


def classify_symbol(
    symbol_image: np.ndarray,
    templates: list[TemplateSymbol],
    mins: np.ndarray,
    maxs: np.ndarray,
) -> list[tuple[str, float]]:
    """Считает меры близости символа ко всем эталонам и сортирует гипотезы."""
    symbol_features = calculate_features(symbol_image).as_array()
    normalized_symbol = min_max_normalize(symbol_features, mins, maxs)

    hypotheses: list[tuple[str, float]] = []
    for template in templates:
        normalized_template = min_max_normalize(template.features.as_array(), mins, maxs)
        distance = float(np.linalg.norm(normalized_symbol - normalized_template))
        similarity = similarity_from_distance(distance)
        hypotheses.append((template.char, similarity))

    hypotheses.sort(key=lambda pair: pair[1], reverse=True)
    return hypotheses


def recognize_line(
    line_text: str,
    font_path: str,
    font_size: int,
    threshold: int,
    merge_gap: int,
    templates: list[TemplateSymbol],
    mins: np.ndarray,
    maxs: np.ndarray,
) -> tuple[Image.Image, np.ndarray, list[SegmentedSymbol], list[list[tuple[str, float]]], str]:
    """Рендерит строку, сегментирует ее и распознает каждый символ."""
    rendered = render_text(line_text, font_path=font_path, font_size=font_size)
    binary = to_binary(rendered, threshold)
    segments = segment_symbols(binary, merge_gap=merge_gap)

    hypotheses_by_symbol: list[list[tuple[str, float]]] = []
    for segment in segments:
        hypotheses_by_symbol.append(classify_symbol(segment.image, templates, mins, maxs))

    best_string = "".join(hypotheses[0][0] for hypotheses in hypotheses_by_symbol)
    return rendered, binary, segments, hypotheses_by_symbol, best_string


def draw_bounding_boxes(image: Image.Image, segments: Iterable[SegmentedSymbol]) -> Image.Image:
    """Рисует прямоугольники вокруг найденных символов."""
    rgb = image.convert("RGB")
    draw = ImageDraw.Draw(rgb)
    for segment in segments:
        draw.rectangle((segment.x1, segment.y1, segment.x2 - 1, segment.y2 - 1), outline=(255, 0, 0), width=2)
    return rgb


def binary_to_image(binary: np.ndarray) -> Image.Image:
    """Преобразует бинарную матрицу в PNG: объект черный, фон белый."""
    return Image.fromarray((255 - binary * 255).astype(np.uint8), mode="L")


def save_templates(templates: list[TemplateSymbol], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for template in templates:
        image = binary_to_image(template.image)
        filename = f"{template.codepoint.lower().replace('+', '_')}.png"
        image.save(directory / filename)


def save_segmented_symbols(segments: list[SegmentedSymbol], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for index, segment in enumerate(segments, start=1):
        image = binary_to_image(segment.image)
        image.save(directory / f"symbol_{index:02d}.png")


def save_hypotheses(hypotheses_by_symbol: list[list[tuple[str, float]]], file_path: Path) -> None:
    with file_path.open("w", encoding="utf-8") as file:
        for index, hypotheses in enumerate(hypotheses_by_symbol, start=1):
            formatted = ", ".join(f"({repr(char)}, {score:.4f})" for char, score in hypotheses)
            file.write(f"{index}: [{formatted}]\n")


def save_template_features(templates: list[TemplateSymbol], file_path: Path) -> None:
    with file_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "char",
                "codepoint",
                "unicode_name",
                "mass",
                "x_center",
                "y_center",
                "i_x",
                "i_y",
                "i_45",
                "i_135",
            ]
        )
        for template in templates:
            writer.writerow(
                [
                    template.char,
                    template.codepoint,
                    template.name,
                    f"{template.features.mass:.8f}",
                    f"{template.features.x_center:.8f}",
                    f"{template.features.y_center:.8f}",
                    f"{template.features.i_x:.8f}",
                    f"{template.features.i_y:.8f}",
                    f"{template.features.i_45:.8f}",
                    f"{template.features.i_135:.8f}",
                ]
            )


def compare_strings(predicted: str, expected: str) -> tuple[int, float, list[int]]:
    """Возвращает число ошибок, точность и позиции ошибок."""
    errors: list[int] = []
    for index, (predicted_char, expected_char) in enumerate(zip(predicted, expected), start=1):
        if predicted_char != expected_char:
            errors.append(index)

    length_difference = abs(len(predicted) - len(expected))
    if length_difference:
        start_index = min(len(predicted), len(expected)) + 1
        errors.extend(range(start_index, start_index + length_difference))

    max_length = max(len(predicted), len(expected), 1)
    error_count = len(errors)
    accuracy = (max_length - error_count) / max_length * 100.0
    return error_count, accuracy, errors


def dump_summary_json(file_path: Path, payload: dict) -> None:
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()

    output_dir = Path(args.output_dir)
    templates_dir = output_dir / "templates"
    base_segments_dir = output_dir / "base_segments"
    experiment_segments_dir = output_dir / "experiment_segments"
    output_dir.mkdir(parents=True, exist_ok=True)

    line_ground_truth = UGIRITIC_ALPHABET
    rendered_text = " ".join(line_ground_truth)

    templates, mins, maxs = build_templates(
        alphabet=UGIRITIC_ALPHABET,
        font_path=args.font_path,
        font_size=args.base_font_size,
        threshold=args.threshold,
        merge_gap=args.merge_gap,
    )

    save_templates(templates, templates_dir)
    save_template_features(templates, output_dir / "template_features.csv")

    base_rendered, base_binary, base_segments, base_hypotheses, base_best = recognize_line(
        line_text=rendered_text,
        font_path=args.font_path,
        font_size=args.base_font_size,
        threshold=args.threshold,
        merge_gap=args.merge_gap,
        templates=templates,
        mins=mins,
        maxs=maxs,
    )

    experiment_rendered, experiment_binary, experiment_segments, experiment_hypotheses, experiment_best = recognize_line(
        line_text=rendered_text,
        font_path=args.font_path,
        font_size=args.experiment_font_size,
        threshold=args.threshold,
        merge_gap=args.merge_gap,
        templates=templates,
        mins=mins,
        maxs=maxs,
    )

    save_hypotheses(base_hypotheses, output_dir / "hypotheses_base.txt")
    save_hypotheses(experiment_hypotheses, output_dir / "hypotheses_experiment.txt")
    save_segmented_symbols(base_segments, base_segments_dir)
    save_segmented_symbols(experiment_segments, experiment_segments_dir)

    base_rendered.save(output_dir / "base_line.png")
    binary_to_image(base_binary).save(output_dir / "base_line_binary.png")
    draw_bounding_boxes(base_rendered, base_segments).save(output_dir / "base_line_boxes.png")

    experiment_rendered.save(output_dir / "experiment_line.png")
    binary_to_image(experiment_binary).save(output_dir / "experiment_line_binary.png")
    draw_bounding_boxes(experiment_rendered, experiment_segments).save(output_dir / "experiment_line_boxes.png")

    base_errors, base_accuracy, base_error_positions = compare_strings(base_best, line_ground_truth)
    experiment_errors, experiment_accuracy, experiment_error_positions = compare_strings(
        experiment_best, line_ground_truth
    )

    (output_dir / "best_string_base.txt").write_text(base_best, encoding="utf-8")
    (output_dir / "best_string_experiment.txt").write_text(experiment_best, encoding="utf-8")

    summary_text = (
        f"ЛР7. Классификация угаритских символов\n"
        f"Эталонный размер шрифта: {args.base_font_size} pt\n"
        f"Экспериментальный размер шрифта: {args.experiment_font_size} pt\n\n"
        f"Исходная строка:\n{line_ground_truth}\n\n"
        f"Распознавание исходной строки:\n"
        f"  Лучшие гипотезы: {base_best}\n"
        f"  Ошибок: {base_errors}\n"
        f"  Доля верно распознанных символов: {base_accuracy:.2f}%\n"
        f"  Ошибочные позиции: {base_error_positions}\n\n"
        f"Эксперимент с другим размером шрифта:\n"
        f"  Лучшие гипотезы: {experiment_best}\n"
        f"  Ошибок: {experiment_errors}\n"
        f"  Доля верно распознанных символов: {experiment_accuracy:.2f}%\n"
        f"  Ошибочные позиции: {experiment_error_positions}\n"
    )
    (output_dir / "summary.txt").write_text(summary_text, encoding="utf-8")

    summary_payload = {
        "alphabet": line_ground_truth,
        "base_font_size": args.base_font_size,
        "experiment_font_size": args.experiment_font_size,
        "base": {
            "best_string": base_best,
            "errors": base_errors,
            "accuracy_percent": round(base_accuracy, 2),
            "error_positions": base_error_positions,
        },
        "experiment": {
            "best_string": experiment_best,
            "errors": experiment_errors,
            "accuracy_percent": round(experiment_accuracy, 2),
            "error_positions": experiment_error_positions,
        },
    }
    dump_summary_json(output_dir / "summary.json", summary_payload)

    print(summary_text)


if __name__ == "__main__":
    main()
