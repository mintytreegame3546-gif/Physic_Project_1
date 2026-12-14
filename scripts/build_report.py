"""Сборка отчёта B1 в формате Word по сохранённым результатам экспериментов."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
OUTPUT = ROOT / "report" / "B1_report.docx"


def read_json(name: str):
    path = RESULTS / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{value:.{digits}f}"
    return str(value)


def sci(value: float) -> str:
    if value is None:
        return "—"
    return f"{value:.2e}"


def mean_std(values: list[float], digits: int = 4) -> str:
    array = np.asarray(values, dtype=float)
    return f"{array.mean():.{digits}f} ± {array.std(ddof=0):.{digits}f}"


def x_metric(support: str, record: dict) -> float:
    """Symmetry-aware error for the bridge, ordinary error for the cantilever."""

    if support == "simply_supported":
        return record["mae_x_symmetry"]
    return record["mae_x"]


def shade_cell(cell, fill: str) -> None:
    properties = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    properties.append(shading)


def add_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    *,
    font_size: float = 8.2,
    spacer: bool = True,
):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = str(header)
        shade_cell(cell, "DCE6F1")
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = str(value)
    for row in table.rows:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(1)
                paragraph.paragraph_format.space_before = Pt(1)
                for run in paragraph.runs:
                    run.font.size = Pt(font_size)
    for cell in table.rows[0].cells:
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.bold = True
    if spacer:
        doc.add_paragraph()
    return table


def add_caption(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text)
    run.italic = True
    run.font.size = Pt(8.5)


def add_figure(doc: Document, filename: str, caption: str, width: float = 6.2) -> None:
    path = FIGURES / filename
    if not path.exists():
        return
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_caption(doc, caption)


def add_equation(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text)
    run.font.name = "Cambria Math"
    run.font.size = Pt(10.5)


def bullet(doc: Document, text: str) -> None:
    doc.add_paragraph(text, style="List Bullet")


def main() -> None:
    validation = read_json("validation.json")
    training = read_json("model_training.json")
    evaluation = read_json("evaluation.json")
    mdn_study = read_json("mdn_study.json")
    noise = read_json("noise_study.json")
    mismatch = read_json("mismatch_study.json")
    physics = read_json("physics_analysis.json")
    error_depth = read_json("error_vs_depth.json")
    reconstruction = read_json("stiffness_reconstruction.json")
    cost = read_json("cost_benchmark.json")

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(5)

    # Титульный лист
    for _ in range(4):
        doc.add_paragraph()
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("УНИВЕРСИТЕТ ИТМО")
    run.bold = True
    run.font.size = Pt(14)
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("Проект по вычислительной механике")
    run.font.size = Pt(14)
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("Поиск трещины в балке\nпо собственным частотам")
    run.bold = True
    run.font.size = Pt(24)
    doc.add_paragraph()
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("Численные методы и машинное обучение")
    run.font.size = Pt(16)
    for _ in range(4):
        doc.add_paragraph()
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run("Автор: ______________________    Группа: ______________")
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run("Декабрь 2026")
    doc.add_page_break()

    doc.add_heading("Аннотация", level=1)
    doc.add_paragraph(
        "В работе рассматривается обратная задача строительной динамики: локальное "
        "снижение изгибной жёсткости изменяет собственные частоты балки, а по "
        "первым десяти относительным сдвигам частот восстанавливаются положение "
        "трещины x₁ и параметр снижения жёсткости d. Для шарнирно опёртой и "
        "консольной балок построена консервативная конечно-разностная модель "
        "оператора Эйлера — Бернулли. Однородный спектр сходится к аналитическим "
        "значениям со вторым порядком, собственный QR/QL-решатель проверен "
        "обратным степенным методом и библиотечным решателем, а формула теории "
        "возмущений первого порядка — полной моделью при малых повреждениях."
    )
    if evaluation:
        doc.add_paragraph(
            "Использованы синтетические выборки по 15 000 независимо "
            "сгенерированных балок каждого типа опирания. Классические методы "
            "(k ближайших соседей, метод Гаусса — Ньютона по теории возмущений и "
            "по полной конечно-разностной модели) сравнены с MLP, обученным по MSE, "
            "и сетью смеси гауссиан (MDN). Смесевая модель разрешает зеркальную "
            "неоднозначность шарнирно опёртой балки, тогда как MSE-сеть стягивает "
            "предсказания к середине. Для консольной балки обе нейросети точно "
            "локализуют повреждение. Исследования оптимизаторов, числа компонент, "
            "шума и несоответствия модели дополняют работу."
        )

    # 1
    doc.add_heading("1. Постановка задачи и физическая модель", level=1)
    doc.add_paragraph(
        "Неразрушающий контроль позволяет оценивать состояние конструкции по "
        "изменению собственных частот. Повреждение моделируется локальной потерей "
        "изгибной жёсткости балки Эйлера — Бернулли длины L:"
    )
    add_equation(doc, "(EI(x) W″)″ = ω² ρA W")
    add_equation(doc, "EI(x) = EI₀ [1 − d exp(−(x − x₁)² / (2σ²))]")
    doc.add_paragraph(
        "Здесь d — относительное снижение жёсткости, x₁ — центр дефекта, σ — "
        "фиксированная ширина дефекта. Важно, что d не является геометрической "
        "глубиной трещины; для перехода к ней нужна отдельная модель механики "
        "разрушения. Рассматриваются два условия закрепления:"
    )
    bullet(doc, "Шарнирно опёртая балка: W = W″ = 0 на обоих концах (симметричный случай).")
    bullet(doc, "Консольная балка: W = W′ = 0 при x = 0, W″ = W‴ = 0 при x = L.")
    doc.add_paragraph(
        "Измеряемый вектор — первые K относительных сдвигов частот "
        "Δₙ = (ωₙ − ωₙ⁰)/ωₙ⁰, n = 1,…,K, с шумом. Диапазоны параметров: K ≤ 10, "
        "σ = 0.02L, d ∈ [0.1, 0.6], x₁ ∈ [0.05L, 0.95L], шум 0–0.5%. Балка "
        "обезразмерена: L = 1, EI₀ = 1, ρA = 1; все формулы переносятся на "
        "физические единицы масштабированием."
    )
    doc.add_paragraph(
        "У шарнирно опёртой балки есть принципиальная зеркальная неоднозначность: "
        "трещины в точках x₁ и L − x₁ дают одинаковый спектр. Точечная регрессия с "
        "MSE поэтому стягивается к середине балки. Смесевое распределение — "
        "естественное описание многомодального апостериорного распределения. "
        "Кроме того, у каждой моды есть узлы кривизны, где частота почти не "
        "реагирует на трещину; эти слепые зоны количественно исследуются в "
        "разделе 10."
    )

    # 2
    doc.add_heading("2. Численная модель и алгоритмы", level=1)
    doc.add_heading("2.1 Консервативная схема конечных разностей", level=2)
    doc.add_paragraph(
        "Дискретная энергия строится по узловым кривизнам κ = B W. Для шарнирно "
        "опёртой балки неизвестны внутренние прогибы W₁,…,W_{N−1}, а B — "
        "безразмерная трёхточечная матрица второй разности. Матрица жёсткости "
        "имеет вид"
    )
    add_equation(doc, "K = (h/h⁴) Bᵀ diag(EI) B,   M = h ρA I,")
    doc.add_paragraph(
        "она симметрична и пятидиагональна. На концах существенны трапециевидные "
        "веса. Для консольной балки условие W′(0)=0 реализуется зеркальной "
        "фиктивной точкой W₋₁ = W₁; естественные условия на свободном конце "
        "следуют из вариационной постановки. Узловая кривизна на заделке получает "
        "вес 1/2, а узловая масса свободного конца — вес 1/2. Получается "
        "симметричная обобщённая задача на собственные значения K x = ω² M x."
    )
    doc.add_heading("2.2 Собственный спектральный решатель и линейная алгебра", level=2)
    doc.add_paragraph(
        "Симметричная матрица приводится к трёхдиагональному виду отражениями "
        "Хаусхолдера. Собственные значения находятся неявной QL/QR-итерацией со "
        "сдвигами Уилкинсона, реализованной в beamcrack/linalg.py вместе с "
        "собственным LU-разложением с выбором ведущего элемента. Первые моды "
        "уточняются обратным степенным методом с локальным LU-решателем. Этот "
        "путь используется для проверочных балок; для больших выборок "
        "библиотечный решатель применяется только после обязательной проверки "
        "локального решателя."
    )
    doc.add_heading("2.3 Модель теории возмущений первого порядка", level=2)
    doc.add_paragraph("При малых d теория возмущений для квадратичной формы даёт")
    add_equation(doc, "Δₙ/ωₙ⁰ ≈ −(d/2) ∫ φ(x) (Wₙ″)² dx / ∫ (Wₙ″)² dx,")
    doc.add_paragraph(
        "где φ(x) = exp[−(x − x₁)²/(2σ²)]. Интегралы кривизны вычисляются по "
        "составной формуле Симпсона на равномерной сетке. Модель используется и "
        "как быстрое прямое отображение, и как первый классический метод "
        "обращения. Её ошибка первого порядка растёт как O(d²), что заметно для "
        "глубоких повреждений."
    )

    # 3
    doc.add_heading("3. Проверка модели", level=1)
    if validation:
        rows = []
        for support in ("simply_supported", "cantilever"):
            entry = validation["supports"][support]
            conv = entry["convergence"]
            rows.append(
                [
                    "шарнирно опёртая" if support == "simply_supported" else "консольная",
                    sci(conv["max_relative_error_by_grid"][-1]),
                    fmt(min(conv["observed_order_min_all_modes"]), 2),
                    sci(entry["local_vs_library_50_beams"]["max_relative_frequency_difference"]),
                    sci(entry["perturbation_d_le_0.05"]["max_abs_shift_difference"]),
                ]
            )
        doc.add_paragraph(
            "Однородная балка сравнивалась с ωₙ = (nπ)² для шарнирно опёртого "
            "случая и с корнями cosh(βL)cos(βL) = −1 для консольной. На самой "
            "мелкой сетке максимальная относительная ошибка частот ниже 2×10⁻⁴ "
            "для обоих типов опирания, а наблюдаемый порядок сходимости близок к "
            "двум. Локальный LU/QR-решатель с обратной итерацией совпадает с "
            "библиотечным лучше 10⁻⁷ по относительной частоте на всех 50 "
            "проверочных балках каждого типа (медианное различие порядка 10⁻¹¹)."
        )
        add_table(
            doc,
            [
                "Балка",
                "ошибка на мелкой сетке",
                "мин. порядок",
                "локальный ↔ библиотечный",
                "теория возмущений d≤0.05",
            ],
            rows,
        )
    add_figure(
        doc,
        "spectrum_convergence.png",
        "Рисунок 1. Сходимость второго порядка дискретного однородного спектра к аналитическим частотам.",
    )
    add_figure(
        doc,
        "perturbation_validation.png",
        "Рисунок 2. Теория возмущений первого порядка в сравнении с полной конечно-разностной моделью при малых повреждениях.",
    )
    doc.add_paragraph(
        "При d ≤ 0.05 максимальное абсолютное различие сдвигов имеет порядок "
        "10⁻⁴; при уменьшении d в два раза различие падает примерно в четыре "
        "раза, что соответствует ожидаемой квадратичной погрешности теории "
        "возмущений первого порядка. Сборка матриц также проверена сравнением с "
        "плотной формой оператора кривизны; все собранные матрицы K симметричны и "
        "положительно определены на проверенных сетках."
    )

    # 4
    doc.add_heading("4. Синтетические данные и шум измерений", level=1)
    doc.add_paragraph(
        "Генератор выбирает x₁ равномерно на [0.05, 0.95], d равномерно на "
        "[0.1, 0.6], а уровень шума — равномерно на [0, 0.005]. Для каждой "
        "независимой балки решается полная конечно-разностная задача на первые "
        "десять частот. Шум добавляется к каждой измеренной частоте независимо:"
    )
    add_equation(doc, "ωₙᵐᵉᵃˢ = ωₙ(1 + εₙ),   εₙ ~ N(0, ν²),   Δₙᵐᵉᵃˢ = ωₙᵐᵉᵃˢ/ωₙ⁰ − 1.")
    doc.add_paragraph(
        "Чистые и зашумлённые сдвиги сохраняются вместе. Каждая строка — одна "
        "балка; разбиение на обучающую/валидационную/тестовую выборки (70/15/15%) случайно на уровне "
        "балок, поэтому одна балка не попадает в две выборки. В двух архивах по "
        "15 000 балок. Для шарнирно опёртой балки зеркальная пара даёт одинаковые "
        "сдвиги, поэтому случайное разбиение не утечка: оба зеркальных положения "
        "остаются возможными для каждой балки."
    )

    # 5
    doc.add_heading("5. Методы обращения", level=1)
    doc.add_heading("5.1 Классические базовые методы", level=2)
    doc.add_paragraph(
        "Регрессор k ближайших соседей ищет в стандартизованном пространстве "
        "сдвигов частот. Число k выбирается по валидационной выборке из "
        "{1, 3, 5, 10, 20, 40}. Метод Гаусса — Ньютона по теории возмущений "
        "подбирает (x₁, d) демпфированным шагом Левенберга — Марквардта с "
        "ограничениями-рамками, стартуя из нескольких точек сетки 5 × 2. Метод "
        "Гаусса — Ньютона по полной модели использует ту же процедуру, но точную "
        "конечно-разностную прямую модель и конечно-разностный якобиан. В основном "
        "сравнении полная модель стартует из четырёх точек: решения по теории "
        "возмущений и трёх фиксированных точек (x₁, d) = (0.25, 0.35), "
        "(0.50, 0.35), (0.75, 0.35), что уменьшает риск локальных минимумов. "
        "Оба классических метода видят одни и те же "
        "наблюдения и ограничения. Полный метод дорогой, поэтому он оценивается "
        "на первых 300 тестовых баллах каждого типа."
    )
    doc.add_heading("5.2 Нейросетевые модели", level=2)
    doc.add_paragraph(
        "На вход подаются десять измеренных сдвигов частот, стандартизованные по "
        "среднему и стандартному отклонению обучающей выборки; цели (x₁, d) также "
        "стандартизуются. Архитектура многослойного перцептрона (MLP): 10 → 64 → 64 → 2, активация ReLU, "
        "функция потерь MSE. Архитектура MDN: 10 → 64 → (5C), скрытый слой ReLU и "
        "C = 2 компоненты. Выход содержит логиты смеси, средние двух компонент и "
        "логарифмы стандартных отклонений. Сеть обучается по отрицательному "
        "логарифмическому правдоподобию смеси гауссиан; логарифмы стандартных "
        "отклонений ограничены диапазоном [−5, 2] для численной устойчивости."
    )
    doc.add_paragraph(
        "Обе сети используют Adam (скорость обучения 10⁻³), размер батча 256, "
        "раннюю остановку по валидационной выборке и три независимых запуска. "
        "Эксперименты с оптимизаторами и числом компонент описаны отдельно. "
        "Классические методы и сети используют одно разбиение и одни и те же "
        "зашумлённые наблюдения."
    )
    doc.add_heading("5.3 Метрики", level=2)
    doc.add_paragraph(
        "Для шарнирно опёртой балки ошибка положения вычисляется с учётом "
        "симметрии: min(|x̂ − x₁|, |x̂ − (L − x₁)|); для консольной балки "
        "используется обычная ошибка |x̂ − x₁|. Ошибка жёсткости — |d̂ − d|. "
        "Точечное предсказание MDN — среднее компоненты с наибольшим весом. "
        "Вероятностное качество измеряется средним отрицательным "
        "логарифмическим правдоподобием в физических единицах и эмпирическим "
        "покрытием маргинальных 90%-х доверительных интервалов для x₁ и d."
    )
    if training:
        rows = []
        for support in ("simply_supported", "cantilever"):
            for model_name, label in (("mlp", "MLP"), ("mdn", "MDN")):
                records = training[support][model_name]
                rows.append(
                    [
                        "шарнирно опёртая" if support == "simply_supported" else "консольная",
                        label,
                        mean_std([x_metric(support, item) for item in records]),
                        mean_std([item["mae_d"] for item in records]),
                        mean_std([item["test_nll"] for item in records])
                        if "test_nll" in records[0]
                        else "—",
                    ]
                )
        add_table(
            doc,
            ["Балка", "модель", "ошибка x", "ошибка d", "NLL на тесте"],
            rows,
            spacer=False,
        )
        add_caption(
            doc,
            "Таблица 1. Изменчивость по трём запускам (среднее ± стандартное отклонение).",
        )

    # 6
    doc.add_page_break()
    doc.add_heading("6. Основные результаты", level=1)
    if evaluation:
        for support in ("simply_supported", "cantilever"):
            entry = evaluation[support]
            rows = []
            for key, label in (
                ("knn", "kNN"),
                ("gauss_newton_perturbation", "GN теор."),
                ("gauss_newton_full", "GN полн."),
                ("mlp", "MLP"),
                ("mdn", "MDN"),
            ):
                metrics = entry.get(key)
                if not metrics:
                    continue
                rows.append(
                    [
                        label,
                        fmt(x_metric(support, metrics)),
                        fmt(metrics.get("mae_d")),
                        fmt(metrics.get("nll")),
                        fmt(metrics.get("coverage_x_90")),
                        fmt(metrics.get("coverage_d_90")),
                        fmt(metrics.get("seconds_per_prediction"), 5),
                    ]
                )
            doc.add_heading(
                "6.1 Шарнирно опёртая балка"
                if support == "simply_supported"
                else "6.2 Консольная балка",
                level=2,
            )
            add_table(
                doc,
                [
                    "метод",
                    "ошибка x (сим.)" if support == "simply_supported" else "ошибка x",
                    "ошибка d",
                    "NLL",
                    "покрытие x",
                    "покрытие d",
                    "время [с]",
                ],
                rows,
            )
            doc.add_paragraph(
                "Для MLP и MDN приведён запуск с лучшим валидационным результатом; "
                "разброс по трём запускам дан в таблице 1. Строка GN полн. "
                "использует подвыборку из 300 балок."
            )
            if support == "simply_supported":
                doc.add_paragraph(
                    "MLP стягивает предсказанное положение к середине шарнирно "
                    "опёртой балки, так как два зеркальных решения дают одинаковый "
                    "вход. Его ошибка с учётом симметрии поэтому значительно "
                    "больше, чем у смесевой сети. MDN представляет оба зеркальных "
                    "положения отдельными компонентами; на графике предсказаний ниже "
                    "видны две ветви."
                )
            else:
                doc.add_paragraph(
                    "У консольной балки нет зеркальной симметрии, поэтому обе "
                    "нейросети точно локализуют повреждение. Остаточные ошибки "
                    "определяются шумом измерений и меньшей чувствительностью "
                    "кривизны у свободного конца."
                )
        add_figure(
            doc,
            "method_comparison.png",
            "Рисунок 3. Точность методов обращения на отложенной выборке. Ошибка x: с учётом симметрии для шарнирно опёртой балки, обычная для консольной.",
        )
        add_figure(
            doc,
            "method_cost_coverage.png",
            "Рисунок 4. Время предсказания и покрытие доверительных интервалов MDN. Ошибка x: с учётом симметрии для шарнирно опёртой балки, обычная для консольной.",
        )
        add_figure(
            doc,
            "mlp_mdn_predictions.png",
            "Рисунок 5. Предсказания MLP и MDN для шарнирно опёртой балки: MLP стягивается к середине, MDN следует обеим зеркальным ветвям.",
        )
    if error_depth:
        add_figure(
            doc,
            "error_vs_depth.png",
            "Рисунок 6. Ошибка положения и среднее смещение d в зависимости от истинного снижения жёсткости. Ошибка x: с учётом симметрии для шарнирно опёртой балки, обычная для консольной.",
        )
        doc.add_paragraph(
            "Метод Гаусса — Ньютона по теории возмущений точен при малых "
            "повреждениях, но с ростом d появляется систематическое смещение "
            "жёсткости; полная модель Гаусса — Ньютона убирает большую часть этого "
            "смещения. В основном сравнении полный метод запускается из четырёх "
            "начальных точек: решения по теории возмущений и трёх точек сетки. "
            "Он сходится обычно за 5–10 итераций, и увеличение лимита до 300 "
            "итераций не меняет результат; остаточная чувствительность связана с "
            "локальными минимумами, а не с недостаточным числом итераций. Это "
            "ожидаемое ограничение приближения первого порядка по кривизне и "
            "выбранной стратегии многократного старта."
        )
        if evaluation:
            doc.add_paragraph(
                "После четырёх стартов средняя абсолютная ошибка d у полной модели "
                f"составляет {evaluation['simply_supported']['gauss_newton_full']['mae_d']:.4f} "
                "для шарнирно опёртой и "
                f"{evaluation['cantilever']['gauss_newton_full']['mae_d']:.4f} "
                "для консольной балки — существенно меньше, чем у приближённой "
                f"модели ({evaluation['simply_supported']['gauss_newton_perturbation']['mae_d']:.4f} "
                f"и {evaluation['cantilever']['gauss_newton_perturbation']['mae_d']:.4f}) "
                "и близко к уровню нейросетевых моделей."
            )
    if cost and evaluation and training:
        doc.add_heading("6.3 Вычислительная стоимость", level=2)
        generation = sum(
            cost[support]["estimated_seconds_for_15000_beams"]
            for support in ("simply_supported", "cantilever")
        )
        forward = np.mean(
            [cost[support]["seconds_per_forward_solve"] for support in ("simply_supported", "cantilever")]
        )
        mlp_times = [
            item["train_seconds"]
            for support in ("simply_supported", "cantilever")
            for item in training[support]["mlp"]
        ]
        mdn_times = [
            item["train_seconds"]
            for support in ("simply_supported", "cantilever")
            for item in training[support]["mdn"]
        ]
        full_times = [
            evaluation[support]["gauss_newton_full"]["seconds_per_prediction"]
            for support in ("simply_supported", "cantilever")
        ]
        doc.add_paragraph(
            f"Все времена измерены на одной машине; генерация данных выполнялась "
            f"однопоточными циклами NumPy. На 1000 балок требуется около "
            f"{cost['simply_supported']['seconds_per_1000_generated_beams']:.1f} с, "
            f"поэтому две выборки по 15 000 балок генерировались примерно "
            f"{generation:.0f} с. Одно полное прямое решение задачи на собственные "
            f"значения стоит около {forward * 1000:.1f} мс. Обучение одного запуска "
            f"занимает от {min(mlp_times):.1f} до {max(mlp_times):.1f} с для MLP и от "
            f"{min(mdn_times):.1f} до {max(mdn_times):.1f} с для MDN. Обученные сети "
            f"предсказывают одну балку примерно за одну микросекунду, kNN — около "
            f"0.1 мс, метод Гаусса — Ньютона по теории возмущений — около 17 мс, а "
            f"по полной модели (четыре старта) — около "
            f"{min(full_times):.2f}–{max(full_times):.2f} с на балку. Стоимость одного "
            f"прямого решения также объясняет, почему полный метод обращения "
            f"намного медленнее обученных моделей."
        )

    # 7
    doc.add_heading("7. Устойчивость к шуму и ошибка модели", level=1)
    if noise:
        for support in ("simply_supported", "cantilever"):
            support_records = noise[support]["methods"]
            rows = []
            method_labels = {
                "knn": "kNN",
                "mlp": "MLP",
                "mdn": "MDN",
                "gauss_newton_perturbation": "GN теор.",
            }
            for method in ("knn", "mlp", "mdn", "gauss_newton_perturbation"):
                records = support_records[method]
                index = 3 if len(records) > 3 else len(records) - 1
                x_label = (
                    "ошибка x (сим.)"
                    if support == "simply_supported"
                    else "ошибка x"
                )
                rows.append(
                    [
                        method_labels[method],
                        fmt(x_metric(support, records[0])),
                        fmt(x_metric(support, records[index])),
                        fmt(x_metric(support, records[-1])),
                        fmt(records[-1].get("mae_d")),
                    ]
                )
            doc.add_heading(
                "Шарнирно опёртая балка"
                if support == "simply_supported"
                else "Консольная балка",
                level=2,
            )
            add_table(
                doc,
                ["метод", f"{x_label} 0%", f"{x_label} 0.2%", f"{x_label} 0.5%", "ошибка d 0.5%"],
                rows,
            )
        add_figure(doc, "noise_study_simply_supported.png", "Рисунок 7. Устойчивость к шуму для шарнирно опёртой балки.")
        add_figure(doc, "noise_study_cantilever.png", "Рисунок 8. Устойчивость к шуму для консольной балки.")
        doc.add_paragraph(
            "Метод ближайших соседей очень точен при малом шуме. При шуме 0.5% "
            "его ошибка положения растёт примерно на порядок, а ошибка жёсткости — "
            "примерно в четыре раза, однако абсолютная ошибка по x остаётся "
            "сопоставимой с MDN (около 0.033 против 0.037 для шарнирно опёртой "
            "балки), а по d MDN здесь лучше (0.027 против 0.034). Таким образом, "
            "kNN проигрывает не столько в абсолютной точности при большом шуме, "
            "сколько в отсутствии вероятностной модели: MDN даёт распределение, "
            "покрытие и обе зеркальные ветви. MLP не разрешает зеркальную "
            "неоднозначность и поэтому проигрывает MDN по положению на "
            "симметричной балке."
        )
    if mismatch:
        conditions = list(next(iter(mismatch.values())).keys())
        rows = []
        condition_labels = {
            "gaussian_0.01": "гаусс, σ=0.01L",
            "gaussian_0.04": "гаусс, σ=0.04L",
            "rectangle_0.04": "прямоугольник, 0.04L",
        }
        for condition in conditions:
            for method in ("knn", "mlp", "mdn"):
                rows.append(
                    [
                        condition_labels.get(condition, condition),
                        method.upper(),
                        fmt(
                            mismatch["simply_supported"][condition][method][
                                "mae_x_symmetry"
                            ],
                            3,
                        ),
                        fmt(
                            mismatch["cantilever"][condition][method]["mae_x"],
                            3,
                        ),
                        mean_std(
                            [
                                mismatch[support][condition][method]["mae_d"]
                                for support in ("simply_supported", "cantilever")
                            ],
                            3,
                        ),
                    ]
                )
        doc.add_paragraph(
            "Второй эксперимент с машинным обучением меняет физическую форму "
            "дефекта: проверяются гауссовы ширины 0.01L и 0.04L, а также "
            "прямоугольная выемка шириной 0.04L. Модели обучались только на "
            "σ = 0.02L. Это измеряет несоответствие модели, а не случайный шум "
            "наблюдений."
        )
        add_table(
            doc,
            [
                "тестовый дефект",
                "модель",
                "ошибка x, шарн. (сим.)",
                "ошибка x, конс. (обыч.)",
                "ошибка d (среднее)",
            ],
            rows,
        )
        add_figure(
            doc,
            "model_mismatch.png",
            "Рисунок 9. Деградация при изменении формы или ширины дефекта. Для шарнирно опёртой балки используется ошибка x с учётом симметрии, для консольной — обычная; показано среднее по двум типам.",
        )
        doc.add_paragraph(
            "Все обученные модели деградируют, когда тестовый дефект выходит за "
            "пределы обучаемого семейства. Доминирует несоответствие ширины "
            "гауссова дефекта: узкий дефект даёт наибольшую ошибку положения, а "
            "широкий — наибольшее смещение жёсткости, поскольку различается "
            "интегральная потеря жёсткости. Прямоугольная выемка сопоставимой "
            "ширины ближе к обучающему гауссову дефекту, чем варианты с другой "
            "шириной. У физической модели Гаусса — Ньютона другой механизм "
            "отказа: при неверной форме она вынуждена компенсировать это "
            "эффективной парой (x₁, d). Поэтому проверки несоответствия модели "
            "отделены от обычной точности на отложенной выборке."
        )

    # 8
    doc.add_heading("8. Оптимизация MDN и размер смеси", level=1)
    if mdn_study:
        rows = []
        optimizer_labels = {
            "adam": "Adam",
            "adamw": "AdamW",
            "sgd_momentum": "SGD с моментом",
        }
        schedule_labels = {"constant": "постоянная", "step": "ступенчатая"}
        for support in ("simply_supported", "cantilever"):
            for optimizer, schedule, lr in sorted(
                {
                    (item["optimizer"], item["schedule"], item["lr"])
                    for item in mdn_study[support]["optimizers"]
                }
            ):
                records = [
                    item
                    for item in mdn_study[support]["optimizers"]
                    if item["optimizer"] == optimizer
                    and item["schedule"] == schedule
                    and item["lr"] == lr
                ]
                rows.append(
                    [
                        "Шарнирно опёртая" if support == "simply_supported" else "Консольная",
                        f"{optimizer_labels.get(optimizer, optimizer)} / "
                        f"{schedule_labels.get(schedule, schedule)}",
                        mean_std([item["nll"] for item in records], 3),
                    ]
                )
        add_table(
            doc,
            ["балка", "оптимизатор / расписание", "NLL на тесте"],
            rows,
            font_size=7.6,
        )
        add_caption(doc, "Таблица 2. Сравнение оптимизаторов по трём запускам.")
        doc.add_paragraph(
            "AdamW и Adam с постоянной скоростью обучения дали лучший и наиболее "
            "стабильный NLL. SGD с моментом оказался заметно хуже и менее "
            "устойчив; затухание скорости обучения в этом бюджете не помогло, "
            "поскольку оптимум ранней остановки достигался раньше, чем спад "
            "становился полезным. Коллапса компонент у лучших моделей не "
            "наблюдалось: обе компоненты сохраняли веса около 0.5."
        )
        doc.add_page_break()
        add_caption(
            doc,
            "Таблица 3. Эксперимент с числом компонент по трём запускам. "
            "Ошибка x: с учётом симметрии для шарнирно опёртой балки, обычная для консольной.",
        )
        rows = []
        for support in ("simply_supported", "cantilever"):
            for components in (1, 2, 4):
                records = [
                    item
                    for item in mdn_study[support]["components"]
                    if item["n_components"] == components
                ]
                rows.append(
                    [
                        "шарнирно опёртая" if support == "simply_supported" else "консольная",
                        str(components),
                        mean_std([item["nll"] for item in records], 3),
                        mean_std([x_metric(support, item) for item in records], 3),
                        mean_std([item["effective_components"] for item in records], 2),
                    ]
                )
        add_table(
            doc,
            ["балка", "компоненты", "NLL на тесте", "ошибка x", "эффективных компонент"],
            rows,
        )
        add_figure(doc, "mdn_study.png", "Рисунок 10. Исследование оптимизаторов и размера смеси MDN.")
        doc.add_paragraph(
            "Одной гауссовой компоненты недостаточно для шарнирно опёртой балки: "
            "её NLL существенно хуже, а ошибка положения близка к ошибке точечного "
            "регрессора. Двух компонент достаточно для представления зеркальной "
            "пары, и оба веса остаются около 0.5. Четыре компоненты ещё улучшают "
            "NLL, но дробят условное распределение на дополнительные моды, а не "
            "добавляют новое физическое решение; поэтому для интерпретируемой "
            "итоговой модели оставлены две компоненты. Для консольной балки одной "
            "компоненты уже достаточно, а дополнительные компоненты всё ещё улучшают "
            "правдоподобие."
        )

    # 9
    doc.add_heading("9. Восстановление профиля жёсткости", level=1)
    if reconstruction:
        doc.add_paragraph(
            "Для фиксированной консольной балки x₁/L = 0.30 и d = 0.35 MDN "
            "применялась к повторным зашумлённым измерениям при шуме от 0 до 0.5%. "
            "Медианный восстановленный профиль EI остаётся близким к истинному, "
            "а разброс точечных оценок растёт с шумом."
        )
        add_figure(
            doc,
            "stiffness_reconstruction_noise.png",
            "Рисунок 11. Медианные восстановленные профили жёсткости и точечные оценки при разном шуме.",
        )
        rows = [
            [
                f"{item['noise'] * 100:.2f}%",
                fmt(item["median_x"], 4),
                fmt(item["median_d"], 4),
                fmt(item["std_x"], 4),
                fmt(item["std_d"], 4),
            ]
            for item in reconstruction["levels"]
        ]
        add_table(doc, ["шум", "медиана x₁", "медиана d", "std x₁", "std d"], rows)

    # 10
    doc.add_heading("10. Физическое обсуждение: чувствительность и слепые зоны", level=1)
    add_figure(
        doc,
        "modes_simply_supported.png",
        "Рисунок 12. Первые четыре формы и кривизны шарнирно опёртой балки; отмечено положение трещины.",
    )
    add_figure(
        doc,
        "modes_cantilever.png",
        "Рисунок 13. Первые четыре формы и кривизны консольной балки; отмечено положение трещины.",
    )
    add_figure(
        doc,
        "sensitivity_simply_supported.png",
        "Рисунок 14. Чувствительность сдвига частот к положению трещины, шарнирно опёртая балка (d = 0.2).",
    )
    add_figure(
        doc,
        "sensitivity_cantilever.png",
        "Рисунок 15. Чувствительность сдвига частот к положению трещины, консольная балка (d = 0.2).",
    )
    if physics:
        doc.add_paragraph(
            "У шарнирно опёртой балки кривизна моды n пропорциональна sin(nπx/L), "
            "поэтому узлы кривизны расположены в x/L = k/n. Трещина около такого "
            "узла почти не меняет соответствующую частоту. У разных мод узлы "
            "находятся в разных местах, поэтому объединение мод устраняет полную "
            "слепоту; при конечном пороге шума отклик всё же может оказаться ниже "
            "уровня шума."
        )
        doc.add_paragraph(
            "У консольной балки все кривизны обращаются в нуль на свободном конце "
            "(там W″ и W‴ равны нулю), поэтому область у свободного конца — "
            "настоящая зона низкой чувствительности для всех мод. В "
            "таблице 4 приведена длина области у свободного конца, где все первые "
            "десять сдвигов остаются ниже порога 0.2% для типичных уровней "
            "повреждения."
        )
        rows = []
        for d in ("0.1", "0.2", "0.4", "0.6"):
            zone = physics["supports"]["cantilever"]["free_end_blind_zone"][d]
            rows.append([d, fmt(zone["start_x"], 4), fmt(zone["length_from_free_end"], 4)])
        add_table(doc, ["d", "начало зоны при x/L", "длина зоны"], rows)
        add_caption(
            doc,
            "Таблица 4. Слепая зона у свободного конца консольной балки при шуме 0.2%, первые десять мод.",
        )
        doc.add_paragraph(
            "Худший случай в диапазоне данных — d = 0.1: здесь первые десять мод "
            "оставляют область x/L ≳ 0.963 слепой при шуме 0.2%. Увеличение "
            "потери жёсткости уменьшает эту зону. Среднее число сдвигов выше "
            "того же порога приведено в таблице 5."
        )
        rows = []
        for support in ("simply_supported", "cantilever"):
            for d in ("0.1", "0.2", "0.4", "0.6"):
                value = physics["supports"][support]["average_useful_modes_by_d"][d]
                rows.append(
                    [
                        "шарнирно опёртая" if support == "simply_supported" else "консольная",
                        d,
                        fmt(value["mean_useful_modes"], 2),
                        fmt(value["median_useful_modes"], 1),
                        str(value["min_useful_modes"]),
                    ]
                )
        add_table(
            doc,
            ["балка", "d", "среднее число полезных мод", "медиана", "минимум"],
            rows,
        )
        add_caption(
            doc,
            "Таблица 5. Число полезных сдвигов частот выше уровня шума 0.2%, первые десять мод.",
        )
        doc.add_paragraph(
            "Чтобы полностью убрать слепые зоны в x₁/L ∈ [0.05, 0.95] при шуме "
            "0.2%, в худшем случае d = 0.1 требуется пять мод для шарнирно "
            "опёртой балки и восемь для консольной. При d = 0.2 соответствующие "
            "числа равны трём и шести. Это даёт практический ответ на вопрос, "
            "сколько частот нужно: одной частоты всегда недостаточно, тогда как "
            "умеренного числа низших мод уже хватает для всего допустимого "
            "диапазона положения трещины, кроме узкой зоны у свободного конца "
            "консольной балки."
        )

    # 11
    doc.add_heading("11. Выводы", level=1)
    bullet(
        doc,
        "Для обоих типов опирания построена консервативная симметричная "
        "пятидиагональная модель. Однородные спектры сходятся к точным значениям "
        "Эйлера — Бернулли со вторым порядком, а локальный решатель QR/QL + LU с "
        "обратной итерацией совпадает с библиотечным.",
    )
    bullet(
        doc,
        "Теория возмущений первого порядка воспроизводит сдвиги полной модели при "
        "малых повреждениях, но при глубоких трещинах даёт ошибку O(d²). Полный "
        "метод Гаусса — Ньютона с несколькими стартами уменьшает это смещение, но "
        "чувствителен к локальным минимумам.",
    )
    bullet(
        doc,
        "Зеркальная неоднозначность шарнирно опёртой балки — принципиальная "
        "неидентифицируемость, а не шум. MLP с MSE стягивается к середине; "
        "двухкомпонентная MDN представляет оба зеркальных положения и выдаёт обе "
        "моды условного распределения.",
    )
    bullet(
        doc,
        "На консольной балке обе нейросети точны вдали от свободного конца. У "
        "свободного конца все кривизны мод малы, что создаёт зависящую от шума "
        "слепую зону, длина которой уменьшается с ростом повреждения.",
    )
    bullet(
        doc,
        "С ростом шума kNN теряет точность быстрее в относительных величинах, но "
        "при 0.5% его абсолютная ошибка по x сопоставима с MDN; по d MDN "
        "оказалась точнее. Преимущество MDN — вероятностная модель, покрытие "
        "доверительных интервалов и представление обеих зеркальных мод. "
        "Adam/AdamW — наиболее надёжные оптимизаторы в рассмотренной постановке, "
        "а двух компонент достаточно и физически интерпретируемо для "
        "симметричного случая.",
    )

    doc.add_heading("Воспроизводимость", level=1)
    doc.add_paragraph("Репозиторий имеет модульную структуру:")
    for item in (
        "beamcrack/beam.py — конечно-разностная модель и граничные условия;",
        "beamcrack/linalg.py — локальные QR/QL, LU и обратная итерация;",
        "beamcrack/perturbation.py — модель возмущений и квадратура Симпсона;",
        "beamcrack/dataset.py — генерация синтетических данных и разбиения;",
        "beamcrack/classical.py — kNN и метод Гаусса — Ньютона;",
        "beamcrack/mlp.py и beamcrack/mdn.py — нейросети на чистом NumPy;",
        "beamcrack/metrics.py и beamcrack/visualise.py — метрики и графики;",
        "scripts/ — проверки, генерация, эксперименты и сборка отчёта.",
    ):
        bullet(doc, item)
    doc.add_paragraph(
        "Точные команды приведены в README.md. Все константы передаются через "
        "BeamConfig; синтетические данные, веса моделей, JSON-файлы экспериментов "
        "и графики воспроизводятся сценариями."
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
