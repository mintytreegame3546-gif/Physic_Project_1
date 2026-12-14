"""Build the B1 defense presentation from the saved results and figures."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
OUTPUT = ROOT / "presentation" / "B1_presentation.pptx"

NAVY = RGBColor(16, 42, 67)
TEAL = RGBColor(15, 118, 110)
ORANGE = RGBColor(217, 119, 6)
LIGHT = RGBColor(241, 245, 249)
GRAY = RGBColor(71, 85, 105)
WHITE = RGBColor(255, 255, 255)


def read_json(name: str):
    path = RESULTS / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def add_textbox(slide, text, left, top, width, height, *, size=18, color=GRAY, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    run = paragraph.add_run()
    run.text = text
    run.font.name = "Calibri"
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    return box


def add_bullets(slide, items, left, top, width, height, *, size=18, color=GRAY, spacing=8):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = 0
    frame.margin_right = 0
    frame.margin_top = 0
    frame.margin_bottom = 0
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(spacing)
        paragraph.line_spacing = 1.05
        level = 0
        if isinstance(item, tuple):
            text, level = item
        else:
            text = item
        if level == 0:
            text = "•  " + text
            font_size = size
        else:
            text = "   –  " + text
            font_size = size - 3
        run = paragraph.add_run()
        run.text = text
        run.font.name = "Calibri"
        run.font.size = Pt(font_size)
        run.font.color.rgb = color
    return box


def add_fit_picture(slide, filename, *, left, top, max_width, max_height, center_x=None):
    path = FIGURES / filename
    if not path.exists():
        return None
    with Image.open(path) as image:
        width_px, height_px = image.size
    scale = min(max_width / width_px, max_height / height_px)
    width = width_px * scale
    height = height_px * scale
    if center_x is not None:
        left = center_x - width / 2
    return slide.shapes.add_picture(
        str(path), Inches(left), Inches(top), Inches(width), Inches(height)
    )


def add_slide(prs, title: str, subtitle: str | None = None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.18))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    add_textbox(
        slide,
        title,
        0.55,
        0.32,
        12.2,
        0.6,
        size=28,
        color=NAVY,
        bold=True,
    )
    if subtitle:
        add_textbox(
            slide,
            subtitle,
            0.57,
            0.92,
            12.2,
            0.35,
            size=14,
            color=TEAL,
        )
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.28), Inches(12.2), Inches(0.025)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = LIGHT
    line.line.fill.background()
    return slide


def add_footer(slide, number: int) -> None:
    add_textbox(
        slide,
        "B1  ·  поиск трещины в балке по собственным частотам",
        0.55,
        7.13,
        8.0,
        0.25,
        size=9,
        color=GRAY,
    )
    add_textbox(
        slide,
        str(number),
        12.35,
        7.13,
        0.35,
        0.25,
        size=10,
        color=NAVY,
        align=PP_ALIGN.RIGHT,
    )


def main() -> None:
    validation = read_json("validation.json")
    evaluation = read_json("evaluation.json")
    mdn_study = read_json("mdn_study.json")
    physics = read_json("physics_analysis.json")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1. Title
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    background = slide.background.fill
    background.solid()
    background.fore_color.rgb = NAVY
    accent = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.0), Inches(1.2), Inches(0.22), Inches(4.8)
    )
    accent.fill.solid()
    accent.fill.fore_color.rgb = ORANGE
    accent.line.fill.background()
    add_textbox(
        slide,
        "УНИВЕРСИТЕТ ИТМО  ·  ФИЗИЧЕСКИЙ ПРОЕКТ B1",
        0.9,
        1.15,
        11.0,
        0.45,
        size=16,
        color=WHITE,
        bold=True,
    )
    add_textbox(
        slide,
        "Поиск трещины в балке\nпо собственным частотам",
        0.9,
        1.75,
        11.6,
        1.85,
        size=40,
        color=WHITE,
        bold=True,
    )
    add_textbox(
        slide,
        "Численные методы и машинное обучение",
        0.92,
        3.65,
        10.0,
        0.5,
        size=22,
        color=RGBColor(148, 163, 184),
    )
    add_textbox(
        slide,
        "Автор: ____________________     Группа: ____________",
        0.92,
        5.05,
        9.0,
        0.4,
        size=16,
        color=WHITE,
    )
    add_textbox(
        slide,
        "Декабрь 2026",
        0.92,
        6.55,
        4.0,
        0.3,
        size=12,
        color=RGBColor(148, 163, 184),
    )

    # 2. Problem and model
    slide = add_slide(prs, "Постановка задачи и физическая модель", "Локальная потеря жёсткости сдвигает собственные частоты")
    add_bullets(
        slide,
        [
            "Неразрушающий контроль: по K измеренным сдвигам частот найти положение x₁ и относительное снижение жёсткости d.",
            "Балка Эйлера — Бернулли с гауссовым дефектом:",
            ("(EI(x) W″)″ = ω² ρA W", 1),
            ("EI(x) = EI₀ [1 − d exp(−(x−x₁)²/(2σ²))]", 1),
            "Шарнирно опёртая: W = W″ = 0 на обоих концах (симметричный случай).",
            "Консольная: W = W′ = 0 в заделке; W″ = W‴ = 0 на свободном конце.",
            "d — относительное снижение жёсткости, а не геометрическая глубина трещины.",
            "Ключевая трудность: для шарнирно опёртой балки x₁ и L − x₁ дают одинаковый спектр.",
        ],
        0.65,
        1.55,
        7.4,
        5.4,
        size=18,
        spacing=7,
    )
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.4), Inches(1.65), Inches(4.15), Inches(4.7)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT
    card.line.color.rgb = RGBColor(203, 213, 225)
    add_textbox(
        slide,
        "Модель измерений",
        8.7,
        1.95,
        3.5,
        0.35,
        size=18,
        color=TEAL,
        bold=True,
    )
    add_textbox(
        slide,
        "Вход:  Δₙ = (ωₙ − ωₙ⁰) / ωₙ⁰\n\n"
        "K ≤ 10\nσ = 0.02 L\nd ∈ [0.1, 0.6]\nx₁ ∈ [0.05 L, 0.95 L]\nшум: 0 – 0.5 %",
        8.7,
        2.45,
        3.5,
        3.5,
        size=17,
        color=GRAY,
    )
    add_footer(slide, 2)

    # 3. Numerical method
    slide = add_slide(prs, "Численная модель и алгоритмы", "Что реализовано в проекте")
    add_bullets(
        slide,
        [
            "Консервативная энергия конечных разностей: K = (h/h⁴) Bᵀ diag(EI) B, M диагональна.",
            "Симметричная пятидиагональная матрица жёсткости; трапециевидные веса на концах.",
            "Шарнирно опёртая: внутренние прогибы; консольная: зеркальная фиктивная точка W₋₁ = W₁ для W′(0)=0.",
            "Собственный симметричный решатель: тридиагонализация Хаусхолдера + неявный QL/QR со сдвигами Уилкинсона.",
            "Собственное LU-разложение с выбором ведущего элемента и обратная итерация для первых мод.",
            "Теория возмущений первого порядка через интегралы кривизны по формуле Симпсона.",
            "Библиотечный решатель используется для большой выборки только после проверки на 50 балках.",
        ],
        0.65,
        1.65,
        6.3,
        5.0,
        size=17,
        spacing=8,
    )
    add_fit_picture(
        slide,
        "spectrum_convergence.png",
        left=7.1,
        top=1.75,
        max_width=5.7,
        max_height=4.6,
        center_x=9.95,
    )
    add_textbox(
        slide,
        "Сходимость второго порядка к\nаналитическим частотам",
        7.5,
        6.45,
        5.0,
        0.45,
        size=13,
        color=GRAY,
        align=PP_ALIGN.CENTER,
    )
    add_footer(slide, 3)

    # 4. Verification
    slide = add_slide(prs, "Проверка модели", "Независимые проверки перед обучением нейросетей")
    if validation:
        max_errors = []
        local_errors = []
        for support in ("simply_supported", "cantilever"):
            entry = validation["supports"][support]
            max_errors.append(entry["convergence"]["max_relative_error_by_grid"][-1])
            local_errors.append(
                entry["local_vs_library_50_beams"]["max_relative_frequency_difference"]
            )
        add_bullets(
            slide,
            [
                "Однородный спектр: сходимость второго порядка к ωₙ=(nπ)² и cosh(βL)cos(βL)=−1.",
                f"Относительная ошибка на самой мелкой сетке: {max(max_errors):.1e} (оба типа опирания).",
                f"Локальный QR/QL + LU с обратной итерацией против библиотеки на 50 балках: максимальное относительное различие {max(local_errors):.1e}.",
                "Сборка матриц проверена по плотной форме оператора кривизны; K симметрична и положительно определена.",
                "Формула возмущений проверена по полной модели при d ≤ 0.05; ошибка масштабируется как O(d²).",
            ],
            0.65,
            1.55,
            5.7,
            4.6,
            size=17,
            spacing=10,
        )
    add_fit_picture(
        slide,
        "perturbation_validation.png",
        left=6.45,
        top=1.65,
        max_width=6.35,
        max_height=4.6,
        center_x=9.6,
    )
    add_textbox(
        slide,
        "Полная конечно-разностная модель и теория возмущений первого порядка",
        6.9,
        6.45,
        5.5,
        0.4,
        size=12,
        color=GRAY,
        align=PP_ALIGN.CENTER,
    )
    add_footer(slide, 4)

    # 5. Data and symmetry
    slide = add_slide(prs, "Данные и зеркальная неоднозначность", "По 15 000 независимо сгенерированных балок каждого типа")
    add_bullets(
        slide,
        [
            "Обучающая / валидационная / тестовая выборки: 70 / 15 / 15 % по независимым балкам.",
            "Шум добавляется независимо к измеренным частотам.",
            "У каждой моды есть узлы кривизны, где частота почти не реагирует на трещину.",
            "Для шарнирно опёртой балки x₁ и L − x₁ точно неразличимы.",
            "MSE-регрессор усредняет зеркальную пару и предсказывает середину балки.",
            "Вероятностная модель должна представлять обе моды.",
        ],
        0.65,
        1.55,
        5.1,
        4.8,
        size=17,
        spacing=10,
    )
    add_fit_picture(
        slide,
        "sensitivity_simply_supported.png",
        left=5.75,
        top=1.55,
        max_width=7.05,
        max_height=4.9,
        center_x=9.3,
    )
    add_textbox(
        slide,
        "Сдвиг первого порядка от x₁: симметрия и узлы мод",
        5.95,
        6.35,
        6.8,
        0.4,
        size=12,
        color=GRAY,
        align=PP_ALIGN.CENTER,
    )
    add_footer(slide, 5)

    # 6. Inverse methods
    slide = add_slide(prs, "Методы обращения", "Классические базовые методы и две нейросети")
    add_bullets(
        slide,
        [
            "kNN в стандартизованном пространстве сдвигов частот; k выбирается по валидации.",
            "Гаусс — Ньютон по теории возмущений: аналитический якобиан, несколько стартов.",
            "Гаусс — Ньютон по полной численной модели: конечно-разностный якобиан.",
            "MLP: 10 → 64 → 64 → 2, ReLU, потеря MSE, Adam.",
            "MDN: 10 → 64 → 5C, C=2 гауссовы компоненты, потеря NLL.",
            "Входы и цели стандартизуются; 3 запуска; ранняя остановка по валидации.",
            "Метрики: ошибка положения с учётом симметрии, ошибка жёсткости, NLL, покрытие 90%-х интервалов.",
        ],
        0.65,
        1.65,
        6.0,
        5.1,
        size=17,
        spacing=9,
    )
    add_textbox(
        slide,
        "Зачем смесь?",
        7.15,
        1.75,
        4.7,
        0.45,
        size=21,
        color=TEAL,
        bold=True,
    )
    add_textbox(
        slide,
        "p(x₁, d | Δ) бимодально для симметричной балки:\n\n"
        "MLP с MSE → условное среднее около x₁ = L/2\n\n"
        "MDN → два пика около x₁ и L − x₁, с обучаемыми весами и ковариациями",
        7.15,
        2.3,
        5.4,
        2.8,
        size=18,
        color=GRAY,
    )
    add_footer(slide, 6)

    # 7. Main results
    slide = add_slide(prs, "Результаты: точность методов обращения", "Отложенная выборка; полный GN на подвыборке из 300 балок")
    add_bullets(
        slide,
        [
            "Шарнирно опёртая: ошибка x (сим.) у MDN ≈ 0.022 против ≈ 0.21 у MLP.",
            "Консольная: обе модели локализуют хорошо, ошибка x ≈ 0.03–0.04; зеркальной неоднозначности нет.",
            "Ошибка d у обеих нейросетей: ≈ 0.014–0.015.",
            "GN по теории возмущений точен при малых трещинах и смещён при глубоких.",
            "Полный GN с несколькими стартами уменьшает смещение, но намного медленнее и чувствителен к локальным минимумам.",
            "kNN очень точен при малом шуме; при 0.5% его абсолютная ошибка по x сопоставима с MDN.",
            "MDN дополнительно даёт распределение, покрытие и обе зеркальные ветви.",
        ],
        0.65,
        1.55,
        6.0,
        4.5,
        size=16,
        spacing=8,
    )
    add_fit_picture(
        slide,
        "method_comparison.png",
        left=6.45,
        top=1.55,
        max_width=6.4,
        max_height=4.9,
        center_x=9.65,
    )
    add_textbox(
        slide,
        "Одни и те же разбиение, наблюдения и шум",
        7.0,
        6.35,
        5.3,
        0.4,
        size=12,
        color=GRAY,
        align=PP_ALIGN.CENTER,
    )
    add_footer(slide, 7)

    # 8. MLP vs MDN
    slide = add_slide(prs, "Разрешение зеркальной неоднозначности", "Предсказания на тестовой выборке шарнирно опёртой балки")
    add_fit_picture(
        slide,
        "mlp_mdn_predictions.png",
        left=0.45,
        top=1.5,
        max_width=8.0,
        max_height=5.0,
        center_x=4.45,
    )
    add_bullets(
        slide,
        [
            "MLP (MSE): предсказания стягиваются к середине.",
            "MDN: две ветви следуют за x₁ и L − x₁.",
            "MDN не устраняет неоднозначность, а честно её представляет.",
            "Ошибку положения нужно оценивать с учётом отражения.",
        ],
        8.5,
        1.7,
        4.2,
        4.5,
        size=18,
        spacing=10,
    )
    add_footer(slide, 8)

    # 9. Noise + reconstruction
    slide = add_slide(prs, "Устойчивость к шуму и восстановление профиля", "Больший шум увеличивает неопределённость, но не разрушает физическую картину")
    add_fit_picture(
        slide,
        "noise_study_simply_supported.png",
        left=0.55,
        top=1.65,
        max_width=6.0,
        max_height=3.1,
        center_x=3.55,
    )
    add_fit_picture(
        slide,
        "stiffness_reconstruction_noise.png",
        left=6.55,
        top=1.65,
        max_width=6.2,
        max_height=3.1,
        center_x=9.65,
    )
    add_textbox(
        slide,
        "kNN теряет точность быстрее в относительных величинах, но при 0.5% его абсолютная ошибка по x сопоставима с MDN; преимущество MDN — распределение и обе зеркальные моды.",
        0.75,
        4.7,
        5.8,
        1.1,
        size=13,
        color=GRAY,
    )
    add_textbox(
        slide,
        "Консольная балка (x₁=0.30, d=0.35): медианный восстановленный профиль EI и точечные оценки при шуме 0–0.5%.",
        6.55,
        5.0,
        6.2,
        0.8,
        size=14,
        color=GRAY,
    )
    add_footer(slide, 9)

    # 10. MDN study and mismatch
    slide = add_slide(prs, "Оптимизация MDN и несоответствие модели", "Устойчивость обучения, размер смеси и проверки вне обучаемого семейства дефектов")
    add_fit_picture(
        slide,
        "mdn_study.png",
        left=0.45,
        top=1.4,
        max_width=6.55,
        max_height=4.9,
        center_x=3.7,
    )
    add_fit_picture(
        slide,
        "model_mismatch.png",
        left=7.05,
        top=1.55,
        max_width=5.85,
        max_height=3.9,
        center_x=9.95,
    )
    add_textbox(
        slide,
        "Adam/AdamW с постоянной скоростью обучения наиболее надёжны; C=2 захватывает оба зеркальных пика, C=4 ещё снижает NLL, но дробит моды.",
        0.75,
        6.15,
        6.1,
        0.8,
        size=13,
        color=GRAY,
    )
    add_textbox(
        slide,
        "Тестовые формы вне σ=0.02L ухудшают все обученные модели; физическую модель тоже нужно проверять на несоответствие формы.",
        7.0,
        5.5,
        5.85,
        1.2,
        size=13,
        color=GRAY,
    )
    add_footer(slide, 10)

    # 11. Physics blind zones
    slide = add_slide(prs, "Физика: где трещина становится невидимой", "Узлы кривизны мод и зона у свободного конца")
    add_fit_picture(
        slide,
        "sensitivity_cantilever.png",
        left=6.35,
        top=1.55,
        max_width=6.4,
        max_height=4.3,
        center_x=9.55,
    )
    if physics:
        rows = []
        for d in ("0.1", "0.2", "0.4", "0.6"):
            zone = physics["supports"]["cantilever"]["free_end_blind_zone"][d]
            rows.append(f"d={d}: {zone['length_from_free_end']:.4f} L")
        add_bullets(
            slide,
            [
                "Шарнирно опёртая: у моды n узлы кривизны при x/L = k/n.",
                "Объединение мод убирает общие узлы; при шуме 0.2% в худшем случае d=0.1 нужно 5 мод для моста и 8 для консоли.",
                "Консольная: все кривизны обращаются в нуль на свободном конце.",
                "Длина слепой зоны при шуме 0.2%:",
                *rows,
            ],
            0.65,
            1.55,
            5.45,
            4.8,
            size=16,
            spacing=8,
        )
    add_textbox(
        slide,
        "Подавление кривизны у свободного конца создаёт реальную зависящую от шума слепую зону.",
        6.8,
        6.0,
        5.5,
        0.5,
        size=12,
        color=GRAY,
        align=PP_ALIGN.CENTER,
    )
    add_footer(slide, 11)

    # 12. Conclusions
    slide = add_slide(prs, "Выводы", "Чему учат модель и эксперименты")
    add_bullets(
        slide,
        [
            "Консервативная пятидиагональная конечно-разностная модель проверена сходимостью второго порядка и локальным решателем.",
            "Теория возмущений точна при малых повреждениях; полный Гаусс — Ньютон с несколькими стартами уменьшает смещение, но чувствителен к локальным минимумам.",
            "Зеркальная неоднозначность принципиальна; двухкомпонентная MDN представляет оба решения, а MSE-MLP стягивается к середине.",
            "Консольная балка: обе нейросети хорошо работают вдали от свободного конца; точность ограничена шумом.",
            "Adam/AdamW с постоянной скоростью обучения — самые устойчивые настройки MDN; двух компонент физически достаточно.",
            "Слепые зоны: узлы мод у моста и область у свободного конца длиной 0.007–0.037 L при шуме 0.2% у консольной балки.",
            "Весь конвейер модульный и воспроизводится по README.",
        ],
        0.65,
        1.55,
        12.0,
        5.1,
        size=18,
        spacing=10,
    )
    add_footer(slide, 12)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT)
    print(f"saved {OUTPUT}")


if __name__ == "__main__":
    main()
