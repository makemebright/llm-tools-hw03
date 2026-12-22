"""Диаграмма разностей на контроле. Запуск из корня проекта без сторонних библиотек."""

from html import escape
from pathlib import Path

from common import load
from metrics import paired
from report import PAIRS

# Подписи описывают переход от первого варианта в паре ко второму.
LABELS = {
    ("plain16", "lora16"): "Обучение на отказах",
    ("zero", "three"): "Три примера в промпте",
    ("half", "full"): "196 → 391 шаг",
    ("lora16", "qlora16"): "Квантизация NF4",
    ("lora8", "alpha16"): "Ранг 8 → 16 при α = 16",
    ("lora16", "example16"): "Потери по ответам",
    ("lora8", "lora16"): "Ранг 8 → 16 при α/r = 2",
    ("attn16", "lora16"): "Добавление MLP",
    ("alpha16", "lora16"): "α от 16 до 32 при r = 16",
}


def draw(results):
    rows = []
    for _, a, b in PAIRS:
        diff = paired(results[a]["audit"], results[b]["audit"])
        rows.append((LABELS[a, b], diff))
    rows.sort(key=lambda r: -r[1]["delta"])
    ink, muted, accent = "#172F46", "#425D71", "#007267"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="586" viewBox="0 0 1000 586" role="img">',
        "<title>Разница точностей и 95%-е интервалы для девяти пар на 100 контрольных запросах</title>",
        '<rect width="1000" height="586" fill="#ffffff"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def text(x, y, value, size=17, color=ink, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">{escape(str(value))}</text>'
        )

    def axis(p):
        return 429 + p * 13

    def sign(v):
        return "0" if not round(v, 6) else f"{v:+.0f}".replace("-", "−")

    text(25, 40, "Изменение точности на 100 контрольных запросах", 26, ink, 700)
    text(
        25,
        71,
        "Точка показывает разницу в процентных пунктах. Отрезок — 95%-й парный бутстрэп-интервал.",
        17,
        muted,
    )
    text(25, 119, "Изменение", 16, muted, 700)
    text(973, 119, "Разница [95%]", 16, muted, 700, "end")
    for x in range(-5, 26, 5):
        xp = axis(x)
        text(xp, 119, sign(x), 16, muted, 700 if x == 0 else 400, "middle")
        stroke = "#70889a" if x == 0 else "#E1E9EB"
        svg.append(
            f'<path d="M{xp} 132 V538" stroke="{stroke}" stroke-width="{2 if x == 0 else 1}"/>'
        )
    for i, (label, d) in enumerate(rows):
        v, lo, hi = [round(x * 100, 6) for x in (d["delta"], *d["ci"])]
        y = 155 + 45 * i
        color = accent if lo > 0 or hi < 0 else "#386187"
        bold = 700 if lo > 0 or hi < 0 else 400
        text(25, y + 6, label, 18, accent if bold == 700 else ink, bold)
        svg.append(
            f'<path d="M{axis(lo)} {y} H{axis(hi)}" stroke="{color}" stroke-width="4" stroke-linecap="round"/>'
        )
        svg.append(
            f'<circle cx="{axis(v)}" cy="{y}" r="8" fill="{color}" stroke="white" stroke-width="2"/>'
        )
        text(973, y + 6, f"{sign(v)}   [{sign(lo)}, {sign(hi)}]", 18, color, bold, "end")
    text(
        25,
        565,
        "Интервалы по запросам получены за 4 000 повторов и не отражают разброс между запусками обучения.",
        15,
        muted,
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    Path("control.svg").write_text(draw(load("diagnostics.json")["results"]), encoding="utf-8")
