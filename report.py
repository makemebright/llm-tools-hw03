"""Сбор фактических метрик, отчёта, архива исходников и отдельного адаптера."""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from common import atomic, file_sha, load, read_rows, save, write_rows
from design import VARIANTS
from metrics import (
    check_predictions,
    error_examples,
    evaluate,
    order_probe,
    paired,
    short,
)

SOURCES = [
    "audit.py",
    ".gitattributes",
    "common.py",
    "design.py",
    "prepare.py",
    "train.py",
    "predict.py",
    "score.py",
    "workflow.py",
    "metrics.py",
    "report.py",
    "test_hw03.py",
    "requirements.txt",
    "LICENSE",
    ".gitignore",
]
PAIRS = [
    ("Три примера", "zero", "three"),
    ("Ранг при α/r = 2", "lora8", "lora16"),
    ("Ранг при α = 16", "lora8", "alpha16"),
    ("Добавление MLP", "attn16", "lora16"),
    ("α от 16 до 32", "alpha16", "lora16"),
    ("NF4", "lora16", "qlora16"),
    ("Отрицательные пары", "plain16", "lora16"),
    ("Среднее по ответам", "lora16", "example16"),
    ("Продолжение обучения", "half", "full"),
]


def collect(work, dev, tuning, audit):
    table = {}
    for name in ["zero", "three", *VARIANTS, "half", "full"]:
        folder = work / name
        preds = read_rows(folder / "answers.jsonl")
        check_predictions(preds, dev)
        adapter = work / "full" / "adapter" / "half" if name == "half" else folder / "adapter"
        stats = load(adapter / "stats.json") if name not in ("zero", "three") else {}
        table[name] = dict(
            train=stats,
            inference=load(folder / "trace.stats.json"),
            dev=evaluate(preds, dev),
            tune=evaluate(preds, tuning),
            audit=evaluate(preds, audit),
        )
    return table


def experiments(table):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy"])
    for name, row in table.items():
        stats = row["train"]
        writer.writerow(
            [
                name,
                stats.get("trainable_params", 0),
                round(stats.get("train_minutes", 0), 4),
                round(stats.get("peak_memory_gb", 0), 4),
                f"{row['dev']['accuracy']:.8f}",
            ]
        )
    return out.getvalue()


def change(d):
    lo, hi = d["ci"]
    return f"{100 * d['delta']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def group(row, positive):
    return row["dev"]["by_group"]["с инструментом" if positive else "без инструмента"][0]


def describe(table, variant, chosen, checks, cases, counts, contrasts, control, probe):
    best = table[chosen]
    stat, res = best["train"], best["dev"]
    cfg = stat["config"]
    matrices = "attention, DeltaNet и MLP" if cfg["mlp"] else "attention и DeltaNet"
    method = "QLoRA NF4" if cfg["nf4"] else "LoRA"
    reduction = "ответам" if cfg["per_example"] else "токенам"
    lines = [
        "# Вызов инструментов с Qwen3.5-0.8B",
        f"На dev итоговая модель решила **{sum(res['correct'])}/300** ({res['accuracy']:.1%}). "
        f"На контрольной сотне она дала {sum(best['audit']['correct'])} точных ответов против "
        f"{sum(table['zero']['audit']['correct'])} у zero-shot. Парная разность составила "
        f"{change(control)} п. п. Эталоны теста закрыты.",
        "## Данные и выбор",
        "В train нет отказов, на dev их 60 из 300. Для 2 918 из 5 000 запросов можно удалить "
        "все нужные функции и оставить хотя бы одну постороннюю. Случайно выбирал такие пары "
        "только из обучающей части. На 4 исходных примера приходится один дополнительный с ответом "
        "`[]`. В plain16 дополнительный пример повторяет исходный положительный запрос. "
        "Порядок запросов, число шагов и seed 2603 совпадают. Длины последовательностей могут отличаться.",
        "До замеров dev разделён на 200 строк для выбора (40 отказов) и 100 для контроля (20 отказов). "
        "Критерий — полное совпадение по score.py. Семь вариантов обучались на 768 исходных и 192 "
        "дополнительных строках, по 60 шагов. При равенстве побеждает первый вариант в design.py. "
        f"Победил **{variant}** с {sum(table[variant]['tune']['correct'])}/200. "
        f"Затем на 5 000 + 1 250 строках сравнил шаги 196 ({sum(table['half']['tune']['correct'])}/200) "
        f"и 391 ({sum(table['full']['tune']['correct'])}/200) одного запуска. При равенстве беру более ранний.",
        f"**Итог** — {method}, r={cfg['rank']}, α={cfg['alpha']}, {matrices}, шаг {stat['steps']}. "
        f"Усреднение по {reduction}. База заморожена. AdamW, пик LR 0,0002, разогрев 6%, косинусное "
        "снижение, батч до 16, FP16 autocast. Потери только по JSON и EOS. У всех вариантов одинаковая "
        "неквантованная база при генерации. NF4 меняет только обучение.",
        "Системная инструкция просит массив JSON с точными именами и типами, отдельный вызов для каждого "
        "входа и `[]`, когда инструмент не подходит. В сообщении пользователя идут описания инструментов, "
        "типы и описания параметров, затем запрос. Поле default исключено. Three-shot показывает "
        "tr_1755, tr_2893 с удалённой целью и tr_0049. Генерация жадная без размышлений, до 320 токенов. "
        "Неразобранный ответ даёт null.",
        "## Результаты на всех 300 строках dev",
        "Имя учитывает число вызовов. Столбцы с инструментом и без него содержат доли полных совпадений. "
        "Нули ресурсов у базовых моделей означают отсутствие обучения.",
        "|Вариант|Парам., млн|Мин|ГБ|Точно|Имя|JSON|С инструментом|Без него|\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in table.items():
        t, d = row["train"], row["dev"]
        label = f"**{name}**" if name == chosen else name
        lines[-1] += (
            f"\n|{label}|{t.get('trainable_params', 0) / 1e6:.2f}|{t.get('train_minutes', 0):.2f}|"
            f"{t.get('peak_memory_gb', 0):.2f}|{d['accuracy']:.1%}|{d['name_accuracy']:.1%}|"
            f"{d['valid_share']:.1%}|{group(row, True):.1%}|{group(row, False):.1%}|"
        )
    lines += [
        "## Что изменилось",
        "В каждой паре показано изменение точности второго варианта относительно первого на dev в п. п. "
        "В скобках — 95% интервал парного бутстрэпа по запросам (4 000 выборок). Он не учитывает "
        "разброс между запусками и подбор по части dev. Выигрыши и потери считаются на одних и тех же id.",
        "|Фактор|Пара|Разность [95%]|Выиграно / потеряно|\n|---|---|---:|---:|",
    ]
    for label, a, b in PAIRS:
        d = contrasts[label]
        lines[-1] += f"\n|{label}|{a} → {b}|{change(d)}|{d['wins']} / {d['losses']}|"

    def result(label):
        lo, hi = contrasts[label]["ci"]
        return (
            "интервал включает ноль"
            if lo <= 0 <= hi
            else ("наблюдается рост" if lo > 0 else "наблюдается снижение")
        )

    main, plain, nf = table["lora16"], table["plain16"], table["qlora16"]["train"]
    ref = main["train"]
    lines += [
        f"При увеличении ранга с постоянным α/r {result(PAIRS[1][0])}. "
        f"При добавлении MLP {result(PAIRS[3][0])}, число параметров меняется на "
        f"{(ref['trainable_params'] - table['attn16']['train']['trainable_params']) / 1e6:+.2f} млн. "
        f"Для NF4 {result('NF4')}. Относительно lora16 время меняется на "
        f"{nf['train_minutes'] - ref['train_minutes']:+.2f} мин, пик на "
        f"{nf['peak_memory_gb'] - ref['peak_memory_gb']:+.2f} ГБ. Квантуется база, размер адаптера сохраняется.",
        f"Замена повторов отрицательными парами изменила точность отказов на "
        f"{100 * (group(main, False) - group(plain, False)):+.1f} п. п., на остальных запросах — "
        f"на {100 * (group(main, True) - group(plain, True)):+.1f} п. п. При усреднении по ответам "
        f"два токена отказа получают тот же суммарный вес, что и длинный список. "
        f"У example16 доля верных отказов {group(table['example16'], False):.1%}, у lora16 "
        f"{group(main, False):.1%}. Это проверка чувствительности к весу коротких ответов.",
        f"После фиксации модели обратный порядок инструментов изменил нормализованный результат "
        f"в {probe['changed']} из {probe['multi']} запросов с выбором. Исправлено {probe['fixed']}, "
        f"испорчено {probe['broken']}. На {probe['single']} запросах с одним инструментом "
        f"изменений {probe['single_changed']}. Различия могут зависеть и от формирования батчей.",
        "## Ошибки итогового адаптера",
        "Число точных ответов по количеству требуемых вызовов — "
        + ", ".join(f"{k} → {v[0]}/{v[1]}" for k, v in res["by_calls"].items())
        + ". "
        "Распределение ошибок — "
        + (", ".join(f"{k} ({v})" for k, v in counts.most_common()) or "ошибок нет")
        + ".",
        "Сначала взят первый пример каждого доступного типа по фиксированному приоритету, "
        "затем оставшиеся по порядку dev. Возможные причины требуют отдельной проверки.",
    ]
    for i, c in enumerate(cases, 1):
        base = "уже решал" if c["base_ok"] else "тоже ошибался"
        lines.append(
            f"{i}. **{c['id']} · {c['category']}**. «{short(c['query'], 145)}» "
            f"{c['explanation']} {c['probe']} Zero-shot {base}."
        )
    lines += [
        "## Ресурсы и воспроизводимость",
        f"{stat['hardware']}, PyTorch {stat['versions']['torch']}. Измерены шаги обучения с синхронизацией "
        "CUDA, включая компиляцию внутри шагов, без загрузки, токенизации и сохранения. Пик — "
        "max_memory_allocated в десятичных ГБ с загруженной моделью. Время half входит в full. "
        f"На тесте по 500 id. Валидны {checks['base_valid']:.1%} базовых ответов и "
        f"{checks['final_valid']:.1%} итоговых. Совпадение при повторном запуске на "
        f"{checks['rechecked']} строках — {checks['match']:.1%}.",
        "При подготовке решения использован ChatGPT Codex для проектирования сравнений, написания "
        "и тестирования кода, подсчёта метрик и формирования текста отчёта.",
    ]
    return "\n\n".join(lines) + "\n"


def archive(path, files):
    temp = path.with_suffix(".tmp")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED) as z:
        for name, file in files.items():
            z.write(file, name)
    with ZipFile(temp) as z:
        if z.testzip() is not None or set(z.namelist()) != set(files):
            raise OSError("Ошибка чтения архива")
    temp.replace(path)


def readme(repo, author, group, variant, chosen, adapter):
    repo = repo.removeprefix("https://github.com/").strip("/")
    if not re.fullmatch(r"[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+", repo):
        raise ValueError("Укажите GitHub OWNER/REPO в настройках ноутбука")
    url = f"https://github.com/{repo}/releases/download/v1/adapter.zip"
    folder = "trained/half" if chosen == "half" else "trained"
    source = Path("README.md").read_text(encoding="utf-8")
    setup = source[source.index("## Установка") : source.index("## Генерация с готовым адаптером")]
    plan = source[
        source.index("## Полный эксперимент") : source.index("## Как проверить выводы отчёта")
    ]
    plan = re.sub(r"--repo [^\s]+", f"--repo {repo}", plan)
    sources = source[source.index("## Источники") :]
    prefix = f"""# ДЗ 3. Qwen3.5-0.8B и вызовы инструментов

{author}, группа {group}.

[Адаптер в GitHub Releases]({url}) · [Отчёт](report.md) · [Эксперименты](experiments.csv)

{setup}## Генерация с готовым адаптером

```bash
curl -fL "{url}" -o adapter.zip
python audit.py --adapter-zip adapter.zip
python -m zipfile -e adapter.zip adapter
python predict.py --adapter adapter --input data/test_inputs.jsonl --output rerun.jsonl
python predict.py --adapter none --input data/test_inputs.jsonl --output rerun_base.jsonl
python audit.py --pred rerun.jsonl
```

SHA-256 файла `adapter_model.safetensors` равна `{file_sha(adapter / "adapter_model.safetensors")}`.

## Обучение и оценка на dev

```bash
python train.py --variant {variant} --count 5000 --midpoint --output trained
python predict.py --adapter {folder} --input data/dev.jsonl --output dev_answers.jsonl
python score.py --pred dev_answers.jsonl --ref data/dev.jsonl --errors errors.jsonl
```

{plan}## Как проверить выводы отчёта

После подготовки данных выполните из корня проекта

```bash
python score.py --pred dev_predictions/{chosen}.jsonl --ref data/dev.jsonl
python audit.py
```

"""
    return prefix + sources


def export(work, dev, tuning, audit, variant, chosen, adapter, checks, repo, author, group):
    table = collect(work, dev, tuning, audit)
    code = [file_sha(f) for f in ("train.py", "common.py", "design.py")]
    for name in [*VARIANTS, "half", "full"]:
        if table[name]["train"]["code"] != code:
            raise ValueError(f"Для {name} использована другая версия кода обучения")
    for name in VARIANTS:
        stats = table[name]["train"]
        if stats["steps"] != 60 or stats["n"] != 960 or stats["variant"] != name:
            raise ValueError("Нарушен план сравнения")
    if [table[n]["train"]["steps"] for n in ("half", "full")] != [196, 391]:
        raise ValueError("Не совпадают шаги полного обучения")
    traces = read_rows(work / chosen / "trace.jsonl")
    errors, cases = error_examples(dev, traces, read_rows(work / "zero" / "answers.jsonl"))
    if len(errors) != len(dev) - sum(table[chosen]["dev"]["correct"]):
        raise ValueError("Расхождение с официальной метрикой")
    probe, notes = order_probe(
        dev,
        read_rows(work / chosen / "answers.jsonl"),
        read_rows(work / "reversed" / "answers.jsonl"),
    )
    for error in errors:
        error["probe"] = notes[error["id"]]
    write_rows(work / "diagnosed_errors.jsonl", errors)
    counts = Counter(e["category"] for e in errors)
    contrasts = {label: paired(table[a]["dev"], table[b]["dev"]) for label, a, b in PAIRS}
    control = paired(table["zero"]["audit"], table[chosen]["audit"])
    out = work / "submission"
    out.mkdir(exist_ok=True)
    text = describe(table, variant, chosen, checks, cases, counts, contrasts, control, probe)
    if len(text.split()) > 1500:
        raise ValueError("Отчёт длиннее 1500 слов")
    atomic(out / "report.md", text)
    atomic(out / "experiments.csv", experiments(table))
    atomic(out / "README.md", readme(repo, author, group, variant, chosen, adapter))
    save(
        out / "diagnostics.json",
        dict(
            results=table,
            dev_ids=[r["id"] for r in dev],
            tune_ids=[r["id"] for r in tuning],
            control_ids=[r["id"] for r in audit],
            variant=variant,
            checkpoint=chosen,
            comparisons=contrasts,
            control=control,
            review_ids=[e["id"] for e in cases],
            error_categories=counts,
            checks=checks,
            order_probe=probe,
        ),
    )
    for src, dst in [
        ("test_base", "test_answers_base.jsonl"),
        ("test_final", "test_answers.jsonl"),
    ]:
        write_rows(out / dst, read_rows(work / src / "answers.jsonl"))
    # Строгий список файлов не даёт случайно выложить исходные данные или базовую модель.
    generated = [
        "report.md",
        "experiments.csv",
        "README.md",
        "diagnostics.json",
        "test_answers_base.jsonl",
        "test_answers.jsonl",
    ]
    files = {f: Path(f) for f in SOURCES}
    files.update({f: out / f for f in generated})
    for name in [*table, "reversed"]:
        rows = read_rows(work / name / "answers.jsonl")
        check_predictions(rows, dev)
        key = f"dev_predictions/{name}.jsonl"
        write_rows(out / key, (dict(id=r["id"], calls=r["calls"]) for r in rows))
        files[key] = out / key
    archive(work / "submission.zip", files)
    archive(
        work / "adapter.zip",
        {f: adapter / f for f in ["adapter_model.safetensors", "adapter_config.json"]},
    )
    print(experiments(table))
    print(
        "Сохранены",
        work / "submission.zip",
        work / "adapter.zip",
        "Слов в отчёте",
        len(text.split()),
    )
    if checks["match"] < 0.90 or checks["final_valid"] < 0.95:
        print(
            "ВНИМАНИЕ. Не пройдены пороги воспроизводимости или валидности. Проверьте checks.json."
        )
