"""LoRA / QLoRA для Qwen3.5. Весь градиент идёт от токенов ответа и EOS."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

from common import (
    MODEL,
    REVISION,
    SEED,
    digest,
    encode_example,
    file_sha,
    get_tokenizer,
    load,
    model_source,
    read_rows,
    save,
    training_rows,
)
from design import ATTN, BATCH, LR, MLP, PILOT_N, VARIANTS, versions


def trainable_model(cfg, cuda):
    kwargs = dict(
        dtype=torch.float32 if cuda else torch.bfloat16,
        device_map={"": 0 if cuda else "cpu"},
        attn_implementation="sdpa",
    )
    if cfg.nf4:
        if not cuda:
            raise RuntimeError("Для NF4 используйте CUDA в Colab")
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    name, source = model_source()
    model = AutoModelForCausalLM.from_pretrained(name, **source, **kwargs)
    model.config.use_cache = False
    if cfg.nf4:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    if cuda:
        model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
    targets = ATTN + (MLP if cfg.mlp else ())
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.rank,
        lora_alpha=cfg.alpha,
        target_modules=list(targets),
        lora_dropout=0.0,
        bias="none",
    )
    model = get_peft_model(model, lora)
    model.peft_config["default"].base_model_name_or_path = MODEL
    model.peft_config["default"].revision = REVISION
    adapted = [n for n, m in model.named_modules() if hasattr(m, "lora_A")]
    if len(adapted) != (6 * 4 + 18 * 5 + (24 * 3 if cfg.mlp else 0)):
        raise ValueError(f"Неожиданная архитектура, адаптировано {len(adapted)} матриц")
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if not trainable or not all(".lora_" in n for n in trainable):
        raise RuntimeError("Нарушена заморозка базовых весов")
    model.train()
    return model, trainable


def microbatches(examples, cuda):
    chunk = []
    for p, y in sorted(examples, key=lambda a: len(a[0]) + len(a[1])):
        # Обычный батч ограничен и длиной контекста, и размером lm_head.
        if chunk and (
            not cuda
            or len(chunk) >= 8
            or (len(chunk) + 1) * (len(p) + len(y)) > 2048
            or sum(len(b) for _, b in chunk) + len(y) > 320
        ):
            yield chunk
            chunk = []
        chunk.append((p, y))
    if chunk:
        yield chunk


def collate(examples, pad, per_example=False):
    """Маска в координатах логитов. Последний токен промпта предсказывает первый токен JSON."""
    width = max(len(p) + len(y) - 1 for p, y in examples)
    ids = torch.full((len(examples), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    keep = torch.zeros_like(ids, dtype=torch.bool)
    labels, weights = [], []
    for i, (p, y) in enumerate(examples):
        end = len(p) + len(y) - 1
        ids[i, :end] = torch.tensor(p + y[:-1])
        mask[i, :end] = 1
        keep[i, len(p) - 1 : end] = True
        labels.extend(y)
        weights.extend([1.0 / len(y) if per_example else 1.0] * len(y))
    return ids, mask, keep, torch.tensor(labels), torch.tensor(weights)


def loss_sum(model, examples, pad, device, per_example):
    ids, mask, keep, labels, weights = [t.to(device) for t in collate(examples, pad, per_example)]
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
        logits = model(
            input_ids=ids, attention_mask=mask, logits_to_keep=keep, use_cache=False
        ).logits
    # Знаменатель общий для всех микробатчей одного шага.
    losses = F.cross_entropy(logits.float(), labels, reduction="none")
    return (losses * weights).sum()


def lr_at(index, steps):
    warmup = max(1, round(0.06 * steps))
    if index < warmup:
        return LR * (index + 1) / warmup
    return LR * (0.55 + 0.45 * math.cos(math.pi * (index - warmup) / max(1, steps - warmup - 1)))


def train_step(model, batch, optimizer, scaler, device, pad, per_example):
    denominator = len(batch) if per_example else sum(len(y) for _, y in batch)
    for _ in range(10):
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for group in microbatches(batch, device == "cuda"):
            loss = loss_sum(model, group, pad, device, per_example) / denominator
            scaler.scale(loss).backward()
            total += loss.detach()
        if not torch.isfinite(total):
            raise FloatingPointError("Неконечный loss. Проверьте версии и dtype")
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(
            optimizer.param_groups[0]["params"], 1.0, error_if_nonfinite=not scaler.is_enabled()
        )
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale:
            return float(total), float(norm)
        print(f"Переполнение FP16, повтор батча с масштабом {scaler.get_scale()}")
    raise FloatingPointError("Не удалось подобрать масштаб FP16")


def save_state(path, sig, params, optimizer, scaler, history, seconds, peak):
    temp = path.with_suffix(".tmp")
    torch.save(
        dict(
            signature=sig,
            params={n: p.detach().cpu() for n, p in params.items()},
            optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(),
            history=history,
            rng=torch.get_rng_state(),
            seconds=seconds,
            peak=peak,
            cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        ),
        temp,
    )
    temp.replace(path)


def run(variant, output, count, midpoint=False, cpu_check=False):
    cuda = torch.cuda.is_available()
    if not cuda and not (cpu_check and count <= 8):
        raise RuntimeError(
            "Для эксперимента выберите GPU T4 в Colab. На CPU доступен --cpu-check --count 4."
        )
    torch.manual_seed(SEED)
    cfg = VARIANTS[variant]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = training_rows(read_rows("data/train.jsonl"), count, cfg.negatives)
    steps = math.ceil(len(rows) / BATCH)
    info = dict(
        variant=variant,
        config=asdict(cfg),
        seed=SEED,
        initial_rows=count,
        n=len(rows),
        negatives=sum(not r["answers"] for r in rows),
        model=MODEL,
        revision=REVISION,
        batch=BATCH,
        lr=LR,
        planned_steps=steps,
        midpoint=midpoint,
        data=digest(rows),
        hardware=torch.cuda.get_device_name() if cuda else "CPU",
        versions=versions(),
        code=[file_sha(x) for x in ("train.py", "common.py", "design.py")],
    )
    sig = digest(info)
    stats = output / "stats.json"
    if stats.is_file():
        saved = load(stats)
        if saved["signature"] != sig or saved["weights_sha"] != file_sha(
            output / "adapter_model.safetensors"
        ):
            raise ValueError(f"Несовместимый запуск в {output}. Выберите новый каталог.")
        print(f"Уже обучено и проверено {output}")
        return
    tk = get_tokenizer()
    examples = [encode_example(tk, r) for r in rows]
    model, params = trainable_model(cfg, cuda)
    device = "cuda" if cuda else "cpu"
    optimizer = torch.optim.AdamW(params.values(), lr=LR, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=256.0)
    info.update(
        trainable_params=sum(p.numel() for p in params.values()),
        signature=sig,
        input_tokens=sum(len(p) for p, _ in examples),
        target_tokens=sum(len(y) for _, y in examples),
    )
    print(variant, info["trainable_params"], "параметров,", steps, "шагов,", info["hardware"])
    resume = output / "resume.pt"
    history, seconds, peak = [], 0.0, 0
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["signature"] != sig:
            raise ValueError(f"Другая конфигурация в {resume}")
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(state["params"][n])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        if cuda:
            torch.cuda.set_rng_state(state["cuda_rng"])
        history, seconds, peak = state["history"], state["seconds"], state["peak"]
        del state
        print("Продолжаю после шага", len(history))
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    # Для одношаговой проверки берём первый LR пилота с разогревом.
    schedule_steps = (PILOT_N * 5 // 4 // BATCH) if steps == 1 else steps
    for i in range(len(history), steps):
        start = time.perf_counter()
        optimizer.param_groups[0]["lr"] = lr_at(i, schedule_steps)
        loss, norm = train_step(
            model,
            examples[i * BATCH : (i + 1) * BATCH],
            optimizer,
            scaler,
            device,
            tk.pad_token_id,
            cfg.per_example,
        )
        if cuda:
            torch.cuda.synchronize()
            peak = max(peak, torch.cuda.max_memory_allocated())
        seconds += time.perf_counter() - start
        step = i + 1
        history.append(dict(step=step, loss=loss, grad_norm=norm, lr=lr_at(i, schedule_steps)))
        if step == 1 or step % 10 == 0 or step == steps:
            print(
                f"{variant} {step}/{steps}  loss {loss:.4f}  {seconds / 60:.1f} мин  {peak / 1e9:.2f} ГБ",
                flush=True,
            )
        half = midpoint and step == math.ceil(steps / 2) and step < steps
        if half or step == steps:
            target = output / "half" if half else output
            model.save_pretrained(target, safe_serialization=True, save_embedding_layers=False)
            save(target / "history.json", history)
            save(
                target / "stats.json",
                dict(
                    **info,
                    steps=step,
                    train_minutes=seconds / 60,
                    peak_memory_gb=peak / 1e9 if cuda else None,
                    weights_sha=file_sha(target / "adapter_model.safetensors"),
                ),
            )
        if step < steps and (step % 40 == 0 or half):
            save_state(resume, sig, params, optimizer, scaler, history, seconds, peak)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=VARIANTS, default="lora16")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--count", type=int, default=5000)
    ap.add_argument("--midpoint", action="store_true")
    ap.add_argument("--cpu-check", action="store_true")
    run(**vars(ap.parse_args()))
