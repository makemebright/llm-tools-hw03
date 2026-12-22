"""Жадное декодирование Qwen3.5. Входные эталоны не читаются промптом."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, GenerationConfig

from common import (
    MAX_NEW,
    SEED,
    get_tokenizer,
    lengths,
    model_source,
    parse,
    prompt,
    read_rows,
    save,
    shots,
    write_rows,
)


def load_model(adapter):
    name, kwargs = model_source()
    gpu = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        name,
        **kwargs,
        dtype=torch.float16 if gpu else torch.bfloat16,
        device_map={"": 0 if gpu else "cpu"},
        attn_implementation="sdpa",
    )
    if adapter != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    return model.eval()


@torch.inference_mode()
def generate(model, tk, rows, demos=(), batch_size=16):
    device = next(model.parameters()).device
    stop = list(dict.fromkeys([tk.eos_token_id, tk.pad_token_id]))
    config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        use_cache=True,
        max_new_tokens=MAX_NEW,
        eos_token_id=stop,
        pad_token_id=tk.pad_token_id,
    )
    inputs = [prompt(tk, r, demos) for r in rows]
    order = sorted(range(len(rows)), key=lambda j: len(inputs[j]))
    traces = [None] * len(rows)
    start = time.perf_counter()
    for pos in range(0, len(order), batch_size):
        idx = order[pos : pos + batch_size]
        width = max(len(inputs[j]) for j in idx)
        x = torch.full((len(idx), width), tk.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(x)
        for k, j in enumerate(idx):
            x[k, -len(inputs[j]) :] = torch.tensor(inputs[j])
            mask[k, -len(inputs[j]) :] = 1
        out = model.generate(
            input_ids=x.to(device), attention_mask=mask.to(device), generation_config=config
        )
        for j, tail in zip(idx, out[:, width:].tolist(), strict=True):
            end = next((i for i, tok in enumerate(tail) if tok in stop), len(tail))
            text = tk.decode(tail[:end], skip_special_tokens=False).strip()
            traces[j] = dict(
                id=rows[j]["id"],
                text=text,
                calls=parse(text),
                prompt_tokens=len(inputs[j]),
                output_tokens=end,
                hit_limit=end == MAX_NEW,
            )
        print(
            f"Готово {pos + len(idx)}/{len(rows)} за {time.perf_counter() - start:.1f} с",
            flush=True,
        )
    return traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, help="none, каталог PEFT или id на Hub")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shots", type=int, choices=[0, 3], default=0)
    parser.add_argument("--batch-size", type=int, default=16 if torch.cuda.is_available() else 3)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.input, args.output, args.trace) if p]
    if len(set(paths)) != len(paths) or args.batch_size < 1:
        parser.error("Нужны разные пути и положительный размер батча")
    torch.manual_seed(SEED)
    rows = read_rows(args.input)
    demos = shots(read_rows("data/train.jsonl")) if args.shots else []
    tk = get_tokenizer()
    model = load_model(args.adapter)
    started = time.perf_counter()
    traces = generate(model, tk, rows, demos, args.batch_size)
    elapsed = time.perf_counter() - started
    if args.trace:
        write_rows(args.trace, traces)
        save(
            args.trace.with_suffix(".stats.json"),
            dict(
                seconds=elapsed,
                batch_size=args.batch_size,
                shots=args.shots,
                device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                input_tokens=lengths([r["prompt_tokens"] for r in traces]),
                output_tokens=lengths([r["output_tokens"] for r in traces]),
                hit_limit=sum(r["hit_limit"] for r in traces),
                invalid=sum(r["calls"] is None for r in traces),
            ),
        )
    write_rows(args.output, (dict(id=r["id"], calls=r["calls"]) for r in traces))


if __name__ == "__main__":
    main()
