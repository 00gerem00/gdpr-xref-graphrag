"""Generate answers to the questions with Gemma 4, with or without retrieved provisions.

Conditions: `closed` (the question alone) and any configuration of a retrieval run
(for example V or G), whose first k chunks are given to the model as provisions.
The prompts are fixed below and recorded in the manifest. Like retrievers.py, this
script reads only the identifier and the text of each question, never its gold
units or its answer.

Every answer is written as soon as it is generated; a run interrupted can be
resumed with the same command, and the answers already written are kept.

Usage, from the project root, on a GPU runtime:
    python experiments/generate.py --questions FILE --retrieval DIR --chunks DIR
        --conditions closed,V,G --thinking off --out DIR
Add --dry-run to print the prompts of the first question without loading the model.

Environment: HF_TOKEN.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time

MODEL = "google/gemma-4-E4B-it"
K = 10
MAX_NEW_TOKENS = 2048

PROMPT_CONTEXT = """You answer questions on the EU General Data Protection Regulation (GDPR).
Each question describes a situation. Apply the provisions given below to the facts
of that situation and answer exactly what is asked.

Rules:
- Use only the provisions given below; do not rely on anything else you know.
- State the conclusion and the conditions on which it depends, and nothing else:
  no background, no general explanations, no advice beyond the question.
- List only the provisions you actually applied, by their label in square brackets,
  not every provision given.
- If the provisions given are not sufficient to answer, say so.

Provisions:
{provisions}

Question: {question}

Reply in exactly this format:
ANSWER: <the answer, at most six sentences>
PROVISIONS USED: <the labels in square brackets of the provisions you applied, separated by semicolons; "none" if none>
OTHER PROVISIONS: <any provision of the GDPR not given above that you relied on, cited by article number with paragraph and point in brackets, separated by semicolons; "none" if none>
SUFFICIENT: <yes, partly or no: whether the provisions given were enough>
SOURCE: <"provisions only" or "provisions and own knowledge">"""

PROMPT_CLOSED = """You answer questions on the EU General Data Protection Regulation (GDPR).
Each question describes a situation. Apply the GDPR to the facts of that situation
and answer exactly what is asked.

Rules:
- Answer from your knowledge of the GDPR.
- State the conclusion and the conditions on which it depends, and nothing else:
  no background, no general explanations, no advice beyond the question.
- List only the provisions you actually applied.

Question: {question}

Reply in exactly this format:
ANSWER: <the answer, at most six sentences>
PROVISIONS USED: <the provisions of the GDPR you applied, each cited by article number with paragraph and point in brackets, separated by semicolons; "none" if none>"""

FIELDS = {"ANSWER": "answer", "PROVISIONS USED": "provisions",
          "OTHER PROVISIONS": "other_provisions", "SUFFICIENT": "sufficient", "SOURCE": "source"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__)),
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# ---------------------------------------------------------------- prompts

def provisions_block(chunk_ids, chunks):
    """The chunks as numbered provisions, in the order the retriever returned them."""
    return "\n\n".join(f"[P{i}] {chunks[c]['title']}\n{chunks[c]['text']}"
                       for i, c in enumerate(chunk_ids, start=1))


def reference(chunk):
    """'Article 6(1)(f)': the last element of the structural path of a chunk."""
    return chunk["text"].split("\n")[0].split(" > ")[-1]


def normalise(citation):
    text = re.sub(r"^\W*(article|art\.?)\s*", "", citation.strip(), flags=re.IGNORECASE)
    return re.sub(r"[\s\[\]]", "", text.lower())


def build_prompt(condition, question, context, chunks):
    if condition == "closed":
        return PROMPT_CLOSED.format(question=question)
    return PROMPT_CONTEXT.format(provisions=provisions_block(context, chunks),
                                 question=question)


# ---------------------------------------------------------------- parsing

FIELD_LINE = re.compile(
    r"^\W*(ANSWER|PROVISIONS USED|OTHER PROVISIONS|SUFFICIENT|SOURCE)\W*:\s*(.*)$",
    re.IGNORECASE)


def split_list(text):
    if text.strip().lower().strip('".') == "none":
        return []
    return [p.strip().strip('"') for p in re.split(r";|\n", text) if p.strip()]


def parse_fields(content, condition, context, chunks):
    """The labelled fields of the final answer; a field may continue on later lines.

    With provisions given, each entry of PROVISIONS USED is mapped to a chunk of the
    context by its label ([P3]) or, failing that, by a reference identical to that of
    a chunk of the context (Article 17(3)(d)). Any other entry is kept apart, never
    guessed: a bare number could be an article as well as a label.
    """
    found, current = {}, None
    for line in content.splitlines():
        m = FIELD_LINE.match(line)
        if m:
            current = FIELDS[m.group(1).upper()]
            found[current] = m.group(2).strip().strip("*").strip().strip('"').strip()
        elif current and line.strip():
            found[current] += "\n" + line.strip()
    expected = ["answer", "provisions"] + ([] if condition == "closed" else
                                           ["other_provisions", "sufficient", "source"])
    if "provisions" in found:
        entries = split_list(found["provisions"])
        if condition == "closed":
            found["provisions"] = entries
        else:
            by_reference = {normalise(reference(chunks[c])): c for c in context}
            used, unmapped = [], []
            for entry in entries:
                labels = [int(n) for n in re.findall(r"\bP(\d{1,2})\b", entry, re.IGNORECASE)]
                mapped = [context[n - 1] for n in labels if 1 <= n <= len(context)]
                if not labels and normalise(entry) in by_reference:
                    mapped = [by_reference[normalise(entry)]]
                if mapped and len(mapped) == len(labels or [entry]):
                    used += [c for c in mapped if c not in used]
                else:
                    unmapped.append(entry)
            found["provisions"] = used
            found["provisions_unmapped"] = unmapped
    if "other_provisions" in found:
        found["other_provisions"] = split_list(found["other_provisions"])
    return found, all(f in found for f in expected)


# ---------------------------------------------------------------- model

def load_model(revision, token):
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

    sha = HfApi().model_info(MODEL, revision=revision, token=token).sha
    processor = AutoProcessor.from_pretrained(MODEL, revision=sha, token=token)
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL, revision=sha, token=token, device_map="auto",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.float16))
    return processor, model, sha


def generate_one(processor, model, prompt_text, thinking):
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}]
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=thinking)
    inputs = processor.apply_chat_template(messages, tokenize=True, return_dict=True,
                                           return_tensors="pt", add_generation_prompt=True,
                                           enable_thinking=thinking).to(model.device)
    n_in = inputs["input_ids"].shape[-1]
    start = time.time()
    out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    seconds = time.time() - start
    n_out = out.shape[-1] - n_in
    raw = processor.decode(out[0][n_in:], skip_special_tokens=False)
    try:
        parsed = processor.parse_response(raw, prefix=prefix)
        content, thought, parse_error = parsed.get("content", ""), parsed.get("thinking"), None
    except Exception as e:  # recorded, never silent
        content, thought, parse_error = None, None, f"{type(e).__name__}: {e}"
    return {"raw": raw, "content": content, "thinking": thought, "parse_error": parse_error,
            "input_tokens": n_in, "output_tokens": n_out,
            "truncated": n_out >= MAX_NEW_TOKENS, "seconds": round(seconds, 1)}


# ---------------------------------------------------------------- run

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", required=True, help="questions file (YAML)")
    parser.add_argument("--retrieval", help="folder written by retrievers.py")
    parser.add_argument("--chunks", required=True, help="folder of the chunks (chunks.jsonl)")
    parser.add_argument("--conditions", required=True,
                        help="comma-separated: closed and/or configurations of the retrieval run")
    parser.add_argument("--thinking", required=True, choices=("on", "off"))
    parser.add_argument("--revision", help="commit hash of the model; the current one if omitted")
    parser.add_argument("--out", help="folder for the answers")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the prompts of the first question and stop; no model")
    args = parser.parse_args()
    if not args.dry_run and not args.out:
        parser.error("--out is required unless --dry-run is given")

    import yaml
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    thinking = args.thinking == "on"
    with open(args.questions, encoding="utf-8") as f:
        questions = [{"id": q["id"], "question": q["question"].strip()}
                     for q in yaml.safe_load(f)]
    with open(os.path.join(args.chunks, "chunks.jsonl"), encoding="utf-8") as f:
        chunks = {c["id"]: c for c in map(json.loads, f)}

    contexts, retrieval_manifest = {}, None
    retrieved = [c for c in conditions if c != "closed"]
    if retrieved:
        if not args.retrieval:
            sys.exit("Conditions other than 'closed' need --retrieval.")
        with open(os.path.join(args.retrieval, "manifest.json"), encoding="utf-8") as f:
            retrieval_manifest = json.load(f)
        missing = [c for c in retrieved if c not in retrieval_manifest["configs"]]
        if missing:
            sys.exit(f"Configurations not in the retrieval run: {missing}")
        with open(os.path.join(args.retrieval, "retrieval.jsonl"), encoding="utf-8") as f:
            for rec in map(json.loads, f):
                for c in retrieved:
                    ids = [x["chunk"] for x in rec["results"][c][str(K)]["chunks"]]
                    if len(ids) != K or any(i not in chunks for i in ids):
                        sys.exit(f"{rec['id']}, {c}: the context is not {K} known chunks.")
                    contexts[(rec["id"], c)] = ids
        if any((q["id"], c) not in contexts for q in questions for c in retrieved):
            sys.exit("Some questions have no retrieval result.")

    if args.dry_run:
        q = questions[0]
        for c in conditions:
            print(f"===== {q['id']}, {c} =====")
            print(build_prompt(c, q["question"], contexts.get((q["id"], c), []), chunks))
            print()
        return

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("Set the environment variable HF_TOKEN first.")

    settings = {"model": MODEL, "thinking": thinking, "k": K, "max_new_tokens": MAX_NEW_TOKENS,
                "decoding": "greedy", "quantization": "4-bit nf4, float16 compute",
                "conditions": conditions, "questions_sha256": sha256_file(args.questions),
                "prompt_context_sha256": sha256_text(PROMPT_CONTEXT),
                "prompt_closed_sha256": sha256_text(PROMPT_CLOSED),
                "retrieval_dir": args.retrieval,
                "retrieval_commit": (retrieval_manifest or {}).get("git_commit")}
    os.makedirs(args.out, exist_ok=True)
    manifest_path = os.path.join(args.out, "manifest.json")
    answers_path = os.path.join(args.out, "answers.jsonl")
    done = set()
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            old = json.load(f)
        if old["settings"] != settings:
            sys.exit(f"{args.out} holds a run with other settings; choose another folder.")
        if os.path.exists(answers_path):
            with open(answers_path, encoding="utf-8") as f:
                done = {(a["id"], a["condition"]) for a in map(json.loads, f)}
        print(f"Resuming: {len(done)} answers already written.")

    processor, model, sha = load_model(args.revision, token)

    import torch
    import transformers
    manifest = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"),
        "git_commit": git_commit(), "questions_file": os.path.basename(args.questions),
        "settings": settings, "model_revision": sha,
        "prompt_context": PROMPT_CONTEXT, "prompt_closed": PROMPT_CLOSED,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__},
    }
    if not os.path.exists(manifest_path):
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

    with open(answers_path, "a", encoding="utf-8") as out:
        for q in questions:
            for c in conditions:
                if (q["id"], c) in done:
                    continue
                context = contexts.get((q["id"], c), [])
                prompt = build_prompt(c, q["question"], context, chunks)
                result = generate_one(processor, model, prompt, thinking)
                fields, complete = (parse_fields(result["content"], c, context, chunks)
                                    if result["content"] is not None else ({}, False))
                record = {"id": q["id"], "condition": c, "thinking": thinking,
                          "context": context, "prompt_sha256": sha256_text(prompt),
                          **fields, "format_ok": complete, **result}
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                flags = [] if complete else ["FORMAT"]
                flags += ["TRUNCATED"] if result["truncated"] else []
                flags += ["PARSE"] if result["parse_error"] else []
                print(f"{q['id']} {c}: {result['output_tokens']} tokens, "
                      f"{result['seconds']:.0f} s {' '.join(flags)}")
    print(f"\nWritten to {args.out}: answers.jsonl, manifest.json")


if __name__ == "__main__":
    main()
