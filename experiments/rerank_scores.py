"""Reranker scores of every chunk for every question, saved in full.

retrievers_rerank.py (retrieval_rr) saved the scores of the first 50 chunks only. This
script scores all 713 chunks again with the same reranker, revision, instruction, prompt,
input text (chunk_text, the field `text` of chunks.jsonl) and batching, so that the
candidates of the expansion can be chosen by the reranker (rr_variants.py
--rerank-scores). Neither Neo4j nor the embedding model is needed.

Before writing the manifest, the scores are compared with retrieval_rr when it is given:
for every question, the order of the first 50 chunks and the largest difference in their
scores. Without --retrieval (questions never retrieved, such as the pilot questions) the
reranker and its revision are those of retrieval_rr, fixed below, and there is no check.

Usage, from the project root, on an L4 GPU (bf16, as in retrieval_rr):
    python experiments/rerank_scores.py --questions FILE --chunks DIR
        --retrieval outputs/retrieval_rr --out DIR

Environment: HF_TOKEN.
"""

import argparse
import datetime
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import retrievers as R  # noqa: E402
import retrievers_rerank as RR  # noqa: E402


RERANKER_REVISION = "22e683669bc0f0bd69640a1354a6d0aebcfeede5"   # the revision used in retrieval_rr


class Reranker(RR.Reranker):
    """The reranker of retrievers_rerank.py, loaded at a fixed revision."""

    def __init__(self, name, revision, token, batch_size):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available():
            sys.exit("No GPU: the reranker needs one.")
        self.torch = torch
        self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision,
                                                       padding_side="left", token=token)
        self.model = AutoModelForCausalLM.from_pretrained(
            name, revision=revision, torch_dtype=self.dtype, token=token).cuda().eval()
        self.yes = self.tokenizer.convert_tokens_to_ids("yes")
        self.no = self.tokenizer.convert_tokens_to_ids("no")
        self.prefix = self.tokenizer.encode(RR.PREFIX, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(RR.SUFFIX, add_special_tokens=False)
        self.batch_size = batch_size
        self.truncated = 0


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--questions", required=True)
    p.add_argument("--chunks", required=True)
    p.add_argument("--retrieval", help="retrieval_rr, for the reranker and the check")
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=8)
    a = p.parse_args()

    import torch
    import transformers
    import yaml
    if a.retrieval:
        with open(os.path.join(a.retrieval, "manifest.json"), encoding="utf-8") as f:
            rr = json.load(f)
    else:
        rr = {"reranker": RR.RERANKER, "reranker_revision": RERANKER_REVISION}
    if os.path.exists(os.path.join(a.out, "manifest.json")):
        sys.exit(f"{a.out} already holds a run; choose another folder.")
    os.makedirs(a.out, exist_ok=True)
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("Set the environment variable HF_TOKEN first.")

    with open(os.path.join(a.chunks, "chunks.jsonl"), encoding="utf-8") as f:
        chunks = {c["id"]: c["text"] for c in map(json.loads, f)}
    ids = sorted(chunks)
    documents = [chunks[i] for i in ids]
    with open(a.questions, encoding="utf-8") as f:
        questions = [{"id": q["id"], "question": q["question"].strip()} for q in yaml.safe_load(f)]
    saved = {}
    if a.retrieval:
        with open(os.path.join(a.retrieval, "retrieval.jsonl"), encoding="utf-8") as f:
            saved = {r["id"]: r for r in map(json.loads, f)}

    reranker = Reranker(rr["reranker"], rr["reranker_revision"], token, a.batch_size)
    started, order_differs, worst = time.time(), [], 0.0
    with open(os.path.join(a.out, "scores.jsonl"), "w", encoding="utf-8") as out:
        for q in questions:
            scores = dict(zip(ids, reranker.scores(q["question"], documents)))
            out.write(json.dumps({"id": q["id"], "scores": scores}) + "\n")
            out.flush()
            if not saved:
                print(f"{q['id']}: scored ({time.time() - started:.0f} s)")
                continue
            top = R.ordered(scores)[:R.KEEP_RANKING]
            if top != saved[q["id"]]["rankings"]["rerank"]:
                order_differs.append(q["id"])
            diff = max(abs(scores[c] - s) for c, s in saved[q["id"]]["rerank_scores_top"])
            worst = max(worst, diff)
            print(f"{q['id']}: first 50 {'same order' if top == saved[q['id']]['rankings']['rerank'] else 'ORDER DIFFERS'}, "
                  f"largest score difference {diff:.2e} ({time.time() - started:.0f} s)")

    manifest = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": R.git_commit(), "questions_sha256": R.sha256(a.questions),
        "chunks_dir": a.chunks, "reranker": rr["reranker"],
        "reranker_revision": rr["reranker_revision"], "instruction": RR.INSTRUCTION,
        "reranker_dtype": str(reranker.dtype), "batch_size": a.batch_size,
        "inputs_truncated": reranker.truncated,
        "check_against_retrieval_rr": ({"questions_order_differs": order_differs,
                                        "largest_score_difference_top50": worst}
                                       if saved else None),
        "seconds": round(time.time() - started),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__,
                     "gpu": torch.cuda.get_device_name(0)},
    }
    with open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\nWritten to {a.out}. " + (f"First 50 in a different order for {len(order_differs)} "
          f"questions {order_differs}; largest score difference {worst:.2e}; " if saved else
          "No check (no retrieval given); ") + f"inputs truncated: {reranker.truncated}.")


if __name__ == "__main__":
    main()
