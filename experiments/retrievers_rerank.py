"""V and G on a ranking reordered by a cross-encoder reranker (second iteration).

- V-rr: the first k of the 713 chunks ordered by the reranker's score.
- G-rr: the first k/2 of the same ranking as seeds, then up to k/2 chunks reached
  through the references, chosen exactly as in G (retrievers.py: neighbourhood and
  expand, by vector similarity); places left empty are filled from the same ranking.

Only the ranking changes: every chunk is scored against the question by the reranker,
so there is no candidate pool to choose. The expansion is that of G, unchanged.

Choices fixed before the run (17 October 2026):
- reranker Qwen/Qwen3-Reranker-4B; Qwen/Qwen3-Reranker-0.6B only if the 4B does not fit
  in memory;
- one instruction, INSTRUCTION below, not varied;
- the reranker reads chunk_text, which carries the heading, the structural path and
  the text of the chunk;
- scoring as in the model card: the probability of "yes" against "no" at the last
  position, prompt prefix and suffix as given there.

The output folder has the format of retrievers.py, so that generate.py and the
measures can read it; the configurations are V-rr and G-rr.

Usage, from the project root, once the chunks are stored (build_chunks.py), on a GPU:
    python experiments/retrievers_rerank.py --questions FILE --chunks DIR --revision REV --out DIR

Environment: NEO4J_PASSWORD, HF_TOKEN.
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

RERANKER = "Qwen/Qwen3-Reranker-4B"
INSTRUCTION = ("Given a description of facts and a question about data protection "
               "compliance, retrieve the provisions of the GDPR needed to answer it.")
PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on "
          "the Query and the Instruct provided. Note that the answer can only be \"yes\" "
          "or \"no\".<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
MAX_LENGTH = 8192

CONFIGS = {
    "V-rr": {"kind": "V", "ranking": "rerank"},
    "G-rr": {"kind": "G", "ranking": "rerank", "share": 0.5, "per_reference": 1,
             "chapters": True, "directions": ("out", "in")},
}
N_SEEDS = max(R.seeds_for(CONFIGS["G-rr"]["share"], k) for k in R.DEPTHS)


class Reranker:
    def __init__(self, name, token, batch_size):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available():
            sys.exit("No GPU: the reranker needs one.")
        self.torch = torch
        self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left", token=token)
        self.model = AutoModelForCausalLM.from_pretrained(
            name, torch_dtype=self.dtype, token=token).cuda().eval()
        self.yes = self.tokenizer.convert_tokens_to_ids("yes")
        self.no = self.tokenizer.convert_tokens_to_ids("no")
        if self.yes in (None, self.tokenizer.unk_token_id) or self.no in (
                None, self.tokenizer.unk_token_id) or self.yes == self.no:
            sys.exit("The tokens 'yes' and 'no' are not single tokens of the reranker.")
        self.prefix = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self.suffix = self.tokenizer.encode(SUFFIX, add_special_tokens=False)
        self.batch_size = batch_size
        self.truncated = 0

    def scores(self, query, documents):
        """Probability of 'yes' for each document, in the order given."""
        torch = self.torch
        texts = [f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {d}"
                 for d in documents]
        budget = MAX_LENGTH - len(self.prefix) - len(self.suffix)
        encoded = [self.tokenizer.encode(t, add_special_tokens=False) for t in texts]
        self.truncated += sum(len(e) > budget for e in encoded)
        encoded = [self.prefix + e[:budget] + self.suffix for e in encoded]
        order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        out = [None] * len(encoded)
        with torch.no_grad():
            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                padded = self.tokenizer.pad({"input_ids": [encoded[i] for i in batch]},
                                            padding=True, return_tensors="pt")
                padded = {k: v.cuda() for k, v in padded.items()}
                logits = self.model(**padded).logits[:, -1, :]
                pair = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
                yes = torch.nn.functional.log_softmax(pair, dim=1)[:, 1].exp().tolist()
                for i, s in zip(batch, yes):
                    out[i] = s
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", required=True, help="questions file (YAML)")
    parser.add_argument("--chunks", required=True,
                        help="folder of the stored chunks (build_chunks.py --out)")
    parser.add_argument("--revision", required=True, help="commit hash of the embedding model")
    parser.add_argument("--out", required=True, help="folder for the results")
    parser.add_argument("--reranker", default=RERANKER, choices=[
        "Qwen/Qwen3-Reranker-4B", "Qwen/Qwen3-Reranker-0.6B"])
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    import sentence_transformers
    import torch
    import transformers
    import yaml
    from huggingface_hub import HfApi
    from sentence_transformers import SentenceTransformer

    with open(os.path.join(args.chunks, "manifest.json"), encoding="utf-8") as f:
        chunks_manifest = json.load(f)
    if os.path.exists(os.path.join(args.out, "manifest.json")):
        sys.exit(f"{args.out} already holds a run; choose another folder.")
    os.makedirs(args.out, exist_ok=True)
    with open(args.questions, encoding="utf-8") as f:
        questions = [{"id": q["id"], "question": q["question"].strip()}
                     for q in yaml.safe_load(f)]

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("Set the environment variable HF_TOKEN first.")
    reranker_revision = HfApi().model_info(args.reranker, token=token).sha
    embedder = SentenceTransformer(R.MODEL, revision=args.revision, token=token, device="cpu")
    if embedder.prompts.get("query") != R.QUERY_PROMPT:
        sys.exit(f"The model's query prompt is {embedder.prompts.get('query')!r}.")
    reranker = Reranker(args.reranker, token, args.batch_size)

    driver = R.connect()
    with driver, driver.session() as session:
        chunks = {r["id"]: r["text"] for r in session.run(
            "MATCH (c:Chunk) RETURN c.id AS id, c.chunk_text AS text")}
        if not chunks:
            sys.exit("No chunks in the database: run build_chunks.py first.")
        if any(not t for t in chunks.values()):
            sys.exit("Some chunks have no chunk_text.")
        ids = sorted(chunks)
        documents = [chunks[i] for i in ids]

        started = time.time()
        with open(os.path.join(args.out, "retrieval.jsonl"), "w", encoding="utf-8") as out:
            for q in questions:
                vector = embedder.encode_query(q["question"], normalize_embeddings=True,
                                               convert_to_numpy=True).astype("float32").tolist()
                vec_scores = {r["id"]: r["score"] for r in session.run(R.Q_VECTOR, q=vector)}
                txt_scores = {r["id"]: r["score"] for r in session.run(
                    R.Q_FULLTEXT, text=R.fulltext_query(q["question"]))}
                rr_scores = dict(zip(ids, reranker.scores(q["question"], documents)))
                if len(vec_scores) != len(ids) or len(rr_scores) != len(ids):
                    sys.exit(f"{q['id']}: not every chunk was scored.")
                rankings = {"vector": R.ordered(vec_scores), "fulltext": R.ordered(txt_scores),
                            "rerank": R.ordered(rr_scores)}
                rankings["hybrid"] = R.rrf(rankings["vector"], rankings["fulltext"])

                rows = R.neighbourhood(session, rankings["rerank"][:N_SEEDS], vector)
                results = {}
                for name, config in CONFIGS.items():
                    results[name] = {}
                    for k in R.DEPTHS:
                        selected, info = R.select(config, k, rankings, rows)
                        got = [c["chunk"] for c in selected]
                        if len(got) != k or len(set(got)) != k:
                            sys.exit(f"{q['id']}: {name} returned {got} at k = {k}.")
                        results[name][str(k)] = {"chunks": selected, **info}
                record = {"id": q["id"], "question": q["question"],
                          "fulltext_query": R.fulltext_query(q["question"]),
                          "fulltext_matches": len(txt_scores),
                          "rankings": {n: r[:R.KEEP_RANKING] for n, r in rankings.items()},
                          "rerank_scores_top": [[c, rr_scores[c]]
                                                for c in rankings["rerank"][:R.KEEP_RANKING]],
                          "results": results}
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                shared = len(set(rankings["rerank"][:5]) & set(rankings["hybrid"][:5]))
                print(f"{q['id']}: top 5 of the reranker shared with the hybrid ranking: "
                      f"{shared} of 5; G-rr expansion at k=10: "
                      f"{results['G-rr']['10']['expansion']} of 5 "
                      f"({time.time() - started:.0f} s)")

        manifest = {
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
                timespec="seconds"),
            "git_commit": R.git_commit(), "questions_file": os.path.basename(args.questions),
            "questions_sha256": R.sha256(args.questions), "questions": len(questions),
            "chunks_dir": args.chunks, "chunks_created_utc": chunks_manifest.get("created_utc"),
            "model": R.MODEL, "revision": args.revision, "query_prompt": R.QUERY_PROMPT,
            "reranker": args.reranker, "reranker_revision": reranker_revision,
            "instruction": INSTRUCTION, "reranker_dtype": str(reranker.dtype),
            "max_length": MAX_LENGTH, "inputs_truncated": reranker.truncated,
            "rrf_k": R.RRF_K, "depths": list(R.DEPTHS), "configs": CONFIGS,
            "seconds": round(time.time() - started),
            "neo4j": session.run("CALL dbms.components() YIELD name, versions "
                                 "WHERE name = 'Neo4j Kernel' "
                                 "RETURN versions[0] AS v").single()["v"],
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "transformers": transformers.__version__,
                         "sentence_transformers": sentence_transformers.__version__,
                         "gpu": torch.cuda.get_device_name(0)},
        }
        with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\nWritten to {args.out}: retrieval.jsonl, manifest.json. "
          f"Inputs truncated: {reranker.truncated}.")


if __name__ == "__main__":
    main()
