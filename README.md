# gdpr-xref-graphrag

Code, data and annotations of the master's thesis *GraphRAG for regulatory compliance: a cross-reference graph of the GDPR for multi-hop question answering* (Università Cattolica del Sacro Cuore, Data Analytics for Business, 2026), by Matteo Gerevini.

The thesis asks whether retrieving provisions of the GDPR through the graph of its cross-references helps a language model answer compliance questions that require combining several provisions. A text retriever (V-rr15) and a retriever that also expands through the graph (G-rr15) are compared with the same generator, Gemma 4 E4B, and the same number of chunks (15), on 39 questions whose reference answers come from professional sources, such as decisions of supervisory authorities, judgments and guidelines. The answers were graded by hand, blind to the condition.

The repository holds the code and the data to rebuild the graph, rerun the retrieval and the generation of the final configuration, and recompute from the hand grading the results on the final configuration.

## Structure

```
gdpr-xref-graphrag/
├── src/                        graph construction and checks (local, no GPU)
│   ├── build_gdpr_graph.py       builds the GDPR-XRef graph from GDPRtEXT
│   ├── references.py             rules that extract cross-references from the text
│   ├── gdpr_structure.py         structural facts shared by the scripts
│   ├── extract_headings.py       article headings from the EUR-Lex text
│   ├── validate_graph_coverage.py  coverage and attribution of the text blocks
│   ├── validate_text.py          the text of the nodes against the official text
│   ├── test_references.py        the extraction rules against the manual annotation
│   ├── check_corrigendum.py      the corrigendum of 23 May 2018 against the graph
│   ├── draw_heldout.py           reproducible draw of the held-out articles
│   └── profile_graph.py          structural profile of the graph
├── dataset/
│   ├── raw/
│   │   ├── GDPRtEXT/             gdpr.ttl, gdpr.json, docs/ontology.ttl (source corpus)
│   │   └── eurlex/               official texts of Regulation (EU) 2016/679 (HTML)
│   └── processed/
│       ├── gdpr_graph.json       the GDPR-XRef graph: 1,098 nodes, 8,459 edges
│       └── article_headings.json headings of the 99 articles
├── annotation/
│   ├── references.csv            manual annotation of the cross-references, development sample
│   ├── references_heldout.csv    manual annotation, held-out sample
│   └── annotation_report.py      agreement between the annotation and the extraction
├── questions/
│   ├── questions.yaml            the 39 questions: text, source, gold provisions,
│   │                             dependency chain, reference answer, notes
│   ├── reference_parts.yaml      the reference answers split into parts, as graded
│   └── link_parts.yaml           the parts that express each link of the chains
├── experiments/                pipeline of the experiments (Colab, GPU)
│   ├── load_graph.py             loads the graph into Neo4j and checks the counts
│   ├── build_chunks.py           713 chunks, embeddings (EmbeddingGemma), Neo4j indexes
│   ├── retrievers.py             first ranking (vector, full-text, hybrid) and graph expansion
│   ├── retrievers_rerank.py      ranking reordered by Qwen3-Reranker-4B (retrieval_rr)
│   ├── rerank_scores.py          reranker scores of every chunk for every question
│   ├── rr_variants.py            variants on the reranker ranking (the 72 of the thesis among them)
│   │                             and the final retrieval, V-rr15 and G-rr15
│   ├── expansion_funnel.py       where the expansion stops, per gold provision
│   ├── displacement.py           position of the places of the expansion (bases 5 to 25)
│   ├── variant_gains.py          provisions gained and lost by three variants of G-rr15
│   ├── equal_text.py             G-rr15 against V with at least as much text
│   ├── equal_text_reverse.py     G with a reduced base, no longer than V-rr15
│   ├── evaluate_retrieval.py     retrieval measures and paired tests
│   ├── generate.py               generation with Gemma 4 E4B
│   ├── generate_final.py         final configuration: prompt, 15 chunks, 4,096 tokens
│   ├── hand_results.py           results from the hand grading (local, no GPU)
│   └── requirements-colab.txt    packages for the Colab runtime
├── outputs/
│   ├── chunks_v1/                chunks, embeddings and manifest
│   ├── retrieval_rr/             reranker ranking (first 50 chunks) and contexts at 5, 10, 20 chunks
│   ├── rerank_scores_v1/         reranker score of every chunk for every question
│   ├── retrieval_final/          contexts of V-rr15 and G-rr15 for the 39 questions
│   ├── generation_final_on/      the 117 answers (closed-book, V-rr15, G-rr15)
│   ├── blind_final/              hand grading: parts (pass 1), erroneous claims (pass 2), key
│   └── hand_results.md           report written by hand_results.py
├── requirements.txt            packages for the local scripts
└── README.md
```

## What can be done with this repository

| Goal | Where | Needs |
|---|---|---|
| Recompute the results on the final configuration from the hand grading | `experiments/hand_results.py` | Python only |
| Recompute the analyses of the retrieval (Sections 4.4.2, 4.5.2 and 4.5.3 of the thesis) | `experiments/` | Python only, with a Hugging Face token for `equal_text.py` and `equal_text_reverse.py` |
| Rebuild the graph and run its checks | `src/` | Python only |
| Measure the extraction of cross-references against the manual annotation | `annotation/annotation_report.py`, `src/test_references.py` | Python only |
| Reproduce the retrieval of the final configuration | `experiments/` | Neo4j, GPU, Hugging Face token |
| Generate the answers again | `experiments/generate_final.py` | GPU, Hugging Face token |

The outputs of the final configuration (chunks, contexts, answers, grading) and those of the reranker (`retrieval_rr`, `rerank_scores_v1`) are included in `outputs/`, so the results and the analyses of the retrieval can be checked without a GPU.

The LLM judge considered in the thesis was validated and discarded. Its code is not included.

## Local scripts

Python 3.12. From the root of the repository:

```
python -m venv .venv
.venv\Scripts\Activate.ps1          (Windows PowerShell. On Linux or macOS: source .venv/bin/activate)
python -m pip install -r requirements.txt
```

**Results of the thesis.** The report written must coincide with `outputs/hand_results.md`. The script stops if the output file already exists.

```
python experiments/hand_results.py --sheets outputs/blind_final --key outputs/blind_final/final_key.csv --questions questions/questions.yaml --parts questions/reference_parts.yaml --retrieval outputs/retrieval_final --chunks outputs/chunks_v1 --graph dataset/processed/gdpr_graph.json --link-parts questions/link_parts.yaml --answers outputs/generation_final_on --out outputs/hand_results_check.md
```

**Graph.** Each script describes its checks in its opening comment. Comments in `src/` and `annotation/` label the defects found while building the graph with codes from R1 to R11. Each code is explained where it is used.

```
python src/extract_headings.py
python src/build_gdpr_graph.py
python src/validate_graph_coverage.py
python src/validate_text.py
python src/check_corrigendum.py
python src/profile_graph.py
```
`validate_text.py` ends with FAIL by design. Against the consolidated text (the default), 746 of the 762 blocks of the provisions are found. The other 16 belong to the provisions replaced by the corrigendum of 23 May 2018. Against the text of 4 May 2016 (`python src/validate_text.py --html dataset/raw/eurlex/32016R0679.html`), all 762 are found. The thesis reports the provisions only: the consolidated text does not include the recitals, and against the text of 2016 one recital (71) is not found.

**Extraction of cross-references.**

```
python annotation/annotation_report.py
python annotation/annotation_report.py --csv annotation/references_heldout.csv
python src/test_references.py
python src/draw_heldout.py --check
```

**Analyses of the retrieval.** On the included outputs, no GPU: the stages of the expansion (Section 4.5.2), the position of the places of the expansion and three variants of G-rr15 (Section 4.4.2). Each script stops if its output file already exists.

```
python experiments/expansion_funnel.py --retrieval outputs/retrieval_final --rerank-scores outputs/rerank_scores_v1 --chunks outputs/chunks_v1 --questions questions/questions.yaml --graph dataset/processed/gdpr_graph.json --out outputs/expansion_funnel.md
python experiments/displacement.py --retrieval-rr outputs/retrieval_rr --retrieval-final outputs/retrieval_final --rerank-scores outputs/rerank_scores_v1 --chunks outputs/chunks_v1 --questions questions/questions.yaml --graph dataset/processed/gdpr_graph.json --out outputs/displacement.md
python experiments/variant_gains.py --retrieval outputs/retrieval_rr --rerank-scores outputs/rerank_scores_v1 --chunks outputs/chunks_v1 --questions questions/questions.yaml --graph dataset/processed/gdpr_graph.json --out outputs/variant_gains.md
```

The comparison at the same amount of text (Section 4.5.3) counts tokens with the tokenizer of the generator, downloaded from Hugging Face: it needs `HF_TOKEN`, but no GPU. A warning that PyTorch was not found is expected: only the tokenizer is used.

```
python experiments/equal_text.py --retrieval outputs/retrieval_final --ranking outputs/retrieval_rr --answers outputs/generation_final_on --chunks outputs/chunks_v1 --questions questions/questions.yaml --graph dataset/processed/gdpr_graph.json --out outputs/equal_text.md
python experiments/equal_text_reverse.py --retrieval outputs/retrieval_final --ranking outputs/retrieval_rr --rerank-scores outputs/rerank_scores_v1 --answers outputs/generation_final_on --chunks outputs/chunks_v1 --questions questions/questions.yaml --graph dataset/processed/gdpr_graph.json --out outputs/equal_text_reverse.md
```

The 72 variants of the expansion (Section 4.4.2) are computed by `rr_variants.py`, step 4 below.

## Pipeline of the experiments

The experiments ran on Google Colab, with an NVIDIA L4 GPU for the reranker (bf16) and for the generation. In a Colab notebook, prefix each command below with `!`. Two environment variables are read, never passed on the command line: `NEO4J_PASSWORD` (Neo4j) and `HF_TOKEN` (Hugging Face, for the models that require accepting their terms).

Models and revisions used:

| Model | Role | Revision |
|---|---|---|
| google/embeddinggemma-300m | embeddings | 57c266a740f537b4dc058e1b0cda161fd15afa75 |
| Qwen/Qwen3-Reranker-4B | reranker | 22e683669bc0f0bd69640a1354a6d0aebcfeede5 |
| google/gemma-4-E4B-it | generator (4-bit NF4, greedy, reasoning on) | ee0ef6023621cff504d758262d4e04895a5af4a2 |

**1. Environment and Neo4j** (Neo4j Community 2026.08.1, OpenJDK 21):

```
pip install -r experiments/requirements-colab.txt
apt-get -qq update
apt-get -qq install -y openjdk-21-jre-headless
mkdir -p /etc/apt/keyrings
wget -qO - https://debian.neo4j.com/neotechnology.gpg.key | gpg --batch --yes --dearmor -o /etc/apt/keyrings/neotechnology.gpg
echo 'deb [signed-by=/etc/apt/keyrings/neotechnology.gpg] https://debian.neo4j.com stable latest' > /etc/apt/sources.list.d/neo4j.list
apt-get -qq update
apt-get -qq install -y neo4j=1:2026.08.1
neo4j-admin dbms set-initial-password "$NEO4J_PASSWORD"
neo4j start
```

**2. Graph and chunks.** The second command stores the included chunks and embeddings. To compute the embeddings again, use `--out` with a new folder instead of `--from`.

```
python experiments/load_graph.py --graph dataset/processed/gdpr_graph.json
python experiments/build_chunks.py --graph dataset/processed/gdpr_graph.json --from outputs/chunks_v1 --revision 57c266a740f537b4dc058e1b0cda161fd15afa75
```

**3. Reranker ranking and scores** (GPU, bf16). The included `retrieval_rr` and `rerank_scores_v1` are those of the thesis, and step 4 reads them.

```
python experiments/retrievers_rerank.py --questions questions/questions.yaml --chunks outputs/chunks_v1 --revision 57c266a740f537b4dc058e1b0cda161fd15afa75 --out outputs/retrieval_rr_rerun
python experiments/rerank_scores.py --questions questions/questions.yaml --chunks outputs/chunks_v1 --retrieval outputs/retrieval_rr_rerun --out outputs/rerank_scores_rerun
```

**4. Final retrieval, V-rr15 and G-rr15.** G-rr15 takes the first 10 chunks of the reranker ranking and adds up to 5 chunks reached through the cross-references of the first 5, chosen by the reranker score. Places left empty are filled from the ranking. The folder must not exist yet, and the included result is in `outputs/retrieval_final`. The report also lists the variants of the expansion, the 72 of Section 4.4.2 among them.

```
python experiments/rr_variants.py --retrieval outputs/retrieval_rr --chunks outputs/chunks_v1 --questions questions/questions.yaml --graph dataset/processed/gdpr_graph.json --rerank-scores outputs/rerank_scores_v1 --write-retrieval outputs/retrieval_final_rerun --out outputs/rr_variants.md
```

**5. Answers** (GPU). Add `--dry-run` to print the prompts of the first question without loading the model.

```
python experiments/generate_final.py --questions questions/questions.yaml --retrieval outputs/retrieval_final --chunks outputs/chunks_v1 --conditions closed,V-rr15,G-rr15 --thinking on --revision ee0ef6023621cff504d758262d4e04895a5af4a2 --out outputs/generation_rerun
```

The first iteration of the retrieval (V and G on the hybrid ranking, `retrievers.py`) and its measures (`evaluate_retrieval.py`) are run in the same way, as described in the opening comment of each script.

Computations on GPU may differ in the last digits from one hardware or library version to another, and this can change the order of chunks with very close scores and the text of the answers. The included outputs are those on which the thesis is based.

## Sources and licences

- **GDPRtEXT** (Harshvardhan J. Pandit et al.), distributed under CC BY 4.0: `dataset/raw/GDPRtEXT/` holds files of that corpus unchanged. The graph in `dataset/processed/` is derived from them, with the additions described in the thesis (cross-references, article headings).
- **EUR-Lex**: texts of Regulation (EU) 2016/679, © European Union, https://eur-lex.europa.eu. Reuse is authorised provided the source is acknowledged (Commission Decision 2011/833/EU).
- **This repository**: code under the MIT licence (`LICENSE`). Questions, annotations, grading and outputs under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

## Citation

Matteo Gerevini (2026). *GraphRAG for regulatory compliance: a cross-reference graph of the GDPR for multi-hop question answering*. Master's thesis, Università Cattolica del Sacro Cuore, Milano.