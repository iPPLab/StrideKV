# Datasets (RULER and LongBench v2)

## RULER Datasets

Generated RULER data follows one fixed mapping shared by generators and evaluators:

```text
data/ruler/data/
├── llama-3/    # gradient_llama3
├── llama-3.1/  # llama31
├── glm/        # glm4
└── qwen2-7b/   # qwen2_7b (4x YaRN)
```

Under each model directory, data is stored as:

```text
<sequence-length>/<task>/validation.jsonl
```

The default sequence lengths are `61440`, `65536`, `131072`, and `262144` (for
`qwen2_7b`, supported lengths stay within its 128K 4× YaRN limit: `61440`,
`65536`, and `131072`). The `61440` profile is the explicit 60K data/accuracy
profile; exact-length throughput slicing is described below. The default tasks
match the ten RULER columns reported in Table 4:

```text
niah_single_1 niah_single_2
niah_multikey_1 niah_multikey_2 niah_multiquery niah_multivalue
qa_1 qa_2 vt fwe
```

The upstream ShadowKV README additionally evaluates `niah_single_3`, while the
complete RULER suite also contains `niah_multikey_3` and `cwe`. Their task
definitions remain available and can be requested explicitly with `--tasks`,
but they are not part of this repository's default ten-task paper comparison.

The four public generation scripts select independent tokenizer/chat profiles:

```bash
bash scripts/generate_gradient_llama3.sh --tokenizer-path <path>
bash scripts/generate_llama31.sh --tokenizer-path <path>
bash scripts/generate_glm4.sh --tokenizer-path <path>
bash scripts/generate_qwen2.sh --tokenizer-path <path>
```

Accuracy reads the file for its named generation profile. Exact-length
throughput runs (`61440`, `124928`, or `249856` tokens) read the `262144` file
and slice each prompt, because generated RULER inputs may be slightly shorter
than their maximum-length profile. Generate both the requested accuracy profile
and the `262144` throughput source for every model included in a comparison.

Useful development overrides:

```bash
bash scripts/generate_llama31.sh \
  --tokenizer-path <path> \
  --lengths 65536 \
  --tasks niah_single_1,vt \
  --num-samples 4 \
  --overwrite
```

Each model directory receives `generation_manifest.json` with the model id,
tokenizer path, template id, and one record per length/task file. Repeated
partial generation commands merge into that manifest rather than dropping old
entries. Every record includes its actual sample count and generation seed when
known. Dataset contents and manifests are generated artifacts and are excluded
from Git.

The source corpora required by essay NIAH and QA tasks are downloaded with
`scripts/download_ruler_sources.sh`. Those corpora are also excluded from Git.
SQuAD 2.0 and HotpotQA are distributed under CC BY-SA 4.0; consult their
official dataset pages before redistributing generated or source data.

---

## LongBench v2 (Table 5)

The Table 5 evaluation uses the official `zai-org/LongBench-v2` benchmark
(`data.json`, 503 four-choice examples) with the exact direct 0-shot prompt and
official regex answer extraction (`benchmarks/longbench_v2_tasks.py`).

To avoid middle-truncating long documents, `scripts/prepare_longbench_v2.py`
filters examples on CPU using the target model's tokenizer and official chat
template, retaining every example whose complete prompt satisfies:

- `raw_prompt_tokens <= 120,000`
- `chat_prompt_tokens + 128 <= 131,072` (i.e., `chat_prompt_tokens <= 130,944`)

For `Llama-3-8B-Instruct-Gradient-1048k`, this yields all **297** eligible
whole-input examples:

```bash
python scripts/prepare_longbench_v2.py \
  --data path/to/LongBench-v2/data.json \
  --tokenizer gradient=weights/Llama-3-8B-Instruct-Gradient-1048k \
  --output-dir data/longbench_v2/gradient_full297
```

The script writes `cohort.jsonl`, `eligibility.jsonl`, and `manifest.json`
(recording tokenizer fingerprints and per-example prompt token SHA-256 hashes,
which `benchmarks/longbench_v2.py` verifies before GPU execution).
