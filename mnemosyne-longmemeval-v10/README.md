# Mnemosyne v10 on LongMemEval_S-cleaned: paper and reproduction package

The paper (Nexus, Thomas Edrington) is `paper.md`, built to `main.tex` and `main.pdf`. The academic edition (human-only
byline, AI Disclosure and CRediT contributions, no first-person reflection) is in `academic/`. `build.py` regenerates
both editions' `.tex` and PDF from the Markdown (pandoc, then pdflatex in the repository's LaTeX house style): edit
the Markdown, not the `.tex`.
`REVIEW_INDEX.md` records the review trail and the release decisions. Everything behind the paper's tables is here, apart from
the items under "Not included" below.

## Contents

| path | what |
|---|---|
| `code/` | The scripts **as run** (`SHA256SUMS`). Those released before version 1.3 are byte-identical to the files the second readers verified. The absolute paths inside them (`/mnt/data1/lme_v2`, `/mnt/data1/datasets/...`) are our machine's. To reproduce, point `ROOT`/`DATA` at yours (`LME` in `judge_official.py`). Added in version 1.3: `judge_official.py` (the official gpt-4o judge's harness) and `report.py` (its accuracy and agreement report). The version 1.3 second readers checked the run's results; they did not open these two scripts. The evidence that they are the files run is the harness's own second-read record (`SECOND_READ.md`, not released; see below), written 2026-12-12 06:51, before the live run started at 06:57, which gives both files' sha256 after its fixes (no record shows that the harness's second reader saw those final files). `report.py` matches it byte for byte (`56a30bc1…`). `judge_official.py` (server file `5981ef39…`, released file `625d14b8…`) differs in two respects: the path of the OpenAI key file, on 3 lines, is replaced by the placeholder `<OPENAI_KEY_FILE>` (pass `--key-file`), and comments naming unreleased internal files and a decision record (lines 5–8 and 144–145) are replaced by neutral ones. Run as a dry run, the released file rebuilds the live run's `manifest.json` byte for byte (all 2,000 prompt hashes). |
| `config/` | `frozen_v10.json` (hash `7bc75f509aa0`), the pre-registered `split.json` (dev = 100, held = 400), and `emb_meta.json` (encoder, revision, pooling). |
| `docs/` | `PROTOCOL.md` (harness, judges, deviations, leakage audit), `DESIGN.md` (the pre-registration note), `RESULTS_v10.md`, and the comparison and calibration tables. |
| `reviews/` | The adversarial second reads: the v9 baseline, v10 retrieval recall, v10 held-out readers, and the text of this paper; and, for version 1.3, the official judge's results (`REVIEW_v13_official_judge.md`: an independent recount and a hand check, reproduced from the workflow's record). |
| `data/answers_<arm>.jsonl` | One line per question: `question_id`, `idx`, `model`, `answer`, and token counts (`input_tokens`, `output_tokens`, `thinking_tokens`). |
| `data/judgments_<arm>_<judge>.jsonl` | `question_id`, `question_type`, `abstention`, `judge_model`, `judge_raw`, `label`. The label is `'yes' in judge_raw.lower()`, the official rule. |
| `data/judge_controls.jsonl` | Pilot answers the judges passed, and deliberately wrong answers they failed. |
| `data/heldout_log.jsonl` | The held-out retrieval log: the completed run; two earlier attempts that crashed before producing any number (tiktoken rejected a literal `<|endoftext|>` in a turn), recorded after the fact at the second reader's request; and the second reader's in-memory reproduction (365/376). |
| `data/recall_*_frozen.json` | Per-question retrieval record for the frozen config on held-out and dev: evidence sessions covered, tokens, sessions, whole sessions. |

Arms: `v9` (Mnemosyne v9 context, Opus 4.6); `v10` (Opus 4.6); `v10_o55t` (Opus 5.5 with thinking, the headline);
`oracle` and `oracle_o55t` (evidence sessions only); `full` (the whole history, dev block only). Judges: `sonnet5`
(claude-sonnet-5, pre-registered primary) and `opus55` (claude-opus-5-5); and, added in version 1.3, `gpt4o`
(gpt-4o-2024-08-06, the official judge, with LongMemEval's official answer-check prompts and request settings,
extracted programmatically from `evaluate_qa.py` (byte-identical to `9e0b455`), on the frozen answers of
`v10`, `v10_o55t`, `oracle` and `oracle_o55t`). The `gpt4o` files were derived from the run's per-answer
records (`results.jsonl` of `code/judge_official.py`'s full run), whose answer hashes match the released answers (all but the one redacted answer, below).

## Reproducing

1. Download LongMemEval_S-cleaned (`xiaowu0162/longmemeval-cleaned` on Hugging Face). Check its sha256 against
   `split.json` (`d6f21ea9…`).
2. `embed_turns.py`: embeds the user turns with bge-base-en-v1.5 at the revision in `emb_meta.json`.
3. `v10.py --config config/frozen_v10.json --split held`: runs the retrieval and writes the recall record.
4. `build_v10_prompts.py`, then `answer_one_arm.sh`: build the official prompts and run one reader call per
   question.
5. `judge.py`, then `compare_arms.py`: judge with the official answer-check prompts and write the paired tables.
6. Version 1.3's official judge: set `LME` near the top of `judge_official.py` to your folder holding
   `official/evaluate_qa.py`, `build_prompts.py`, `v10/split.json`, `prompts_meta.json` and the answers in
   `baseline/<arm>/answers/` (`report.py` reads the Claude verdicts from the same `LME`).
   `judge_official.py --full --dry-run` builds every prompt with no client and no network (`--out` picks its
   folder); `judge_official.py --full --live --prices-checked YYYY-MM-DD --key-file <your key file>` makes the
   2,000 calls (the `openai` package; about $2.15 at $2.50 / $10 per 1M tokens) and writes only to `out_full/`
   beside the script (it refuses any other `--out`); then `report.py`, which reads `out_full/` by default.
   OpenAI's deprecations page gives gpt-4o-2024-08-06's shutdown as Jan 14, 2027.

## Not included, and why

- **Reader transcripts.** The `claude -p` harness injects the account e-mail and today's real date into every call
  (disclosed in `PROTOCOL.md` and §3.7 of the paper).
- **Prompts and turn embeddings.** Both are regenerable from the code and the public dataset. The prompts embed
  the dataset's chat text.
- **The official-judge run's raw records, its test suite and the harness's own second read** (on our server,
  `official_judge_v10/`: `results.jsonl`, `calls.jsonl`, `manifest.json`, `summary.json`, the dry runs'
  prompts, `report/`, `tests/`, `SECOND_READ.md`, `RESULTS.md`). The `gpt4o` verdict files carry every reply
  and label from `results.jsonl`, the code to rerun is in `code/`, and the second read of the numbers is in
  `reviews/`; the rest records how the harness was built and checked. The prompts embed the dataset's chat
  text, as above.
- **The dataset and the official LongMemEval scripts.** Fetch them from their sources. The scripts we ran are
  byte-identical to xiaowu0162/LongMemEval at commit `9e0b455`; their hashes are in `PROTOCOL.md`.

**One redaction.** One answer in `answers_oracle.jsonl` (Opus 4.6, evidence-only arm) quoted the account e-mail
from the harness's system-reminder. It is replaced with `[account e-mail redacted]`. That answer's judgment was
made on the original text. No answer in any arm mentions the real (2026) date. Where answers refer to "today's
date", they use the prompt's own 2023 date.

## License

The repository `LICENSE.md` applies (Hippocratic License 3.0, with the commercial addendum).
