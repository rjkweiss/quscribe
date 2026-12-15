# QuScribe: Reference-free verification of quantum circuit transcriptions

QuScribe converts quantum circuit diagrams from research papers into executable Qiskit code. It then verifies that code **without a reference answer**, and labels every result VERIFIED, FLAGGED or ABSTAIN, so users know when the output can be trusted.

> Developed for CS6180 Foundations of Generative AI, Northeastern University.
> Author: Joyce Kimojino-Weiss.

---

## Table of contents

1. [Overview and motivation](#1-overview-and-motivation)
2. [System architecture](#2-system-architecture)
3. [Components and design decisions](#3-components-and-design-decisions)
4. [Results](#4-results)
5. [Limitations](#5-limitations)
6. [Future work](#6-future-work)
7. [Setup and installation](#7-setup-and-installation)
8. [Usage](#8-usage)
9. [Repository structure](#9-repository-structure)
10. [Data, licensing and acknowledgements](#10-data-licensing-and-acknowledgements)

---

## 1. Overview and motivation

Quantum algorithms are communicated primarily as **circuit figures**. A student or researcher who wants to run one must transcribe it into code by hand: a slow, error-prone process that is repeated across every course, replication study and software project.

Vision-language models can now read such figures; however VLMs can make mistakes, and without a way to know if the VLM made a mistake, the generated code can fail silently and reproduce undesired results. A model that misses one CNOT produces confident, syntactically valid code for the wrong circuit. In a scientific setting, an answer that is wrong and looks right is worse than no answer at all.

QuScribe addresses this in two ways:

- **Reference-free verification.** Every transcription is checked against the figure and the paper's own claims, using independent readings, a visual redraw comparison, and simulation of claims stated in the caption and text. None of these checks needs an answer key, so they work on figures that nobody has transcribed before.
- **Calibrated trust labels.** Each result is labeled:

| Label | Meaning |
|---|---|
| **VERIFIED** | All checks agree with the figure and the paper claims that it represents. |
| **FLAGGED** | A check disagrees; the code is returned with the exact discrepancy. |
| **ABSTAIN** | The figure leaves something undefined (for example, an unlabeled black box); QuScribe names what is missing instead of guessing. |

The project contributes:
- the QuScribe pipeline;
- a **hand-checked benchmark of 60 real published figures**, with reference circuits and the papers' own claims;
- a **synthetic training-data generator**, used to fine-tune an open-weight vision model;
- an evaluation harness with ablations, verifier precision/recall, and cost and latency reporting.

---

## 2. System architecture

<p align="center">
  <img src="docs/images/architecture.png" alt="QuScribe architecture: Parser, Generator, Reference-free verifier and Repair agent, ending in VERIFIED, FLAGGED or ABSTAIN" width="900">
</p>

Each stage is a separate **role** that can be served by a different model. The hybrid configuration below has a self-hosted, fine-tuned open model that reads the figure, while frontier models write, verify and repair

<p align="center">
  <img src="docs/images/hybrid_roles.png" alt="Hybrid roles: Qwen LoRA reads, Claude Sonnet writes and repairs, Sonnet (H1) or GPT-6.3 Astra (H2) verifies" width="900">
</p>

---

## 3. Components and design decisions

### 3.1 Diagram Parser: a vision-language model with a checkable output

- **Why a vision model.** Circuit figures exist as images: in PDFs, slides and textbooks, usually without machine-readable source. Reading gate positions, controls and targets depends on spatial layout, which a multimodal model can interpret directly.
- **Why OpenQASM 3 as the intermediate representation.** The parser does not write Python. It writes **OpenQASM 3**, a compact standard that can be parsed and validated more strictly for Quantum circuit representation. This separates *perception* (what the figure shows) from *code writing* (how to express it in Qiskit), so each can be checked on its own.
- **Validated generation.** Replies are parsed immediately. Invalid QASM is returned to the model with the exact error for another attempt (up to 3), and a normalizer repairs common syntax slips: version lines, includes, legacy registers, gate-name aliases.
- **Context.** The caption and nearby paper text are optional inputs. They resolve labeled boxes ("U_f denotes …"), parameter values and qubit conventions, and are switched on or off for ablations.
- **Principled abstention.** If a figure contains an undefined block, the parser answers `UNDERSPECIFIED` with the reason instead of inventing contents. The evaluation counts justified abstentions separately from errors.

### 3.2 Code Generator: exact, execution-based checking

A model converts the QASM into idiomatic Qiskit (Python). The code then runs in a sandbox with a timeout, and the resulting circuit is compared with the QASM by **unitary fidelity** (threshold 0.99) and by its **measurement map**. Code-generation mistakes are caught by these checks, and the model is prompted to try again (up to 3 times).

### 3.3 Reference-free Verifier: does the code match the figure and the paper?

| Check | What it does | Why |
|---|---|---|
| **Independent reading** | A second reading of the figure under a different instruction, compared by fidelity | Catches one-off misreadings (missed gates, swapped controls) |
| **Redraw comparison** | The generated circuit is rendered and compared to the original figure by a model | Catches structural differences a reading could share |
| **Paper claims, simulated** | Claims from the caption and text (output distributions, states, implemented gates, equivalences) are extracted and tested by simulation | Ties the code to what the authors say the circuit does |
| **Fresh reading after repair** | See 3.4 | Stops repair from gaming the checks |

Design principles:
- **Fail closed.** An error inside a check counts as a failure, never a pass.
- **Claims carry tolerances**, and above 10 qubits the comparison uses random-state fidelity instead of full unitaries.
- **Gold-claims ablation.** Hand-checked claims can replace extracted ones, which separates verifier quality from claim-extraction quality.

### 3.4 Repair Agent and the self-repair guard

When a check fails, the Repair Agent receives the specific discrepancies and proposes a corrected transcription, for up to 3 rounds. It stops early if a repair produces an equivalent circuit.

- **The problem.** Early experiments showed that **self-repair can game its own checks**: repair converges on the verifier's reading even when that reading is wrong. In one case, a 14-qubit adder passed every original check at fidelity 0.003.
- **The guard.** An answer that becomes VERIFIED *only after repair* must also match a **fresh reading made with a third strategy**: trace each vertical line and count controls. Repair never sees this reading, and it only decides the label. The guard cut wrong-but-VERIFIED answers after repair from 3 to 1.

### 3.5 Model-agnostic roles

Reading, code generation, verification and repair can each use a different provider (Anthropic, OpenAI, or any self-hosted OpenAI-compatible server such as vLLM, Ollama or MLX), model and reasoning effort.

This supports:
- **cross-family verification**, so the verifier doesn't share the reader's blind spots;
- **hybrid deployments**, where an open model reads and a frontier model checks;
- **accurate cost accounting**: per-model prices, with self-hosted calls counted but not billed.

### 3.6 Explainability

Every result includes a **Matrices view**: each gate's matrix, the running unitary and the output state. Users can follow the math step by step and check a claim such as "this circuit is a controlled-√X" by hand.

### 3.7 Evaluation harness and benchmark

- **The benchmark: 60 hand-checked figures** from 11 papers (1996–2025), each with a figure image, a reference circuit, its context, the paper's quoted claims, and provenance.
- **Ablation configurations:**
  - image only;
  - image + text;
  - reference-free repair;
  - oracle repair (upper bound);
  - gold-claims repair.
- **Metrics:**
  - accuracy and answerable accuracy;
  - VERIFIED / FLAGGED precision and recall;
  - abstentions (justified or not);
  - repairs, errors, cost and latency.

### 3.8 Synthetic data and open-weight fine-tuning

To test whether an open model can take the reading role, a **synthetic data generator** produces training figures with exact answers:
- random circuits with up to 8 wires and 25 gate types;
- paper-like structure: labeled boxes (defined, standard or undefined), inverse boxes, ancilla and idle wires, wire labels, captions and paper text;
- 5 rendering styles, plus scan artifacts;
- a **leakage filter** that drops any circuit equivalent to a benchmark reference.

**Qwen3.5-9B** was fine-tuned with LoRA on these figures:
- rank 16;
- adapters on the language layers only, with the vision tower frozen;
- answer-only loss and inference-exact prompts;
- trained on one A100.

A second training round added cases that break three shortcuts the first round learned: copying wire labels, missing ancillas, and failing around paper text.

---

## 4. Results

All results are single runs on the 60-figure benchmark. A difference of one or two items is within noise.

### 4.1 Claude Sonnet 5.5 (all roles)

| Configuration | Correct | VERIFIED | Wrong but VERIFIED |
|---|---|---|---|
| Image only | 52 | 48 | 0 |
| Image + paper text | 55 | 50 | 0 |
| + repair, with guard | **57 (95%)** | **56** | 1\* |
| Oracle repair (upper bound) | 59 | n/a | n/a |

- **Without repair, 98 of 98 VERIFIED answers were correct.**
- Guarded repair reaches 95% accuracy at roughly **3–7¢ and 15–30 s per figure**.
- \*Debnath et al. Fig. 3c, an ill-posed benchmark item.

### 4.2 Open-weight model (transcription only)

| Model | Synthetic | Real, image only | Real, with text |
|---|---|---|---|
| Qwen3.5-9B base | 0.7% | 11.7% | 8.3% |
| + LoRA (round 2) | 79.3% | 23.3% | 15.0% |

The model learns the task, but a large **domain gap** remains between rendered training figures and LaTeX-drawn paper figures.

### 4.3 Hybrid: open-weight reading, frontier verification

| Run | Roles | Correct | VERIFIED | Wrong but VERIFIED | API cost / figure |
|---|---|---|---|---|---|
| H1 | Qwen reads; Sonnet writes, verifies, repairs | 44 (73%) | 39 | 1\* | 6.8¢ |
| H2 | Qwen reads; Sonnet writes, repairs; **GPT-6.3 Astra verifies** | 44 (73%) | 37 | **0** | 10.2¢ |

- Frontier verification and repair lift the open model from **15% to 73%**.
- When Qwen's reading parsed and it didn't abstain, the pipeline was correct **44 of 46 (H1)** and **44 of 45 (H2)** times, on par with Sonnet alone.
- **A cross-family verifier let no wrong answer through** (37 of 37 VERIFIED were correct). It also flagged the ill-posed item that same-family checks had passed. That is a single item, so treat it as a case, not a rate.
- The remaining gap is the reader's **syntax**: 12–13 figures stopped on invalid QASM (miscounted wires, invented gate names) before repair could act.

---

## 5. Limitations

- **Small evaluation.** 60 figures with one run each; differences of a few items are not significant.
- **Shared blind spots.** When one model reads and verifies, a shared misreading can pass. Cross-family verification mitigates this but costs more.
- **Open-model syntax.** The fine-tuned reader often miscounts wires on figures larger than its training data, and invalid QASM currently ends the run.
- **Scope.** Static circuits of up to about 10 qubits; no mid-circuit measurement with classical feed-forward; symbolic angles need values from the text.
- **Cost.** The hybrid isn't cheaper than a frontier model alone, because frontier models still do most of the work. Its value is that verification stays reliable whoever reads.

---

## 6. Future work

- **Recover failed readings.** Hand unparseable readings to the repair model instead of stopping.
- **Constrained decoding.** Use an OpenQASM 3 grammar to make invalid syntax impossible at generation time.
- **Better training data:**
  - LaTeX-rendered (quantikz/Qcircuit) figures with more wires;
  - examples of correcting an answer after a parser error;
  - verifier-filtered pseudo-labels from non-benchmark arXiv figures.
- **Larger, repeated evaluation**, with variance reported.
- **Cross-family verification by default.**
- **Vision: PDF in, code out.** Find every circuit figure in a paper automatically, and export it to Qiskit, Cirq or PennyLane.

---

## 7. Setup and installation

**Requirements:**
- Python ≥ 3.10.
- An Anthropic and/or OpenAI API key for hosted models.
- Optional: an NVIDIA GPU (CUDA 13) for serving the fine-tuned model with vLLM, or Apple silicon with MLX.

```bash
git clone <repository-url> && cd quscribe
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q          # 144 tests
```

API keys are read from environment variables only; never store them in files:

```bash
export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...
```

**GPU setup** (for the open-weight model; tested on RunPod and Google Colab A100s):

```bash
bash tools/finetune/gpu/setup_gpu.sh                      # venv, vLLM, base Qwen3.5-9B
python tools/finetune/gpu/merge_lora.py --model models/qwen3.5-9b \
    --adapter <adapter_dir> --output models/qwen3.5-9b-lora
bash tools/finetune/gpu/serve_vllm.sh models/qwen3.5-9b-lora qwen-lora 8001
```

On Google Colab, run `unset UV_SYSTEM_PYTHON` before `setup_gpu.sh`, and set `MPLBACKEND=Agg` for commands started from notebook cells.

---

## 8. Usage

**Convert a single figure:**

```bash
quscribe convert figure.png --caption "Fig. 2: Preparing a GHZ state." \
    --paper-text-file passages.txt \
    --provider anthropic --model claude-sonnet-5-5 --max-output-tokens 16000
```

This writes `circuit.py`, `circuit.qasm`, `matrices.md` and `result.json` to `quscribe_output/`. The exit code is 0 when the result is VERIFIED.

**Inspect the math:**

```bash
quscribe matrices quscribe_output/circuit.qasm --input 000
```

**Web application:**

```bash
quscribe app --provider anthropic --model claude-sonnet-5-5 --max-output-tokens 16000 \
    --price claude-sonnet-5-5=2,10 --price gpt-6.3-astra=8,40
```

The app has tabs for the code, the verification report (every paper claim tested), the matrices, and cost and time per model. Its model menus include Claude, GPT and Qwen (vLLM/Ollama) presets.

**Assign models to roles:**

| Role | Flags (each falls back to the reading model) |
|---|---|
| Reading | `--provider --model --base-url --effort` |
| Code generation | `--generator-provider --generator-model --generator-base-url --generator-effort` |
| Verification | `--verifier-provider --verifier-model --verifier-base-url --verifier-effort` |
| Repair | `--repair-provider --repair-model --repair-base-url --repair-effort` |

**Run the benchmark** (example: the H2 hybrid):

```bash
quscribe evaluate --manifest manifests/real.jsonl --configurations reference_free_repair \
    --provider ollama --model qwen-lora --base-url http://localhost:8001/v1 \
    --generator-provider anthropic --generator-model claude-sonnet-5-5 \
    --repair-provider anthropic --repair-model claude-sonnet-5-5 \
    --verifier-provider openai --verifier-model gpt-6.3-astra --verifier-effort medium \
    --price claude-sonnet-5-5=2,10 --price gpt-6.3-astra=8,40 --max-output-tokens 16000
```

- **Configurations:** `image_only`, `image_and_text`, `reference_free_repair`, `oracle_repair`, `gold_claims_repair`.
- **Outputs:** `evaluation_report.json` and `.md`, with per-item QASM, check statuses, discrepancies and per-model token usage.
- **Hybrid runs on a GPU machine:** `tools/finetune/gpu/run_hybrid_evals.sh`. Run a smoke test first with `MAX_ITEMS=3`.

**Generate synthetic training data:**

```bash
python tools/finetune/make_training_data.py --output data/finetune --count 3000 \
    --exclude data/real data/dev
```

---

## 9. Repository structure

```
quscribe/
  components/      parser, code generator, repair agent, verification (structural and behavioral checks)
  core/            QASM handling and normalizer, rendering, circuit analysis, matrix trace, usage and pricing
  llm/             provider-independent model layer and validated generation
  pipeline/        settings, builder, orchestrator
  evaluation/      dataset, synthetic generator, experiment runner, metrics, gold claims
  app/             Gradio web application
  cli.py           the `quscribe` command-line interface
tools/finetune/    training-data generator, quick evaluation, GPU training and serving scripts
tools/realset/     arXiv harvesting, LaTeX-circuit conversion, labelled-box survey
manifests/         benchmark manifests (real.jsonl: all 60 figures; core.jsonl: 18-figure subset)
data/real/         the real-figure benchmark and its specification
tests/             pytest suite
docs/              architecture diagrams
```

---

## 10. Data, licensing and acknowledgements

- **Benchmark images.** Only the **7 figures from CC BY papers** are redistributed. The other 53 are listed with full provenance; obtain them from the cited papers.
- **Annotations.** Reference circuits, claims and metadata are original work.
- **Leakage.** No benchmark paper's own block definitions appear in prompts or training data.
- **Base model.** Qwen3.5-9B is released under Apache-2.0. The LoRA adapter is a derivative and is shared under the same terms.
- **Built with:** Qiskit, OpenQASM 3, vLLM, PEFT, Gradio, and the Anthropic and OpenAI APIs.

**License:** <!-- add a LICENSE file (e.g. MIT) and name it here -->
