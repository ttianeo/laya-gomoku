<div align="center">

# laya-gomoku

**A 15×15 Gomoku desktop app powered by the [laya](https://pypi.org/project/laya/) System 1 decision model and fast pattern heuristics.**

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![laya >=0.3.5](https://img.shields.io/badge/laya-%3E%3D0.3.5-0F766E.svg)](https://pypi.org/project/laya/)
[![Model: laya-multilingual](https://img.shields.io/badge/Hugging%20Face-laya--multilingual-FFD21E.svg?logo=huggingface&logoColor=black)](https://huggingface.co/convaiinnovations/laya-multilingual)

[Features](#features) · [Quick Start](#quick-start) · [Usage](#usage) · [How It Works](#how-it-works) · [Configuration](#configuration) · [Project Structure](#project-structure) · [License](#license)

</div>

---

**laya-gomoku** pairs a fast, single-forward-pass decision model ([`convaiinnovations/laya-multilingual`](https://huggingface.co/convaiinnovations/laya-multilingual)) with lightweight Gomoku pattern heuristics inside a responsive `tkinter` GUI.

Instead of relying on slow tree search such as minimax or alpha-beta pruning (*System 2* deliberation), every AI move is computed in the spirit of *System 1* intuition: **one batched forward pass fused with a tactical heuristic**. When the model is unavailable or offline mode is enabled, the engine degrades seamlessly to pure heuristics so the game always remains playable.

## Features

- **Standard 15×15 Gomoku** — Black moves first; connect five or more stones horizontally, vertically, or diagonally to win (overlines count as wins); a full board ends in a draw.
- **System 1 Hybrid AI** — Combines `laya`'s policy priors with tactical pattern evaluation, while enforcing immediate winning moves and forced blocks.
- **Parallel Threat Assessment** — Evaluates both move selection (`choice`) and immediate danger (`noul`) in a single forward pass.
- **Two Game Modes** — Play as Black against the AI (**Player vs. AI**) or watch two AI agents play automatically (**AI vs. AI**).
- **Responsive Desktop GUI** — Built with `tkinter` featuring grid coordinates (`A`–`O`, `1`–`15`), star points, last-move marker, winning-line highlight, and win/draw dialogs.
- **Non-Blocking Inference** — Runs AI computation on a daemon worker thread over a read-only board snapshot and discards stale results via a generation counter on restart.
- **Graceful Offline Fallback** — Works completely offline via `GOMOKU_OFFLINE=1` or automatically whenever the model cannot be loaded.

## Requirements

- **Python 3.12+** with `tkinter` included (bundled by default in official Python installers and `python-build-standalone` builds).
- **`laya >= 0.3.5`** (automatically installs transitive dependencies such as `torch`, `transformers`, `numpy`, and `huggingface-hub`).
- **Disk & Network (first run only)** — The default model (`convaiinnovations/laya-multilingual`, several hundred MB) is downloaded automatically from Hugging Face on first AI move and cached locally thereafter.

## Quick Start

### Using `uv` (recommended)

This repository includes a `uv.lock` file for reproducible installs:

```bash
git clone https://github.com/ttianeo/laya-gomoku.git
cd laya-gomoku

uv sync
uv run gomoku.py
```

### Using `pip`

```bash
git clone https://github.com/ttianeo/laya-gomoku.git
cd laya-gomoku

pip install "laya>=0.3.5"
python gomoku.py
```

### Play Offline (No Model Download)

Skip loading the `laya` model and play immediately with the pure heuristic AI:

```bash
GOMOKU_OFFLINE=1 uv run gomoku.py
# or
GOMOKU_OFFLINE=1 python gomoku.py
```

### Run the Minimal `laya` Example

`main.py` demonstrates the standalone `laya.load(...)` and `agent.predict(state, questions)` API on a multilingual ticket-routing task:

```bash
uv run main.py
```

## Usage

| Control / Feature | Description |
| --- | --- |
| **Mode selector** | Switch between **Player vs. AI** (you play Black) and **AI vs. AI** (automated self-play). Switching modes restarts the board. |
| **Board click** | In Player vs. AI mode, click any empty intersection to place a Black stone. Clicks outside the snap threshold (`0.45 × cell`) are ignored. |
| **Restart** | Clears the board, invalidates any in-flight AI worker result, and starts a fresh game in the active mode. |
| **Quit** | Closes the application window. |
| **Status bar** | Displays whose turn it is, the AI's last move coordinate, its decision mode (opening center, immediate win, block threat, model + heuristic, or pure heuristic), model confidence, and threat index. |
| **End-of-game feedback** | Highlights the winning five-in-a-row line in red and opens a win/draw message dialog. |

> **Note:** The current GUI widget text inside [`gomoku.py`](gomoku.py) is localized in Chinese, while board coordinates use standard alphanumeric notation (`A`–`O`, `1`–`15`).

## How It Works

### Decision Pipeline

```mermaid
flowchart LR
    A["Board Snapshot"] --> B["Neighbor Filter (radius ≤ 2)"]
    B --> C{"Opening or Forced?"}
    C -- "Empty board" --> M1["Center (H8)"]
    C -- "Immediate win" --> M2["Play Winning Move"]
    C -- "Opponent threat" --> M3["Block Threat"]
    C -- "Normal position" --> D["Top 20 by Heuristic"]
    D --> E["laya.predict() (choice + noul)"]
    E --> F["0.60 × heuristic + 0.40 × prior"]
    F --> M4["Selected Move"]
```

### `laya` Input / Output Mapping

[`main.py`](main.py) demonstrates the core `laya` interface: `state` (context) + `questions` (structured schema) → `answers` (probabilities and metadata). [`gomoku.py`](gomoku.py) maps Gomoku directly onto that same contract:

| `laya` Field | Gomoku Mapping |
| --- | --- |
| `state` | Compact dictionary produced by `Board.to_state()`: game description (`game`), active player (`to_move`), and up to the **48 most recent moves** in `stones_newest_first` (e.g., `"b:H8"`, `"w:I8"`), ordered newest-first to preserve recent context under the model's `max_len=512` token limit. |
| `questions["move"]` (`choice`) | Top `CAND_LIMIT` (20) empty intersections within Chebyshev distance `CAND_RADIUS` (2) of existing stones, pre-ranked by heuristic score and labeled concisely (`A1`–`O15`) to fit within the option token budget. |
| `questions["danger"]` (`noul`) | Auxiliary question asking whether the side to move faces an immediate five-in-a-row threat. Batched into the **same forward pass** as `move` for status-bar display. |
| `answers["move"]["probabilities"]` | Per-candidate probabilities (re-normalized across the submitted labels) used as the AI policy prior. |
| `answers["move"]["confidence"]` | Normalized entropy confidence (`0`–`1`), displayed in the status bar. |
| `answers["danger"]["noul"]` | Threat probability score, displayed in the status bar. |

### Three-Stage Decision Fusion (`System1Agent.decide`)

1. **Opening & Immediate Win** — Plays center (`H8`) on an empty board. Otherwise, if any candidate immediately completes five in a row (`score >= 10,000,000`), it plays it unconditionally.
2. **Forced Block** — If the opponent has an immediate winning point, it blocks unconditionally (breaking ties by combined heuristic score).
3. **Hybrid Scoring** — For all other positions, each candidate `p` is scored as:

   ```text
   total(p) = (1 - w) * h(p) + w * prior(p)
   ```

   where `h(p) = evaluate_point(p) / max_heuristic_score` is normalized to `[0, 1]`, `prior(p)` is the re-normalized `laya` probability (`0.0` if outside the top 20 candidates), and `w = MODEL_WEIGHT = 0.40`. If the model is offline, unavailable, or raises an error, `w` falls back to `0.0`.

<details>
<summary><strong>Heuristic Pattern Weights</strong></summary>

Each empty candidate is scored as `attack + 0.85 * defend` across all four line axes (horizontal, vertical, and both diagonals). Each axis looks up `(consecutive_stones, open_ends)` in `PATTERN_SCORE`:

| Stones | Open Ends | Score | Pattern |
| :---: | :---: | ---: | --- |
| 5 | 0 / 1 / 2 | `10,000,000` | Five in a row (Win) |
| 4 | 2 | `500,000` | Open four |
| 4 | 1 | `60,000` | Closed four |
| 3 | 2 | `9,000` | Open three |
| 3 | 1 | `1,000` | Closed three |
| 2 | 2 | `350` | Open two |
| 2 | 1 | `60` | Closed two |
| 1 | 2 | `25` | Open one |
| 1 | 1 | `5` | Closed one |
| 1–4 | 0 | `0` | Blocked line |

</details>

## Configuration

Behavior can be customized via environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `GOMOKU_OFFLINE` | *(unset)* | Set to `1` to skip model loading and run strictly with the heuristic AI. |
| `LAYA_GOMOKU_MODEL` | `convaiinnovations/laya-multilingual` | Override the Hugging Face model ID, or pass a path to a local model directory. |
| `HF_TOKEN` | *(unset)* | Hugging Face access token for authenticated or rate-limited downloads. |

**Example (using a local model directory):**

```bash
LAYA_GOMOKU_MODEL=/path/to/local/model uv run gomoku.py
```

## Project Structure

```text
laya-gomoku/
├── gomoku.py          # Complete app: rules engine, heuristics, System 1 agent, and tkinter GUI
├── main.py            # Minimal standalone laya System 1 example (multilingual routing)
├── pyproject.toml     # Project metadata and dependencies
├── uv.lock            # Locked dependency versions for uv
├── .python-version    # Pinned Python version (3.12)
├── LICENSE            # MIT + NO CLAUDE License (MITNC-1.0)
└── README.md          # Project documentation
```

Internally, [`gomoku.py`](gomoku.py) is organized into four self-contained sections:

1. **`Board`** — Pure rule engine: move placement, five-in-a-row detection, Chebyshev neighborhood candidate generation, thread-safe cloning, and `to_state()` serialization.
2. **Heuristic Evaluator** — `_line_stats`, `point_score`, and `evaluate_point` for pattern scoring, candidate pre-screening, and offline fallback.
3. **`System1Agent`** — Lazy thread-safe model loading, batched `choice` + `noul` inference (`_model_prior`), and three-stage move selection (`decide`).
4. **`GomokuGUI`** — `tkinter` canvas rendering, Player vs. AI / AI vs. AI flow control, background worker thread dispatch, and end-of-game dialogs.

## Troubleshooting

- **`ModuleNotFoundError: No module named 'tkinter'`** — On Debian/Ubuntu, install the system Tk package (e.g., `sudo apt-get install python3-tk`), or use a Python distribution that bundles Tk (such as the official installer or `uv`-managed Python).
- **Slow first move or download failure** — The default model is downloaded on the first AI turn. Set `HF_TOKEN` if Hugging Face rate-limits downloads, use `LAYA_GOMOKU_MODEL` to point to a local copy, or run with `GOMOKU_OFFLINE=1` to play immediately without downloading.

## License

This project is released under the **MIT + NO CLAUDE License (`MITNC-1.0`)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`).

It is a **source-available** variant derived from the MIT License that grants MIT-style permissions to everyone **except** Anthropic, PBC, its affiliates, and covered systems/uses (including training, evaluation, crawling, and scraping), with an express reservation of text-and-data-mining rights. Because it excludes a specific organization, it is **not** an OSI-approved open-source license (OSD §5).

See the full text in [`LICENSE`](LICENSE). Reference specification: [`the-shop/mitnc`](https://github.com/the-shop/mitnc).
