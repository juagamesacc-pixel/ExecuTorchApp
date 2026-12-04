# ExecuLab ML Baking & Generative Project Guide

Welcome to **ExecuLab** — your self-contained on-device ML & ExecuTorch studio.
Every project lives in its own isolated folder at `/storage/emulated/0/ExecuLab/<project_name>/`.

---

## 1. Built-in `project1`: Character-by-Character Generative Model (`CharLM`)

`project1` is configured out-of-the-box as a **real autoregressive character-level language model** that learns directly from sentences on your phone and generates text letter-by-letter.

- **Vocabulary (30 tokens)**: space (`' '`), lowercase `'a'..'z'`, `'.'`, `','`, and end-of-sentence `'\n'`.
- **Context Window**: Last `4` characters one-hot encoded (`4 × 30 = 120` input features).
- **Neural Architecture (`charlm_generator.pte`)**:
  `Linear(120 -> 64) -> ReLU -> Linear(64 -> 30) -> Softmax` (9,694 trainable parameters).

---

## 2. Project Folder Map & What Each Edit Does

- **`datasets/` (`.csv`, `.txt`)**
  - Holds sentence corpora such as `sentences_train.csv` and `sentences_val.csv` (or numeric tabular CSVs in custom projects).
  - Add or edit sentences in `sentences_train.csv` directly or via the **AI Assistant FAB** (e.g., *"Add 15 new science sentences to sentences_train.csv"*).
  - During training or validation, ExecuLab automatically converts sentence corpora into sliding 4-character windows for the native C++17 trainer.

- **`configs/` (`.json`, `.yaml`)**
  - Defines model topology (`input_dim`, `hidden_dim`, `output_dim`, `target_backend`), SGD hyperparameters (`epochs`, `batch_size`, `learning_rate`), and remote export host.
  - Clicking **Apply** on a `.json` config syncs hyperparameters to **Train & Test** and rebuilds a matching trainable `ET12` `.pte` if dimensions changed.

- **`scripts/` (`.py`, `.txt`, `.md`)**
  - `preprocess_data.py`: Converts `../datasets/sentences_train.csv` into an explicit numeric CSV `../datasets/char_windows_train.csv`.
  - `export_vulkan.py`: Defines `CharLMGenerator` (`nn.Linear`) and lowers via `torch.export` + `VulkanPartitioner`.
  - **Run**: Executes inside the script's directory via Chaquopy Python 3.11 (so `../datasets/...` works seamlessly).
  - **Export .pte**: Uses AST inspection to build a matching trainable `ET12` `.pte` on-device (or via your configured Remote PyTorch Export Bridge).

- **`models/` & `checkpoints/` (`.pte`)**
  - **`ET12` models**: Trainable on-device binaries. C++17 mini-batch Momentum SGD updates weights and persists them straight back into `.pte` when training completes.

- **`.execulab/chat_assistant.db`**
  - Project-scoped SQLite database storing persistent AI Assistant chat sessions exclusively for this project.

---

## 3. Short Path Constants (Scripts & Configs)

- `/sdcard/` -> `/storage/emulated/0/`
- `/ex/` -> `/storage/emulated/0/ExecuLab/`
- `/proj/` -> Active project directory
- `/project1/`, `/project2/`, `/<name>/` -> That project's folder inside `ExecuLab/`
- `../` -> Parent directory relative to the active file (e.g., `../datasets/sentences_train.csv` from `scripts/`)

---

## 4. Generative ML Baking Recipe

1. **Edit Sentences**: Inspect or expand `datasets/sentences_train.csv` (or ask the **AI Assistant FAB** to add sentences or create `sentences_val.csv`).
2. **Preprocess (Optional)**: Open `scripts/preprocess_data.py` and tap **Run** to inspect the encoded sliding character windows.
3. **Train On-Device**: Open **Train & Test**, verify `charlm_generator.pte` and `sentences_train.csv` are selected, and tap **Train On-Device** (~1 second for 35 epochs). Watch loss drop from `~3.4` to `< 0.5`!
4. **Validate Perplexity/Accuracy**: Tap **Evaluate Set** on `sentences_val.csv`.
5. **Generate Letter-by-Letter**: Open **Inference -> Text Gen**, enter a prompt seed like `"tiny neural "` or `"hello "`, pick temperature (`Greedy` or `0.35`), and tap **Generate Letters** to watch ExecuTorch sample character-by-character live!
