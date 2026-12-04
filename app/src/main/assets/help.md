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
  - Drives the interactive **Train & Test**, **Validation**, and **Inference** UI automatically:
    - `task`: `"text_generation"`, `"image_vision"`, `"audio_spectrum"`, or `"tabular_classification"`
    - `model`: `architecture`, `input_dim`, `hidden_dim`, `output_dim`, `vocab`, `class_labels`, `feature_names`, `feature_min` / `feature_max`, `target_backend`
    - `training`: `dataset`, `epochs`, `batch_size`, `learning_rate`
    - `validation`: `dataset`, `target_accuracy`, `max_eval_samples`
    - `inference`: `default_mode`, `top_k`, `confidence_threshold`, plus task-specific keys (`temperature`, `max_tokens`, `seed_prompt` / `image_scale`, `color_mode`, `sample_interval_ms` / `audio_gain`, `sample_rate_hz`, `frame_size`)
  - Clicking **Apply** on a `.json` or `.yaml` config syncs hyperparameters and inference controls immediately and rebuilds a matching trainable `ET12` `.pte` if model dimensions changed.

- **`scripts/` (`.py`, `.txt`, `.md`)**
  - `preprocess_data.py`: Converts `../datasets/sentences_train.csv` into an explicit numeric CSV `../datasets/char_windows_train.csv`.
  - `export_vulkan.py`: Defines the PyTorch module (`nn.Linear`) and lowers via `torch.export` + `VulkanPartitioner`.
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

## 4. Quick Workflow Recipe

1. **Configure**: Edit `configs/pipeline_config.json` (or `.yaml`) to declare your `task`, `model`, `training`, `validation`, and `inference` parameters—UI controls adapt automatically.
2. **Prepare Dataset**: Add CSV data in `datasets/` (or ask the **AI Assistant FAB** to generate/augment datasets matching your config).
3. **Train On-Device**: Open **Train & Test**, adjust epochs, learning rate, batch size, or validation target directly, and tap **Train On-Device**.
4. **Validate**: Tap **Evaluate Set** against your held-out validation CSV and config target accuracy.
5. **Run Inference**: Open **Inference**—input controls, labels, top-K outputs, camera/audio/sequence parameters all adapt live to your active config!

