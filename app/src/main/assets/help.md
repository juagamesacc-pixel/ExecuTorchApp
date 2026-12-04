# ExecuLab ML Baking & Project Recipe Guide

Welcome to **ExecuLab** — your self-contained on-device ML & ExecuTorch studio.
Every project lives in its own isolated folder at `/storage/emulated/0/ExecuLab/<project_name>/`.

---

## 1. Project Folder Map & What Each Edit Does

- **`datasets/` (`.csv`)**
  - Holds tabular training, validation, and batch-test datasets.
  - Standard format: header row (`f0,f1,...,fn,label`), numeric features in columns `0..n-1`, integer class index (`0..classes-1`) in the last column.
  - Editing & saving a `.csv` immediately updates the datasets selectable in **Train & Test** and **Inference -> Batch**.

- **`configs/` (`.json`, `.yaml`)**
  - Defines model topology (`input_dim`, `hidden_dim`, `output_dim`, `target_backend`), SGD hyperparameters (`epochs`, `batch_size`, `learning_rate`), and remote export host (`remote_export.host`).
  - Clicking **Apply** on a `.json` config syncs hyperparameters to **Train & Test**, switches backend preference, and **automatically builds a matching trainable `ET12` `.pte` model** if your configured dimensions changed.

- **`scripts/` (`.py`, `.txt`, `.md`)**
  - Contains dataset preprocessors (e.g. `preprocess_data.py`), PyTorch `nn.Module` architectures, and `torch.export` + `VulkanPartitioner` lowering scripts (`export_vulkan.py`).
  - **Run**: Executes inside the script's real directory via Chaquopy Python 3.11 (so `../datasets/...` resolves naturally) and refreshes workspace files when scripts output new CSVs.
  - **Export .pte**: Uses AST inspection to build a matching trainable `ET12` `.pte` on-device (or lowers via your configured Remote PyTorch Export Bridge if online).

- **`models/` (`.pte`, `.bin`, `.onnx`, `.tflite`)**
  - **ET12 models**: Built with ExecuLab's trainable tensor container. Supports real on-device C++17 mini-batch Momentum SGD (forward pass, cross-entropy loss, backpropagation, L2 weight decay) and automatically saves learned weights back into the `.pte` file after training completes.
  - **FlatBuffer AOT `.pte` models**: Compiled inference-only modules (read-only metadata & layer inspection + forward inference).

- **`checkpoints/` (`.pte`)**
  - Snapshots saved manually during training via **Checkpoint** in **Train & Test**.

- **`.execulab/chat_assistant.db`**
  - Project-scoped SQLite database storing persistent AI Assistant chat sessions and messages exclusively for this project.

---

## 2. Short Path Constants (Scripts & Configs)

Write short aliases anywhere in Python scripts or JSON/YAML configs:
- `/sdcard/` -> `/storage/emulated/0/`
- `/ex/` -> `/storage/emulated/0/ExecuLab/`
- `/proj/` -> Active project directory
- `/project1/`, `/project2/`, `/<name>/` -> That project's folder inside `ExecuLab/`
- `../` -> Parent directory relative to the active file (e.g., `../datasets/iris_train.csv` from `scripts/`)

Tap **Paths** in the code editor bar to insert constants at the cursor or tap **Expand** to materialize full paths inline.

---

## 3. Recommended ML Baking Recipe

1. **Prepare Data**: Create or inspect `datasets/iris_train.csv` (or ask the **AI Assistant FAB** to generate/append rows matching your schema).
2. **Preprocess (Optional)**: Run `scripts/preprocess_data.py` to z-score normalize features into `../datasets/iris_train_norm.csv`.
3. **Configure Topology**: Adjust `configs/pipeline_config.json` (`input_dim`, `hidden_dim`, `output_dim`, `epochs`, `learning_rate`) and tap **Apply** — or define `nn.Linear` layers in Python and tap **Export .pte**.
4. **Train & Validate**: Open **Train & Test**, pick your `.pte` and `.csv`, tap **Start Training**, then tap **Run Validation**.
5. **Test Live Inference**: Open **Inference** to test single tensor sliders, batch CSV evaluation, camera input, or microphone energy bands.
