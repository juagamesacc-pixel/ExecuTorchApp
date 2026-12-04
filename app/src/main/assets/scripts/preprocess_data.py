"""
ExecuLab: Sentence Corpus -> Sliding Character Window Encoder
Converts human-readable sentences into 4-character one-hot context windows
matching the CharLM [120 -> 64 -> 30] generative graph.
"""

import csv
import sys

VOCAB = " abcdefghijklmnopqrstuvwxyz.,\n"
STOI = {ch: idx for idx, ch in enumerate(VOCAB)}
CONTEXT_LEN = 4
VOCAB_SIZE = len(VOCAB)


def clean_sentence(text):
    out = []
    last_space = False
    for ch in text.lower():
        if ch not in STOI:
            if ch in ("\t", "\r"):
                ch = " "
            else:
                continue
        if ch == " ":
            if not last_space:
                out.append(" ")
            last_space = True
        else:
            out.append(ch)
            last_space = False
    return "".join(out).strip()


def encode_sentences(input_path, output_path):
    print(f"[ExecuLab] Reading sentence corpus: {input_path}")
    sentences = []
    with open(input_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    if not lines:
        print("[ExecuLab] Empty corpus; nothing to encode.")
        return

    first_lower = lines[0].lower()
    is_csv = first_lower == "sentence" or first_lower.startswith("sentence,") or first_lower.startswith("text,")

    if is_csv:
        reader = csv.reader(lines)
        header = next(reader, None)
        for row in reader:
            if row and row[0].strip():
                sentences.append(row[0].strip())
    else:
        sentences = lines

    in_dim = CONTEXT_LEN * VOCAB_SIZE
    header = [f"f{i}" for i in range(in_dim)] + ["target_char_id"]
    total_windows = 0
    unique_chars = set()

    with open(output_path, "w", newline="", encoding="utf-8") as out_f:
        writer = csv.writer(out_f)
        writer.writerow(header)

        for raw in sentences:
            cleaned = clean_sentence(raw)
            if not cleaned:
                continue
            unique_chars.update(cleaned)
            padded = (" " * CONTEXT_LEN) + cleaned + "\n"
            for i in range(CONTEXT_LEN, len(padded)):
                target_id = STOI.get(padded[i])
                if target_id is None:
                    continue
                vec = [0] * in_dim
                for pos, ch in enumerate(padded[i - CONTEXT_LEN:i]):
                    vec[pos * VOCAB_SIZE + STOI[ch]] = 1
                writer.writerow(vec + [target_id])
                total_windows += 1

    print(f"[ExecuLab] Encoded {len(sentences)} sentences -> {total_windows} sliding char windows")
    print(f"[ExecuLab] Vocab size: {VOCAB_SIZE} chars | Active symbols: {len(unique_chars)}")
    print(f"[ExecuLab] Saved window dataset to: {output_path}")


if __name__ == "__main__":
    in_path = sys.argv[1] if len(sys.argv) > 1 else "../datasets/sentences_train.csv"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "../datasets/char_windows_train.csv"
    encode_sentences(in_path, out_path)
