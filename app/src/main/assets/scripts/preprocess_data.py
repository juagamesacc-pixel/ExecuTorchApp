"""
ExecuLab: Tabular CSV Dataset Normalizer
Preprocesses CSV features with z-score standardization for fast SGD convergence.
"""

import sys
import csv
import math

def normalize_csv(input_csv, output_csv):
    print(f"[ExecuLab] Loading {input_csv}...")
    with open(input_csv, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [row for row in reader if row]

    num_features = len(header) - 1
    data = []
    labels = []
    for r in rows:
        data.append([float(x) for x in r[:num_features]])
        labels.append(r[-1])

    # Compute means and stds
    means = [0.0] * num_features
    stds = [0.0] * num_features
    N = len(data)

    for i in range(num_features):
        col = [row[i] for row in data]
        means[i] = sum(col) / N
        var = sum((x - means[i]) ** 2 for x in col) / N
        stds[i] = math.sqrt(var) if var > 1e-6 else 1.0

    print(f"[ExecuLab] Computed feature means: {means}")
    print(f"[ExecuLab] Computed feature stds: {stds}")

    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(N):
            norm_features = [round((data[i][j] - means[j]) / stds[j], 4) for j in range(num_features)]
            writer.writerow(norm_features + [labels[i]])

    print(f"[ExecuLab] Saved normalized dataset to {output_csv}")

if __name__ == '__main__':
    in_path = sys.argv[1] if len(sys.argv) > 1 else '../datasets/iris_train.csv'
    out_path = sys.argv[2] if len(sys.argv) > 2 else '../datasets/iris_train_norm.csv'
    normalize_csv(in_path, out_path)
