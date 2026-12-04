"""
ExecuLab: PyTorch -> ExecuTorch CharLM Sentence Generator Export Pipeline
Defines a character-level generative neural network taking 4-char one-hot
context windows (4 x 30 = 120 dims) and predicting probabilities over the next
character token (30 dims: space, a-z, '.', ',', newline).
"""

import sys

try:
    import torch
    import torch.nn as nn
    from executorch.exir import to_edge_transform_and_lower
    from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class CharLMGenerator(nn.Module if TORCH_AVAILABLE else object):
    def __init__(self, context_vocab_dim=120, hidden_dim=64, vocab_size=30):
        if TORCH_AVAILABLE:
            super().__init__()
            self.linear1 = nn.Linear(context_vocab_dim, hidden_dim)
            self.relu = nn.ReLU()
            self.linear2 = nn.Linear(hidden_dim, vocab_size)
        self.context_vocab_dim = context_vocab_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size

    def forward(self, x):
        if TORCH_AVAILABLE:
            h = self.relu(self.linear1(x))
            return self.linear2(h)
        return x


def export_model(output_path="charlm_generator.pte", backend="vulkan"):
    print(f"[ExecuLab] Exporting CharLMGenerator [120 -> 64 -> 30] for {backend.upper()}...")

    if not TORCH_AVAILABLE:
        print("[ExecuLab] Host PyTorch/ExecuTorch runtime unavailable; routing to Remote Bridge / Local ET12 builder...")
        return False

    model = CharLMGenerator().eval()
    example_input = (torch.randn(1, 120),)

    print("[ExecuLab] Tracing forward graph with torch.export.export()...")
    exported_program = torch.export.export(model, example_input)

    print("[ExecuLab] Lowering with VulkanPartitioner...")
    partitioner = VulkanPartitioner()
    edge_program = to_edge_transform_and_lower(
        exported_program,
        partitioner=[partitioner] if backend == "vulkan" else []
    )

    with open(output_path, "wb") as f:
        f.write(edge_program.buffer)

    print(f"[ExecuLab] Serialized {output_path} ({len(edge_program.buffer)} bytes).")
    return True


if __name__ == "__main__":
    out_file = sys.argv[1] if len(sys.argv) > 1 else "../models/charlm_generator.pte"
    target = sys.argv[2] if len(sys.argv) > 2 else "vulkan"
    export_model(out_file, target)
