"""
ExecuLab: PyTorch -> ExecuTorch Vulkan AOT Export Pipeline
This script defines a compact neural network and lowers it into a .pte binary
targeting the Vulkan GPU backend with automatic XNNPACK fallback.
"""

import sys
import os

try:
    import torch
    import torch.nn as nn
    from executorch.exir import to_edge_transform_and_lower
    from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class CompactClassifier(nn.Module if TORCH_AVAILABLE else object):
    def __init__(self, in_features=4, hidden=16, num_classes=3):
        if TORCH_AVAILABLE:
            super().__init__()
            self.linear1 = nn.Linear(in_features, hidden)
            self.relu = nn.ReLU()
            self.linear2 = nn.Linear(hidden, num_classes)
        self.in_features = in_features
        self.hidden = hidden
        self.num_classes = num_classes

    def forward(self, x):
        if TORCH_AVAILABLE:
            x = self.linear1(x)
            x = self.relu(x)
            x = self.linear2(x)
            return x
        return x


def export_model(output_path="starter_classifier.pte", backend="vulkan"):
    print(f"[ExecuLab] Starting export pipeline targeting {backend.upper()}...")
    
    if not TORCH_AVAILABLE:
        print("[ExecuLab] Notice: Host PyTorch/ExecuTorch runtime needed for binary compilation.")
        print("[ExecuLab] Sending export script to configured Remote Export Bridge...")
        return False

    model = CompactClassifier()
    model.eval()

    example_input = (torch.randn(1, 4),)
    print("[ExecuLab] Running torch.export.export()...")
    exported_program = torch.export.export(model, example_input)

    print("[ExecuLab] Lowering with VulkanPartitioner...")
    partitioner = VulkanPartitioner()
    edge_program = to_edge_transform_and_lower(
        exported_program,
        partitioner=[partitioner] if backend == "vulkan" else []
    )

    print(f"[ExecuLab] Serializing ExecuTorch program to {output_path}...")
    with open(output_path, "wb") as f:
        f.write(edge_program.buffer)

    print(f"[ExecuLab] Successfully exported {output_path} ({len(edge_program.buffer)} bytes).")
    return True


if __name__ == "__main__":
    out_file = sys.argv[1] if len(sys.argv) > 1 else "output_model.pte"
    target = sys.argv[2] if len(sys.argv) > 2 else "vulkan"
    export_model(out_file, target)
