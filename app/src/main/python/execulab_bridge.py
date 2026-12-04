import ast
import contextlib
import io
import json
import sys


def validate_python_ast(source: str) -> str:
    """Parse Python script using CPython's real ast.parse() and extract model/export metadata."""
    try:
        tree = ast.parse(source)
        classes = [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
        funcs = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)

        has_torch_export = "torch.export" in source or "to_edge_transform_and_lower" in source
        has_vulkan = "VulkanPartitioner" in source
        return json.dumps({
            "valid": True,
            "line": -1,
            "message": f"Python {sys.version.split()[0]} AST valid • {len(classes)} class(es), {len(funcs)} fn(s)",
            "classes": classes,
            "functions": funcs,
            "imports": imports,
            "hasTorchExport": has_torch_export,
            "hasVulkanPartitioner": has_vulkan,
        })
    except SyntaxError as exc:
        return json.dumps({
            "valid": False,
            "line": exc.lineno or 1,
            "message": f"SyntaxError (line {exc.lineno or 1}): {exc.msg}",
        })
    except Exception as exc:
        return json.dumps({
            "valid": False,
            "line": 1,
            "message": f"AST Error: {exc}",
        })


def inspect_architecture_dims(source: str) -> str:
    """Inspect Linear(in_features, out_features) or constructor defaults in Python model scripts."""
    in_dim = 4
    hid_dim = 16
    out_dim = 3
    try:
        tree = ast.parse(source)
        linear_dims = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func_name = ""
                if isinstance(node.func, ast.Attribute):
                    func_name = node.func.attr
                elif isinstance(node.func, ast.Name):
                    func_name = node.func.id
                if func_name == "Linear":
                    in_f = None
                    out_f = None
                    if len(node.args) >= 1 and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, int):
                        in_f = node.args[0].value
                    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, int):
                        out_f = node.args[1].value
                    for kw in node.keywords:
                        if kw.arg == "in_features" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
                            in_f = kw.value.value
                        elif kw.arg == "out_features" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
                            out_f = kw.value.value
                    if in_f is not None and out_f is not None:
                        linear_dims.append((in_f, out_f))
            if isinstance(node, ast.FunctionDef) and node.name == "__init__":
                defaults = {}
                arg_names = [a.arg for a in node.args.args]
                offset = len(arg_names) - len(node.args.defaults)
                for idx, default_node in enumerate(node.args.defaults):
                    if isinstance(default_node, ast.Constant) and isinstance(default_node.value, int):
                        defaults[arg_names[offset + idx]] = default_node.value
                in_dim = defaults.get("in_features", defaults.get("input_dim", in_dim))
                hid_dim = defaults.get("hidden", defaults.get("hidden_dim", hid_dim))
                out_dim = defaults.get("num_classes", defaults.get("output_dim", out_dim))

        if len(linear_dims) >= 2:
            in_dim = linear_dims[0][0]
            hid_dim = linear_dims[0][1]
            out_dim = linear_dims[-1][1]
    except Exception:
        pass

    return json.dumps({
        "inputDim": max(1, min(64, int(in_dim))),
        "hiddenDim": max(2, min(256, int(hid_dim))),
        "outputDim": max(2, min(64, int(out_dim))),
    })


def run_script_sandbox(source: str, workspace_dir: str) -> str:
    """Execute pure-Python preprocessing or torch.export dry-run scripts in Chaquopy and capture stdout."""
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    # Minimal lightweight torch/executorch inspection shim so torch.export templates execute cleanly on-device
    class _ShimModule:
        def eval(self):
            return self

    class _ShimTensor:
        def __init__(self, shape):
            self.shape = shape

    class _ShimEdgeProg:
        def __init__(self, backend):
            self.buffer = b"ET12" + backend.encode("utf-8")[:4].ljust(4, b"\x00")

    class _ShimTorch:
        class nn:
            Module = _ShimModule

            class Linear:
                def __init__(self, in_f, out_f):
                    self.in_f = in_f
                    self.out_f = out_f

                def __call__(self, x):
                    return x

            class ReLU:
                def __call__(self, x):
                    return x

            class Sequential:
                def __init__(self, *layers):
                    self.layers = layers

                def __call__(self, x):
                    return x

        class export:
            @staticmethod
            def export(model, example_inputs):
                return {"model": type(model).__name__, "inputs": len(example_inputs)}

        @staticmethod
        def randn(*shape):
            return _ShimTensor(shape)

    class _ShimVulkanPartitioner:
        pass

    class _ShimExir:
        @staticmethod
        def to_edge_transform_and_lower(exported_program, partitioner=None):
            backend = "VULK" if partitioner else "XNNP"
            return _ShimEdgeProg(backend)

    # Expose lightweight shims only when desktop torch isn't installed
    sandbox_globals = {
        "__name__": "__main__",
        "__workspace__": workspace_dir,
    }
    shim_modules = {
        "torch": _ShimTorch,
        "torch.nn": _ShimTorch.nn,
        "torch.export": _ShimTorch.export,
        "executorch": type("executorch", (), {}),
        "executorch.exir": _ShimExir,
        "executorch.backends": type("backends", (), {}),
        "executorch.backends.vulkan": type("vulkan", (), {}),
        "executorch.backends.vulkan.partitioner": type("partitioner", (), {}),
        "executorch.backends.vulkan.partitioner.vulkan_partitioner": type(
            "vulkan_partitioner", (), {"VulkanPartitioner": _ShimVulkanPartitioner}
        ),
    }

    injected_keys = []
    try:
        for mod_name, mod_obj in shim_modules.items():
            if mod_name not in sys.modules:
                sys.modules[mod_name] = mod_obj
                injected_keys.append(mod_name)

        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            exec(compile(source, "<execulab_script>", "exec"), sandbox_globals)

        return json.dumps({
            "success": True,
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
        })
    except Exception as exc:
        return json.dumps({
            "success": False,
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue() + f"\n{type(exc).__name__}: {exc}",
        })
    finally:
        for k in injected_keys:
            sys.modules.pop(k, None)
