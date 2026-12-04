import ast
import builtins
import contextlib
import io
import json
import os
import pathlib
import re
import sys
import tokenize


_PROJECT_ALIAS_RE = re.compile(r"^project\d+$")
_SYSTEM_TOP_DIRS = frozenset({
    "system", "vendor", "data", "dev", "proc", "sys", "etc",
    "mnt", "product", "apex", "bin", "sbin", "lib", "usr", "tmp", "storage"
})


_ORIG_LISTDIR = os.listdir
_ORIG_ISDIR = os.path.isdir
_ORIG_ISABS = os.path.isabs
_ORIG_NORMPATH = os.path.normpath
_ORIG_JOIN = os.path.join
_ORIG_GETCWD = os.getcwd


def _collect_known_projects(workspace_dir: str, execulab_root: str, known_projects=None):
    proj_names = set(known_projects or [])
    ws = (workspace_dir or "").rstrip("/")
    ex = (execulab_root or "").rstrip("/")
    if ws:
        proj_names.add(os.path.basename(ws))
    if ex and _ORIG_ISDIR(ex):
        try:
            for entry in _ORIG_LISTDIR(ex):
                if not entry.startswith(".") and _ORIG_ISDIR(_ORIG_JOIN(ex, entry)):
                    proj_names.add(entry)
        except OSError:
            pass
    return proj_names


def _split_constant_path(
    raw_path: str,
    workspace_dir: str,
    execulab_root: str = "",
    sdcard_root: str = "/storage/emulated/0",
    known_projects=None,
) -> str:
    if not isinstance(raw_path, str) or not raw_path.startswith("/") or raw_path.startswith("//"):
        return raw_path

    sd = (sdcard_root or "/storage/emulated/0").rstrip("/")
    ws = (workspace_dir or "").rstrip("/")
    ex = (execulab_root or (os.path.dirname(ws) if ws else f"{sd}/ExecuLab")).rstrip("/")

    if isinstance(known_projects, (set, frozenset)):
        proj_names = known_projects
    else:
        proj_names = _collect_known_projects(ws, ex, known_projects)

    if raw_path == "/sdcard":
        return sd
    if raw_path.startswith("/sdcard/"):
        return sd + raw_path[len("/sdcard"):]

    if raw_path == "/ex":
        return ex
    if raw_path.startswith("/ex/"):
        return ex + raw_path[len("/ex"):]

    if ws:
        if raw_path == "/proj":
            return ws
        if raw_path.startswith("/proj/"):
            return ws + raw_path[len("/proj"):]

    rest = raw_path[1:]
    head, sep, tail = rest.partition("/")
    if head and head not in _SYSTEM_TOP_DIRS:
        if head in proj_names or _PROJECT_ALIAS_RE.fullmatch(head):
            return f"{ex}/{head}" + (f"/{tail}" if sep else "")

    return raw_path


def _resolve_runtime_path(
    path_arg,
    workspace_dir: str,
    execulab_root: str = "",
    sdcard_root: str = "/storage/emulated/0",
    known_projects=None,
    orig_path_new=None,
):
    if isinstance(path_arg, int):
        return path_arg
    if isinstance(path_arg, os.PathLike):
        raw = os.fspath(path_arg)
        was_pathlike = True
    elif isinstance(path_arg, str):
        raw = path_arg
        was_pathlike = False
    else:
        return path_arg

    if not isinstance(raw, str) or not raw:
        return path_arg

    lower = raw.lower()
    if "://" in raw and (lower.startswith("http://") or lower.startswith("https://") or lower.startswith("content://")):
        return path_arg

    expanded = _split_constant_path(
        raw,
        workspace_dir=workspace_dir,
        execulab_root=execulab_root,
        sdcard_root=sdcard_root,
        known_projects=known_projects,
    )

    if expanded == raw and not _ORIG_ISABS(expanded):
        # Resolve relative paths ("../...", "./...", "foo.csv") explicitly against active script cwd
        if ".." in expanded or expanded.startswith("./") or expanded == ".":
            had_trailing_slash = expanded.endswith("/") and len(expanded) > 1
            joined = _ORIG_NORMPATH(_ORIG_JOIN(_ORIG_GETCWD(), expanded))
            expanded = (joined + "/") if (had_trailing_slash and not joined.endswith("/")) else joined
    elif ".." in expanded:
        had_trailing_slash = expanded.endswith("/") and len(expanded) > 1
        normed = _ORIG_NORMPATH(expanded)
        expanded = (normed + "/") if (had_trailing_slash and not normed.endswith("/")) else normed

    if expanded != raw:
        if was_pathlike and orig_path_new is not None:
            return orig_path_new(pathlib.PosixPath, expanded)
        return expanded
    return path_arg


def _expand_literal_prefix(
    inner: str,
    workspace_dir: str,
    execulab_root: str = "",
    sdcard_root: str = "/storage/emulated/0",
    known_projects=None,
) -> str:
    if not inner.startswith("/") or inner.startswith("//"):
        return inner

    # Handle f-strings ending an alias right before '{' e.g. f"/project1{sub}"
    check_str = inner
    replaced = _split_constant_path(
        check_str,
        workspace_dir=workspace_dir,
        execulab_root=execulab_root,
        sdcard_root=sdcard_root,
        known_projects=known_projects,
    )
    if replaced != check_str:
        return replaced

    brace_idx = inner.find("{")
    if brace_idx > 1:
        head_part = inner[:brace_idx]
        tail_part = inner[brace_idx:]
        replaced_head = _split_constant_path(
            head_part,
            workspace_dir=workspace_dir,
            execulab_root=execulab_root,
            sdcard_root=sdcard_root,
            known_projects=known_projects,
        )
        if replaced_head != head_part:
            return replaced_head + tail_part

    return inner


def expand_path_constants_in_code(
    source: str,
    workspace_dir: str,
    execulab_root: str = "",
    sdcard_root: str = "/storage/emulated/0",
    known_projects=None,
) -> str:
    """Safely rewrite quoted path constants (/sdcard/, /ex/, /project1/, etc.) inside Python string literals."""
    try:
        lines = source.splitlines(keepends=True)
        if not lines:
            return source

        line_offsets = []
        running = 0
        for ln in lines:
            line_offsets.append(running)
            running += len(ln)

        replacements = []
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tokens:
            if tok.type != tokenize.STRING:
                continue
            tok_text = tok.string
            i = 0
            while i < len(tok_text) and tok_text[i] in "fFrRuUbB":
                i += 1
            prefix = tok_text[:i]
            if "b" in prefix.lower():
                continue

            body = tok_text[i:]
            quote = None
            for q in ('"""', "'''", '"', "'"):
                if body.startswith(q) and body.endswith(q) and len(body) >= 2 * len(q):
                    quote = q
                    break
            if quote is None:
                continue

            inner = body[len(quote):-len(quote)]
            expanded_inner = _expand_literal_prefix(
                inner,
                workspace_dir=workspace_dir,
                execulab_root=execulab_root,
                sdcard_root=sdcard_root,
                known_projects=known_projects,
            )
            if expanded_inner != inner:
                start_abs = line_offsets[tok.start[0] - 1] + tok.start[1]
                end_abs = line_offsets[tok.end[0] - 1] + tok.end[1]
                new_literal = prefix + quote + expanded_inner + quote
                replacements.append((start_abs, end_abs, new_literal))

        if not replacements:
            return source

        out = source
        for start_abs, end_abs, new_literal in reversed(replacements):
            out = out[:start_abs] + new_literal + out[end_abs:]
        return out
    except Exception:
        return source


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
    in_dim = 120
    hid_dim = 64
    out_dim = 30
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
                in_dim = defaults.get("in_features", defaults.get("input_dim", defaults.get("context_vocab_dim", in_dim)))
                hid_dim = defaults.get("hidden", defaults.get("hidden_dim", hid_dim))
                out_dim = defaults.get("num_classes", defaults.get("output_dim", defaults.get("vocab_size", out_dim)))

        if len(linear_dims) >= 2:
            in_dim = linear_dims[0][0]
            hid_dim = linear_dims[0][1]
            out_dim = linear_dims[-1][1]
    except Exception:
        pass

    return json.dumps({
        "inputDim": max(1, min(512, int(in_dim))),
        "hiddenDim": max(2, min(512, int(hid_dim))),
        "outputDim": max(2, min(256, int(out_dim))),
    })


def run_script_sandbox(
    source: str,
    workspace_dir: str,
    script_path: str = "",
    execulab_root: str = "",
    sdcard_root: str = "/storage/emulated/0",
    known_projects_json: str = "[]",
) -> str:
    """Execute Python script inside its real directory with path constant & relative '..' resolution."""
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    try:
        raw_known = json.loads(known_projects_json) if known_projects_json else []
    except Exception:
        raw_known = []

    resolved_workspace = (workspace_dir or "").rstrip("/")
    resolved_sdcard = (sdcard_root or "/storage/emulated/0").rstrip("/")
    resolved_ex_root = (
        execulab_root or (os.path.dirname(resolved_workspace) if resolved_workspace else f"{resolved_sdcard}/ExecuLab")
    ).rstrip("/")

    known_projects_set = frozenset(_collect_known_projects(resolved_workspace, resolved_ex_root, raw_known))

    effective_script_path = script_path or os.path.join(resolved_workspace, "scripts", "script.py")
    candidate_dir = os.path.dirname(os.path.abspath(effective_script_path)) if effective_script_path else resolved_workspace
    if os.path.isdir(candidate_dir):
        script_dir = candidate_dir
    elif os.path.isdir(os.path.join(resolved_workspace, "scripts")):
        script_dir = os.path.join(resolved_workspace, "scripts")
    elif os.path.isdir(resolved_workspace):
        script_dir = resolved_workspace
    else:
        script_dir = os.getcwd()

    expanded_source = expand_path_constants_in_code(
        source,
        workspace_dir=resolved_workspace,
        execulab_root=resolved_ex_root,
        sdcard_root=resolved_sdcard,
        known_projects=known_projects_set,
    )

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

    sandbox_globals = {
        "__name__": "__main__",
        "__file__": effective_script_path,
        "__workspace__": resolved_workspace,
        "__execulab_root__": resolved_ex_root,
        "__sdcard__": resolved_sdcard,
        "SDCARD": resolved_sdcard,
        "EXECULAB_ROOT": resolved_ex_root,
        "PROJECT_DIR": resolved_workspace,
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

    orig_cwd = os.getcwd()
    orig_sys_path = list(sys.path)
    orig_builtins_open = builtins.open
    orig_io_open = io.open
    orig_path_new = pathlib.Path.__new__

    def _rp(p):
        return _resolve_runtime_path(
            p,
            workspace_dir=resolved_workspace,
            execulab_root=resolved_ex_root,
            sdcard_root=resolved_sdcard,
            known_projects=known_projects_set,
            orig_path_new=orig_path_new,
        )

    os_single_arg_fns = (
        "listdir", "scandir", "walk", "makedirs", "mkdir",
        "remove", "unlink", "rmdir", "stat", "lstat", "chdir"
    )
    os_two_arg_fns = ("rename", "replace")
    os_path_fns = ("exists", "isfile", "isdir", "abspath", "realpath", "normpath", "getsize")

    orig_os_fns = {fn: getattr(os, fn) for fn in os_single_arg_fns + os_two_arg_fns if hasattr(os, fn)}
    orig_os_path_fns = {fn: getattr(os.path, fn) for fn in os_path_fns if hasattr(os.path, fn)}

    def _wrapped_open(file, *args, **kwargs):
        return orig_builtins_open(_rp(file), *args, **kwargs)

    def _wrapped_io_open(file, *args, **kwargs):
        return orig_io_open(_rp(file), *args, **kwargs)

    def _wrapped_path_new(cls, *args, **kwargs):
        if args:
            args = (_rp(args[0]),) + args[1:]
        return orig_path_new(cls, *args, **kwargs)

    injected_keys = []
    try:
        os.chdir(script_dir)
        for p_dir in (resolved_workspace, script_dir):
            if p_dir and p_dir not in sys.path:
                sys.path.insert(0, p_dir)

        builtins.open = _wrapped_open
        io.open = _wrapped_io_open
        pathlib.Path.__new__ = _wrapped_path_new

        for fn_name in os_single_arg_fns:
            orig_fn = orig_os_fns.get(fn_name)
            if orig_fn is not None:
                def _make_single(f):
                    def _w(p=".", *args, **kwargs):
                        return f(_rp(p), *args, **kwargs)
                    return _w
                setattr(os, fn_name, _make_single(orig_fn))

        for fn_name in os_two_arg_fns:
            orig_fn = orig_os_fns.get(fn_name)
            if orig_fn is not None:
                def _make_double(f):
                    def _w(src, dst, *args, **kwargs):
                        return f(_rp(src), _rp(dst), *args, **kwargs)
                    return _w
                setattr(os, fn_name, _make_double(orig_fn))

        for fn_name in os_path_fns:
            orig_fn = orig_os_path_fns.get(fn_name)
            if orig_fn is not None:
                def _make_path_fn(f):
                    def _w(p, *args, **kwargs):
                        return f(_rp(p), *args, **kwargs)
                    return _w
                setattr(os.path, fn_name, _make_path_fn(orig_fn))

        for mod_name, mod_obj in shim_modules.items():
            if mod_name not in sys.modules:
                sys.modules[mod_name] = mod_obj
                injected_keys.append(mod_name)

        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            exec(compile(expanded_source, effective_script_path, "exec"), sandbox_globals)

        return json.dumps({
            "success": True,
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
            "cwd": script_dir,
        })
    except Exception as exc:
        return json.dumps({
            "success": False,
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue() + f"\n{type(exc).__name__}: {exc}",
            "cwd": script_dir,
        })
    finally:
        for fn_name, orig_fn in orig_os_fns.items():
            setattr(os, fn_name, orig_fn)
        for fn_name, orig_fn in orig_os_path_fns.items():
            setattr(os.path, fn_name, orig_fn)
        builtins.open = orig_builtins_open
        io.open = orig_io_open
        pathlib.Path.__new__ = orig_path_new
        sys.path[:] = orig_sys_path
        try:
            os.chdir(orig_cwd)
        except Exception:
            pass
        for k in injected_keys:
            sys.modules.pop(k, None)
