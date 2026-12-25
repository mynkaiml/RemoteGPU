"""Build one inspectable script. Only explicitly selected Python sources travel."""

from __future__ import annotations

import ast
import builtins
import inspect
import json
import symtable
import textwrap
from pathlib import Path

from ._files import MAX_SOURCE, ensure_clean, helpers
from ._runtime import _rg_main
from .config import Payload


def _source(fn):
    if not inspect.isfunction(fn) or fn.__qualname__ != fn.__name__:
        raise TypeError("Use a top-level function defined in a .py file.")
    if inspect.iscoroutinefunction(fn) or inspect.isgeneratorfunction(fn):
        raise TypeError("Use a regular synchronous function.")
    try:
        raw = textwrap.dedent(inspect.getsource(fn))
    except (TypeError, OSError) as exc:
        raise TypeError("Save your training function in a .py file first.") from exc
    node = ast.parse(raw).body[0]
    if not isinstance(node, ast.FunctionDef) or len(node.decorator_list) > 1:
        raise TypeError("Use one regular function with no other decorators.")
    if node.name.startswith(("_rg_", "__")) or node.name in {"__import__"}:
        raise ValueError("The _rg_ and __ prefixes are reserved.")
    node.decorator_list.clear()
    source = ast.unparse(node)
    table = symtable.symtable("from __future__ import annotations\n" + source, "train.py", "exec")

    def external(scope):
        for symbol in scope.get_symbols():
            if symbol.is_referenced() and symbol.is_global():
                yield symbol.get_name()
        for child in scope.get_children():
            yield from external(child)

    missing = set(external(table)) - set(vars(builtins)) - {node.name}
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(
            f"External names: {names}. Import inside the function or pass JSON values."
        )
    return source


def _render(entry, source, settings, args, kwargs, checkpoint, function=None):
    files = helpers(entry, source, settings)
    if not function:
        files[entry.name] = source
    resume = None
    if checkpoint:
        resume = {
            "path": str(checkpoint.local_path) if checkpoint.local_path else None,
            "name": checkpoint.name,
            "digest": checkpoint.digest,
        }
    config = {
        "provider": settings.provider,
        "cuda": bool(settings.accelerator),
        "cpu": settings.gpu == "cpu",
        "requirements": list(settings.requirements),
        "resume": resume,
        "entry": entry.name,
        "files": files,
        "args": args,
        "kwargs": kwargs,
    }
    try:
        encoded = json.dumps(config, allow_nan=False, ensure_ascii=False)
        if json.loads(encoded) != config:
            raise TypeError("JSON would change input types.")
    except (TypeError, ValueError) as exc:
        raise TypeError("Use JSON inputs. Pass tensors and large data through a dataset.") from exc
    ensure_clean(encoded)
    program = f"""from __future__ import annotations
import json as _rg_json

{source if function else ""}

{inspect.getsource(_rg_main)}

if __name__ == "__main__":
    _rg_main({function or "None"}, _rg_json.loads({encoded!r}))
"""
    if len(program.encode()) > MAX_SOURCE:
        raise ValueError("Generated script exceeds 500 KB. Attach a dataset for large files.")
    compile(program, "train.py", "exec")
    return Payload(program, function or entry.name, settings, checkpoint)


def function_payload(fn, args, kwargs, settings, checkpoint=None):
    inspect.signature(fn).bind(*args, **kwargs)
    source = _source(fn)
    entry = Path(inspect.getfile(fn)).resolve()
    return _render(entry, source, settings, list(args), kwargs, checkpoint, fn.__name__)


def script_payload(script, args, settings, checkpoint=None):
    entry = Path(script).expanduser()
    if entry.is_symlink() or entry.suffix != ".py" or not entry.is_file():
        raise ValueError("Select an existing .py training script without symlinks.")
    if entry.stat().st_size > MAX_SOURCE:
        raise ValueError("Entry exceeds 500 KB.")
    if isinstance(args, dict):
        argv = []
        for flag, value in args.items():
            if not isinstance(flag, str) or not flag.replace("-", "_").isidentifier():
                raise ValueError("Invalid argument name.")
            if value is True:
                argv.append("--" + flag)
            elif value is not False and value is not None:
                argv.extend(["--" + flag, str(value)])
    else:
        if isinstance(args, str):
            raise TypeError("Pass a list of argument strings or a dictionary.")
        argv = list(args or ())
    if any(not isinstance(arg, str) or "\0" in arg for arg in argv):
        raise TypeError("Script arguments must be strings without NULs.")
    source = entry.read_text(encoding="utf-8-sig")
    compile(source, str(entry), "exec")
    return _render(entry.resolve(), source, settings, argv, {}, checkpoint)
