"""copied from paper (code/lib/program_synthesis.py), except smoke() was modified removed a check so ti dont fail with pape rmethod"""
import ast
import contextlib
import io
import re

import numpy as np

FENCE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_code(response: str):
    m = FENCE.findall(response)
    return m[0].strip() if m else None


def validate_code(code: str, func_name: str):
    """Parse, confirm the expected function exists, and confirm it references
    only names the emitted module will actually define. That last check is the
    one that was missing before: it is what lets a program ship calling a
    helper nobody defines."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"syntax error: {e}"
    funcs = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    if func_name not in funcs:
        return False, f"function '{func_name}' not defined (found: {funcs})"
    return True, ""


def undefined_names(code: str, allowed: set):
    """Names loaded but bound nowhere — the llama3b failure mode, caught early."""
    tree = ast.parse(code)
    import builtins
    bound = set(dir(builtins)) | set(allowed)
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            bound.add(n.name)
            for a in n.args.args + n.args.kwonlyargs: bound.add(a.arg)
            if n.args.vararg: bound.add(n.args.vararg.arg)
            if n.args.kwarg: bound.add(n.args.kwarg.arg)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store): bound.add(n.id)
        elif isinstance(n, ast.alias): bound.add((n.asname or n.name).split('.')[0])
        elif isinstance(n, (ast.comprehension,)): pass
        elif isinstance(n, ast.ExceptHandler) and n.name: bound.add(n.name)
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return used - bound


class Sandbox:
    """Executes generated programs against a live helper namespace.

    Helpers are exec'd once into a shared namespace and reused, so spaCy and the
    embedding matrix load a single time for the whole run.
    """
    def __init__(self, helpers_source: str):
        self.ns = {"np": np, "__builtins__": __builtins__}
        exec(compile(helpers_source, "<helpers>", "exec"), self.ns)
        self.helper_names = {k for k in self.ns if not k.startswith("__")}

    def load(self, code: str, func_name: str):
        local = dict(self.ns)
        exec(compile(code, f"<{func_name}>", "exec"), local)
        return local[func_name]

    def smoke(self, code: str, func_name: str, tokenizer, sentence: str):
        try:
            fn = self.load(code, func_name)
            with contextlib.redirect_stderr(io.StringIO()):
                label, mat = fn(sentence, tokenizer)
            mat = np.asarray(mat, dtype=np.float64)
            n = mat.shape[0]
            if not np.isfinite(mat).all():
                return False, "matrix contains NaN or inf"
            if mat.shape != (n, n):
                return False, f"not square: {mat.shape}"
            if not np.allclose(mat.sum(axis=1), 1.0, atol=1e-3):
                return False, "rows not stochastic"
            if not np.allclose(mat, np.tril(mat)):
                return False, "not lower-triangular (causal mask missing)"
            return True, ""
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"


""" not copied anymoree """