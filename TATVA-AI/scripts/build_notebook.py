"""Build notebooks/01_TATVA_AI_Water_Potability_ML.ipynb and execute it.

Jupyter is not required: a minimal executor runs every code cell in one shared
namespace, captures stdout, display() calls, DataFrames and matplotlib figures,
and stores them as genuine cell outputs in the .ipynb file.

Usage:  python scripts/build_notebook.py            (build + execute)
        python scripts/build_notebook.py --no-exec  (build only)
"""
import ast, base64, io, json, os, platform, sys, time, traceback, types, uuid
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
NB_PATH = NB_DIR / "01_TATVA_AI_Water_Potability_ML.ipynb"
sys.path.insert(0, str(Path(__file__).parent))
from notebook_cells import CELLS  # noqa: E402

# ---------------------------------------------------------------- fake IPython.display
CURRENT = []  # outputs of the cell being executed


class Markdown:
    def __init__(self, data): self.data = data


class HTML:
    def __init__(self, data): self.data = data


def _lines(s):
    return s.splitlines(keepends=True)


def _stream(text, name="stdout"):
    if CURRENT and CURRENT[-1].get("output_type") == "stream" and CURRENT[-1]["name"] == name:
        CURRENT[-1]["text"].extend(_lines(text))
    else:
        CURRENT.append({"output_type": "stream", "name": name, "text": _lines(text)})


def _fig_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
    return base64.b64encode(buf.getvalue()).decode()


def _bundle(obj):
    import matplotlib.figure
    if isinstance(obj, Markdown):
        return {"text/markdown": _lines(obj.data), "text/plain": _lines(obj.data)}
    if isinstance(obj, HTML):
        return {"text/html": _lines(obj.data), "text/plain": ["<HTML>"]}
    if isinstance(obj, matplotlib.figure.Figure):
        return {"image/png": _fig_png(obj), "text/plain": ["<Figure>"]}
    b = {"text/plain": _lines(obj.to_string() if hasattr(obj, "to_string") and hasattr(obj, "columns") else repr(obj))}
    if hasattr(obj, "_repr_html_"):
        h = obj._repr_html_()
        if h:
            b["text/html"] = _lines(h)
    return b


def display(*objs):
    for o in objs:
        CURRENT.append({"output_type": "display_data", "data": _bundle(o), "metadata": {}})


class _Writer:
    def __init__(self, name): self.name = name
    def write(self, s):
        if s: _stream(s, self.name)
        return len(s)
    def flush(self): pass


fake_ipython = types.ModuleType("IPython")
fake_display = types.ModuleType("IPython.display")
fake_display.display, fake_display.Markdown, fake_display.HTML = display, Markdown, HTML
fake_ipython.display = fake_display
fake_ipython.get_ipython = lambda: None  # matplotlib probes this
fake_ipython.version_info = (9, 0, 0)    # and this
sys.modules["IPython"], sys.modules["IPython.display"] = fake_ipython, fake_display


# ---------------------------------------------------------------- build
def cell_id():
    return uuid.uuid4().hex[:8]


def build_cells():
    out = []
    for kind, text in CELLS:
        base = {"id": cell_id(), "metadata": {}, "source": _lines(text)}
        if kind == "md":
            out.append({"cell_type": "markdown", **base})
        else:
            out.append({"cell_type": "code", "execution_count": None, "outputs": [], **base})
    return out


def execute(cells):
    import matplotlib.pyplot as plt
    ns = {"__name__": "__main__"}
    os.chdir(NB_DIR)
    count, t_all = 0, time.time()
    for n, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        count += 1
        src = "".join(cell["source"])
        CURRENT.clear()
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Writer("stdout"), _Writer("stderr")
        t0 = time.time()
        try:
            tree = ast.parse(src)
            last = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last = ast.Expression(tree.body.pop().value)
            exec(compile(tree, f"<cell {count}>", "exec"), ns)
            result = eval(compile(last, f"<cell {count}>", "eval"), ns) if last is not None else None
            sys.stdout, sys.stderr = old_out, old_err
            for num in plt.get_fignums():
                CURRENT.append({"output_type": "display_data",
                                "data": {"image/png": _fig_png(plt.figure(num)), "text/plain": ["<Figure>"]}, "metadata": {}})
            plt.close("all")
            if result is not None:
                CURRENT.append({"output_type": "execute_result", "execution_count": count,
                                "data": _bundle(result), "metadata": {}})
        except Exception:
            sys.stdout, sys.stderr = old_out, old_err
            tb = traceback.format_exc()
            print(f"\n*** ERROR in code cell {count} (notebook cell index {n}) ***\n{tb}")
            print("Partial output:", "".join("".join(o.get("text", [])) for o in CURRENT if o["output_type"] == "stream")[-2000:])
            sys.exit(1)
        cell["execution_count"] = count
        cell["outputs"] = [dict(o) for o in CURRENT]
        print(f"  cell {count:>2} ok  ({time.time() - t0:5.1f}s)  outputs={len(CURRENT)}", flush=True)
    print(f"Executed {count} code cells in {time.time() - t_all:.0f}s")


def main():
    cells = build_cells()
    if "--no-exec" not in sys.argv:
        execute(cells)
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": platform.python_version()}},
        "nbformat": 4, "nbformat_minor": 5}
    NB_PATH.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print("Wrote", NB_PATH, f"({NB_PATH.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
