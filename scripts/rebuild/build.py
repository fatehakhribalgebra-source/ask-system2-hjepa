"""Build the clean "ask" tree from the old repo, following manifest.py.

python build.py OLD_REPO_DIR OUT_DIR
Each copied code file gets one first line naming its old path, branch and commit. Imports are renamed to the new
layout and `Path(__file__).parents[k]` that pointed at the old repo root is moved to the new depth. Result folders
get a PROVENANCE.md (JSON cannot carry a comment line).
"""
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from manifest import BR, CKPT, CODE, NOTES, RESULTS  # noqa: E402

OLD, OUT = Path(sys.argv[1]), Path(sys.argv[2])
REPO = "fatehakhribalgebra-source/ask-system2-hjepa"


def git(*a, binary=False):
    r = subprocess.run(["git", "-C", str(OLD), *a], capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode()


COMMIT = {k: git("rev-parse", "--short", f"origin/{b}").strip() for k, b in BR.items()}


def ls(key, folder):
    return [p for p in git("ls-tree", "-r", "--name-only", f"origin/{BR[key]}", folder).splitlines()]


def blob(key, path):
    return git("show", f"origin/{BR[key]}:{path}", binary=True)


# Module renames, most specific first.
MODS = [
    ("system2.friston_games.ant_walker", "ask.system1.ant_walker"),
    ("system2.friston_games.route_walker", "ask.system1.route_walker"),
    ("system2.friston_games.fast_l3_cost", "ask.system1.fast_l3_cost"),
    ("system2.reflex_ttt", "ask.system1.reflex_ttt"),
    ("system2.slow_svreg", "ask.worldmodel.slow_svreg"),
    ("system2.vjepa_encoder", "ask.worldmodel.vjepa_encoder"),
    ("system2.vjepa_upper", "ask.worldmodel.vjepa_upper"),
    ("system2.ts_compat", "ask.envs.pointmaze_ts"),
    ("system2.gate_g5_tmaze", "experiments.friston_games.gate_g5_tmaze"),
    ("system2.gate_g5_colour", "experiments.friston_games.gate_g5_colour"),
    ("tools.map_checks_tmaze", "ask.metrics.map_checks_tmaze"),
    ("tools.pred_split_tmaze", "ask.metrics.pred_split_tmaze"),
    ("tools.map3d", "ask.metrics.map3d"),
    ("tools.model_walk", "ask.system1.model_walk"),
    ("tools.ram_guard", "experiments.tmaze_split.ram_guard"),
    ("tools.capped", "experiments.tmaze_split.capped"),
    ("experiments.antmaze.analysis.z3_geometry", "ask.metrics.z3_geometry"),
    ("experiments.antmaze.analysis.map_connectivity", "ask.metrics.map_connectivity"),
    ("system2", "ask.system2"),
    ("envs", "ask.envs"),
]
# `from system2 import reflex_ttt` style: names that left ask.system2
FROM_PKG = {"reflex_ttt": "ask.system1", "slow_svreg": "ask.worldmodel", "vjepa_encoder": "ask.worldmodel",
            "vjepa_upper": "ask.worldmodel"}


def rename_imports(src):
    out = []
    for line in src.split("\n"):
        s = line.lstrip()
        if s.startswith(("from ", "import ")) or "python -m " in line or "importlib" in line:
            for old, new in MODS:
                line = re.sub(rf"(?<![\w.]){re.escape(old)}(?=[.\s,;)'\"]|$)", new, line)
            m = re.match(r"(\s*)from ask\.system2 import (\w+)(.*)", line)
            if m and m.group(2) in FROM_PKG:
                line = f"{m.group(1)}from {FROM_PKG[m.group(2)]} import {m.group(2)}{m.group(3)}"
        out.append(line)
    return "\n".join(out)


PATHMAP = {}  # old path -> new path, for usage lines in docstrings


def fix_paths(src):
    for old, new in sorted(PATHMAP.items(), key=lambda kv: -len(kv[0])):
        if old != new:
            src = re.sub(rf"(?<![\w/.]){re.escape(old)}(?![\w])", new, src)
    return src


def fix_root(src, old_path, new_path):
    od, nd = old_path.count("/"), new_path.count("/")
    if od == nd:
        return src
    # parents[k] where k pointed at the old repo root
    src = re.sub(r"(__file__\)\.resolve\(\)\.parents|__file__\)\.parents)\[(\d+)\]",
                 lambda m: f"{m.group(1)}[{nd}]" if int(m.group(2)) == od else m.group(0), src)

    def dots(m):
        n = m.group(0).count('".."')
        return m.group(0) if n != od else 'os.path.dirname(__file__)' + ', ".."' * nd
    src = re.sub(r'os\.path\.dirname\(__file__\)(, "\.\.")+', dots, src)
    return src


def header(path, key, old):
    note = f"Copied from {old} @ {BR[key]} {COMMIT[key]} (old repo {REPO})."
    ext = Path(path).suffix
    if ext in (".py", ".ps1", ".yaml", ".yml", ".sh", ".toml"):
        return f"# {note}\n"
    if ext in (".html", ".md"):
        return f"<!-- {note} -->\n"
    if ext == ".patch":
        return f"{note}\n"
    return None


def put_code(key, old, new):
    data = blob(key, old)
    dst = OUT / new
    dst.parent.mkdir(parents=True, exist_ok=True)
    h = header(new, key, old)
    if h is None:
        dst.write_bytes(data)
        return
    txt = data.decode("utf-8")
    if new.endswith(".py"):
        txt = fix_root(fix_paths(rename_imports(txt)), old, new)
    lines = txt.split("\n")
    if lines and lines[0].startswith("#!"):
        txt = lines[0] + "\n" + h + "\n".join(lines[1:])
    elif lines and re.match(r"#.*coding[:=]", lines[0]):
        txt = lines[0] + "\n" + h + "\n".join(lines[1:])
    else:
        txt = h + txt
    dst.write_text(txt, encoding="utf-8")


def expand(entries):
    for e in entries:
        key, old, new = e[:3]
        if old.endswith("/"):
            for p in ls(key, old):
                yield (key, p, new + p[len(old):]) + tuple(e[3:])
        else:
            yield e


code = list(expand(CODE))
for key, old, new in code:
    PATHMAP[old] = new
for key, old, new in code:
    put_code(key, old, new)

prov = {}
for key, old, new in expand(CKPT):
    dst = OUT / new
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(blob(key, old))
    prov.setdefault(str(Path(new).parent), []).append((new, old, key))

TEXT = (".json", ".md", ".csv", ".txt", ".jsonl", ".tsv", ".log")
for key, old, new, mode in expand(RESULTS):
    if not old.endswith(TEXT):
        continue
    if mode == "summary" and not re.search(r"(summary|README|results|report|coverage|metrics)[^/]*$", old):
        continue
    data = blob(key, old)
    if len(data) > 2_000_000:
        continue
    dst = OUT / new
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    top = "/".join(new.split("/")[:-1][:3])
    prov.setdefault(top, []).append((new, old, key))

for key, old, new in NOTES:
    put_code(key, old, new)

for folder, rows in prov.items():
    p = OUT / folder / "PROVENANCE.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    body = [f"# Where these files come from\n", f"Copied byte for byte from the old repo `{REPO}`.\n",
            "| file | old path | branch | commit |", "|---|---|---|---|"]
    for new, old, key in sorted(rows):
        body.append(f"| `{Path(new).relative_to(folder)}` | `{old}` | `{BR[key]}` | `{COMMIT[key]}` |")
    p.write_text("\n".join(body) + "\n", encoding="utf-8")

# Packages
for pkg in ["ask", "ask/system1", "ask/worldmodel", "ask/metrics", "ask/system2"]:
    f = OUT / pkg / "__init__.py"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("")
print("commits:", COMMIT)
print("code files:", len(code))

# Files written for the new repo (README, docs, tests, scripts): copied as they are.
import shutil  # noqa: E402
OVERLAY = Path(__file__).parent / "overlay"
for f in OVERLAY.rglob("*"):
    if f.is_file():
        d = OUT / f.relative_to(OVERLAY)
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, d)
print("overlay files:", sum(1 for f in OVERLAY.rglob("*") if f.is_file()))
