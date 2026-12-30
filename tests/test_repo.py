import ast
import json
import sys
from pathlib import Path

from fl import readme, run

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "results.json").read_text())
FILES = ["README.md", "CLAUDE.md", "DECISIONS.md", "NEXT.md", "PROGRESS.md", "SECURITY.md"]


def test_results_match_current_config():
    assert R["config_hash"] == run.config_hash(), "config changed: rerun python -m fl.run"


def test_readme_block_is_current():
    text = (ROOT / "README.md").read_text()
    start = text.index(readme.START)
    end = text.index(readme.END) + len(readme.END)
    assert text[start:end] == readme.build(), "rerun python -m fl.readme"


def test_every_readme_claim_still_holds_in_the_results():
    p, bd = R["poisoning"], R["backdoor"]
    acc = lambda k, a: p[k]["accuracy"][a]["mean"]
    assert acc("20%", "fedavg") < acc("20%", "median") - 0.15
    assert acc("30%", "trimmed_mean") < acc("30%", "median") - 0.05           # trimmed mean fails past its trim
    assert acc("40%", "median") < acc("0%", "median") - 0.05                   # robust rules lose accuracy at 40%
    br = lambda a: bd[a]["backdoor_rate"]["mean"]
    base = lambda a: bd[a]["backdoor_rate_without_attack"]["mean"]
    assert br("fedavg") - base("fedavg") > 0.4
    assert br("median") < br("fedavg") - 0.3
    assert br("dp_z1") - base("dp_z1") > 0.15                                  # DP does not stop it
    assert min(v["epsilon"] for k, v in R["dp_utility"].items() if k == "4.0") > 6
    assert R["inversion"]["0.0"]["mean_cosine"]["mean"] > 0.999
    assert abs(R["inversion"]["2.0"]["mean_cosine"]["mean"]) < 0.05
    mi = R["membership"]
    assert mi["0.0"]["auc"]["mean"] > mi["4.0"]["auc"]["mean"]
    assert mi["0.0"]["accuracy"]["mean"] > mi["4.0"]["accuracy"]["mean"]


def test_no_em_dashes():
    for f in FILES + [str(p.relative_to(ROOT)) for p in list((ROOT / "fl").glob("*.py")) + list((ROOT / "tests").glob("*.py"))]:
        assert chr(0x2014) not in (ROOT / f).read_text(), f


def test_readme_credit_line_and_limits():
    t = (ROOT / "README.md").read_text()
    assert "Built with Claude Code." in t and "reviewed by Andrew" not in t
    assert "## Known limits" in t
    assert "This is not Flower" in t


def test_standard_library_only_and_no_network():
    allowed = set(sys.stdlib_module_names) | {"fl"}
    banned = {"socket", "urllib", "http", "requests", "subprocess", "ctypes"}
    for path in (ROOT / "fl").glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module.split(".")[0]]
            for n in names:
                assert n in allowed, f"{path.name} imports {n}"
                assert n not in banned, f"{path.name} imports {n}"
