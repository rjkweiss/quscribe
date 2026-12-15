"""
Tests for tools/realset/survey_boxes.py (no network).
"""

import importlib.util
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "realset"
sys.path.insert(0, str(TOOLS))
spec = importlib.util.spec_from_file_location(
    "survey_boxes", TOOLS / "survey_boxes.py"
)
survey = importlib.util.module_from_spec(spec)
sys.modules["survey_boxes"] = survey
spec.loader.exec_module(survey)

QUANTIKZ = r"""
\begin{figure}
\begin{quantikz}
\lstick{$a$} & \gate{H} & \gate[wires=3]{\mathrm{QFT}^\dagger}
  & \gate[2]{U_f} & \gate{R_y(\theta)} & \gate{G(1/3)} & \meter{} \\
\lstick{$b$} & \qw & & & \ctrl{-1} & \gate{\Had} & \qw \\
& \gategroup[3,steps=2,style={dashed}]{Oracle} \qw & & \qw & \qw & \qw
\end{quantikz}
\caption{An example circuit with a QFT block.}
\end{figure}
\newcommand{\Had}{H}
"""

QCIRCUIT = r"""
\Qcircuit @C=1em @R=.7em {
& \multigate{2}{MAJ} & \gate{X} & \qw \\
& \ghost{MAJ} & \qw & \qw \\
& \ghost{MAJ} & \qw & \qw \gategroup{1}{2}{3}{3}{.7em}{--}
}
"""


def test_blocks_are_found_and_plain_gates_skipped():
    uses = survey.survey_paper("2501.00001", {"a.tex": QUANTIKZ})
    found = {(u.label, u.width, u.kind) for u in uses}
    assert ("QFT^\\dagger", 3, "box") in found
    assert ("U_f", 2, "box") in found
    assert ("G(1/3)", 1, "box") in found
    assert ("Oracle", 3, "group") in found
    labels = {u.label for u in uses}
    assert not labels & {"H", "R_y(\\theta)"}
    assert all(u.caption.startswith("An example circuit") for u in uses)


def test_qcircuit_multigate_width_and_numeric_groups():
    uses = survey.survey_paper("2501.00002", {"b.tex": QCIRCUIT})
    assert [(u.label, u.width) for u in uses] == [("MAJ", 3)]


def test_summary_ranks_by_papers_and_flags_benchmark_blocks():
    uses = (survey.survey_paper("p1", {"a.tex": QUANTIKZ})
            + survey.survey_paper("p2", {"a.tex": QUANTIKZ})
            + survey.survey_paper("p3", {"b.tex": QCIRCUIT}))
    table = survey.summarize(uses, benchmark_families={"MAJ"})
    rows = [line for line in table.splitlines() if line.startswith("| `")]
    assert rows[0].split("|")[2].strip() == "2"
    maj = next(line for line in rows if "`MAJ`" in line)
    assert "**yes**" in maj
    assert survey.label_family("G(1/3)") == "G"
