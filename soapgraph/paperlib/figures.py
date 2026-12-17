# pylint:disable=unused-import

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import scienceplots  # noqa: F401  — importing registers the styles

from soapgraph.config import Config
from soapgraph.config.paths import slugify_model_name
from soapgraph.paperlib.paths import figures_dir
from soapgraph.paperlib.sharedvars import PAIRWISE_EVALUATION_JUDGES, PIPELINES

STYLE = ["science", "no-latex", str(Path(__file__).parent / "paper.mplstyle")]

TEXT_WIDTH_IN = 6.299
COLUMN_WIDTH_IN = 3.032
WIDTHS = {"column": COLUMN_WIDTH_IN, "text": TEXT_WIDTH_IN}


@dataclass(frozen=True)
class Series:
    color: str
    marker: str
    linestyle: str


BACKBONES = [slugify_model_name(backbone.model_name) for backbone in Config.evaluated_models]

BACKBONE_STYLE = dict(
    zip(
        BACKBONES,
        [
            Series(color="#2a78d6", marker="o", linestyle="-"),
            Series(color="#eb6834", marker="s", linestyle="--"),
            Series(color="#1baf7a", marker="^", linestyle="-."),
            Series(color="#4a3aa7", marker="D", linestyle=":"),
        ],
    )
)

PIPELINE_STYLE = dict(
    zip(
        PIPELINES,
        [
            Series(color="#2a78d6", marker="o", linestyle="-"),
            Series(color="#eb6834", marker="s", linestyle="--"),
            Series(color="#1baf7a", marker="^", linestyle="-."),
        ],
    )
)

JUDGE_STYLE = dict(
    zip(
        PAIRWISE_EVALUATION_JUDGES,
        [
            Series(color="#2a78d6", marker="o", linestyle="-"),
            Series(color="#eb6834", marker="s", linestyle="--"),
            Series(color="#1baf7a", marker="^", linestyle="-."),
            Series(color="#4a3aa7", marker="D", linestyle=":"),
            Series(color="#e34948", marker="v", linestyle=(0, (3, 1, 1, 1))),
        ],
    )
)

# Paul Tol's high-contrast set (SciencePlots "high-contrast"): the two stay apart in grayscale print.
COHORT_STYLE = {
    "Original": Series(color="#2a78d6", marker="o", linestyle="-"),
    "Sampled": Series(color="#eb6834", marker="s", linestyle="--"),
}


def use_style() -> None:
    plt.style.use(STYLE)


def new(width: str = "column", aspect: float = 0.72, **kwargs) -> tuple:
    if width not in WIDTHS:
        raise ValueError(f"width is one of {sorted(WIDTHS)}, not {width!r}")
    inches = WIDTHS[width]
    return plt.subplots(figsize=(inches, inches * aspect), **kwargs)


def order(styles) -> list:
    return list(styles)


def colors(styles) -> dict:
    return {key: series.color for key, series in styles.items()}


def markers(styles) -> dict:
    return {key: series.marker for key, series in styles.items()}


def linestyles(styles) -> dict:
    return {key: series.linestyle for key, series in styles.items()}


def save(figure, name: str, notebook: str, widths=("column",)) -> str:
    unknown = set(widths) - set(WIDTHS)
    if unknown:
        raise ValueError(f"{sorted(unknown)} are not widths; use {sorted(WIDTHS)}")

    drawn_width, drawn_height = figure.get_size_inches()
    aspect = drawn_height / drawn_width
    for width in widths:
        figure.set_size_inches(WIDTHS[width], WIDTHS[width] * aspect)
        figure.savefig(
            figures_dir() / f"{name}-{width}.pdf",
            metadata={"Title": name, "Creator": notebook},
        )
    figure.set_size_inches(drawn_width, drawn_height)
    return rf"\includegraphics[width=\columnwidth]{{../img/{name}-{widths[0]}}}"


def pct(label: str) -> str:
    return label.replace("%", r"\%")
