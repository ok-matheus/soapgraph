# pylint: disable=too-many-arguments,too-many-positional-arguments
from dataclasses import dataclass
from pathlib import Path
import re

import pandas as pd

from soapgraph.paperlib.paths import tables_dir

MISSING = "--"
MINUS = re.compile(r"(?<![\w.])-(?=\d)")  # a sign on a number, never a hyphen in Phi-4 or a range in 1.25-2x
ESCAPE = re.compile(r"(?<!\\)([%&_])")  # escape once: a label may already carry \% or \_
RULES = ("toprule", "midrule", "bottomrule")
RECORDED: dict[str, "Recorded"] = {}
# First line of a values file that is \input on its own, so write_values_index leaves it out of values.tex
STANDALONE = "% standalone: \\input on its own, not part of values.tex"


@dataclass(frozen=True)
class Recorded:
    notebook: str
    value: str


def fmt_ci(interval, dp: int = 2) -> str:
    return f"{interval.point:.{dp}f} [{interval.low:.{dp}f}, {interval.high:.{dp}f}]"


def fmt_pct(value, dp: int = 1) -> str:
    return f"{value:.{dp}f}"


def fmt_p(value) -> str:
    return "$<$0.001" if value < 0.001 else f"{value:.3f}"


def fmt_n(value) -> str:
    return f"{int(value):,}".replace(",", "\\,")


def stars(q) -> str:
    if pd.isna(q):
        return ""
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def latex_escape(value) -> str:
    if pd.isna(value):
        return MISSING
    text = ESCAPE.sub(r"\\\1", str(value))
    return MINUS.sub("$-$", text)


def macro_name(name: str) -> str:
    macro = "".join(part.capitalize() for part in re.split(r"[^A-Za-z]+", name) if part)
    if not macro:
        raise ValueError(f"`{name}` has no letters; a LaTeX macro name cannot be built from it")
    return macro


def record(name: str, value, notebook: str) -> str:
    macro = macro_name(name)
    if macro in RECORDED and RECORDED[macro].notebook != notebook:
        raise ValueError(f"{macro} was recorded by {RECORDED[macro].notebook}, now {notebook}")
    RECORDED[macro] = Recorded(notebook=notebook, value=latex_escape(value))  # same escaping the tables get
    return macro


def write_lines(label: str, lines) -> Path:
    path = tables_dir() / f"{label}.tex"
    path.write_text("\n".join(lines) + "\n")
    return path


def flush_values(notebook: str, standalone: bool = False) -> Path:
    recorded = {macro: entry for macro, entry in RECORDED.items() if entry.notebook == notebook}
    lines = [
        rf"\expandafter\def\csname {macro}\endcsname{{{entry.value}}}" for macro, entry in sorted(recorded.items())
    ]
    return write_lines(f"values-{notebook}", ([STANDALONE] if standalone else []) + lines)


def write_values_index() -> Path:
    """One self-contained file: stubs first, then every definition inlined. No nested \\input."""
    values = [path for path in sorted(tables_dir().glob("values-*.tex")) if not path.read_text().startswith(STANDALONE)]
    definitions = [line for path in values for line in path.read_text().splitlines() if line.strip()]
    macros = sorted({match for line in definitions for match in re.findall(r"\\csname (\w+)\\endcsname", line)})
    lines = [rf"\providecommand{{\{macro}}}{{\textbf{{??}}}}" for macro in macros] + definitions
    return write_lines("values", lines)


def header(name) -> str:
    """A column label, capitalised. A one-letter first word is a statistical symbol
    (n, q) and is left alone, as is a label that opens with math or a control sequence."""
    text = latex_escape(name)
    first = text.split(" ", 1)[0]
    if len(first) > 1 and text[:1].isascii() and text[:1].isalpha() and text[:1].islower():
        return text[:1].upper() + text[1:]
    return text


def formatted(dataframe, highlight=None) -> pd.DataFrame:
    cells = dataframe.map(latex_escape)
    if highlight is not None:
        for position, row in cells.iterrows():
            column = highlight(dataframe.loc[position])
            if column is not None:
                cells.at[position, column] = rf"\textbf{{{row[column]}}}"
    return cells.rename(columns={column: rf"\textbf{{{header(column)}}}" for column in cells.columns})


def tabular(dataframe, column_format=None) -> str:
    """A `tabular*` spanning the measure, so a narrow table does not sit visibly
    shorter than a wide one in the same document. `\\extracolsep{\\fill}` distributes the
    slack between columns; a table wider than the measure is unaffected and still needs
    a smaller font or tighter `\\tabcolsep` at the call site."""
    column_format = column_format or "l" + "c" * (len(dataframe.columns) - 1)
    body = dataframe.style.hide(axis="index").to_latex(hrules=True, column_format=column_format).strip()
    body = body.replace(
        rf"\begin{{tabular}}{{{column_format}}}",
        rf"\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}{column_format}}}",
        1,
    )
    return body.replace(r"\end{tabular}", r"\end{tabular*}")


def with_separators(body: str, breaks) -> str:
    """A rule before every new block. Runs while the body is still booktabs — `\\midrule` is the anchor."""
    lines = body.splitlines()
    start = lines.index(r"\midrule") + 1
    for offset, position in enumerate(breaks):
        lines.insert(start + position + offset, r"\midrule")
    return "\n".join(lines)


def with_groups(body: str, groups) -> str:
    """A spanning label over each run of columns named `<group> <column>`, whose own headers keep only `<column>`."""
    lines = body.splitlines()
    position = lines.index(r"\toprule") + 1
    cells = lines[position].removesuffix(r"\\").strip().split(" & ")
    spans = []
    while cells:
        group = next((g for g in groups if cells[0].startswith(rf"\textbf{{{latex_escape(g)} ")), None)
        size = 1
        if group is not None:
            prefix = rf"\textbf{{{latex_escape(group)} "
            size = next((i for i, cell in enumerate(cells) if not cell.startswith(prefix)), len(cells))
        spans.append((group, cells[:size]))
        cells = cells[size:]
    over = [rf"\multicolumn{{{len(run)}}}{{c}}{{\textbf{{{latex_escape(g)}}}}}" if g else "" for g, run in spans]
    under = []
    for group, run in spans:
        prefix = rf"\textbf{{{latex_escape(group)} " if group else ""
        under += [rf"\textbf{{{cell.removeprefix(prefix)}" if group else cell for cell in run]
    lines[position : position + 1] = [" & ".join(over) + r" \\", " & ".join(under) + r" \\"]
    return "\n".join(lines)


def as_hline(body: str) -> str:
    for rule in RULES:
        body = body.replace(f"\\{rule}", r"\hline")
    return body


def indented_rows(dataframe, group: str) -> pd.DataFrame:
    """A `\\textit{}` heading row per block, its members indented — one label column."""
    columns = [column for column in dataframe.columns if column != group]
    rows = []
    for name, block in dataframe.groupby(group, sort=False, observed=True):
        heading = {column: "" for column in columns}
        heading[columns[0]] = rf"\textit{{{name}}}"
        rows.append(heading)
        for _, row in block[columns].iterrows():
            member = row.to_dict()
            member[columns[0]] = rf"\hspace{{3mm}} {row[columns[0]]}"
            rows.append(member)
    return pd.DataFrame(rows, columns=columns)


def blocked_rows(dataframe, group: str) -> tuple:
    """The group in its own column, printed once per block — the style both documents already use."""
    rows = dataframe.copy()
    first = ~rows[group].duplicated()
    rows[group] = rows[group].mask(~first, "")
    return rows, [position for position, new in enumerate(first) if new and position]


def write(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    dataframe, label: str, notebook: str, column_format=None, highlight=None, rules="hline", breaks=(), groups=()
) -> Path:
    body = tabular(formatted(dataframe, highlight), column_format)
    if groups:
        body = with_groups(body, groups)
    if breaks:
        body = with_separators(body, breaks)
    if rules == "hline":
        body = as_hline(body)
    elif rules != "booktabs":
        raise ValueError(f"rules is 'hline' or 'booktabs', not {rules!r}")
    return write_lines(label, [rf"% GENERATED by {notebook} -- do not edit by hand", body])


def write_grouped(dataframe, label: str, notebook: str, group: str, column_format=None, rules="hline") -> Path:
    return write(indented_rows(dataframe, group), label, notebook, column_format, rules=rules)


def write_blocked(dataframe, label: str, notebook: str, group: str, column_format=None, rules="hline") -> Path:
    rows, breaks = blocked_rows(dataframe, group)
    return write(rows, label, notebook, column_format, rules=rules, breaks=breaks)
