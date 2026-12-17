from dataclasses import dataclass
from functools import lru_cache, wraps
from pathlib import Path

import pandas as pd

from soapgraph.paperlib.paths import (
    HumanPairWisePaths,
    HumanQAPaths,
    JudgeAgreementPaths,
    JudgementPaths,
    QAEvaluationsPaths,
    QuestionsPaths,
    SOAPNotesPaths,
)
from soapgraph.paperlib.sharedvars import (
    ABLATIONS,
    DISCHARGE_NOTES_PATH,
    PAIRWISE_WINNERS,
    PANEL_SAMPLE_PATH,
    PIPELINES,
    QA_ANSWERS,
)


def as_id(values: pd.Series) -> pd.Series:
    """One dtype for every id column, so no join depends on which loader produced the frame."""
    return values.astype(str).str.strip()


def not_found(path: Path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Expected file not found {path}")
    return path


def cell_coverage(dataframe, by, key=("hadm_id",)) -> pd.DataFrame:
    cells = dataframe.groupby(list(by), observed=True)
    coverage = cells.agg(rows=("hadm_id", "size"), admissions=("hadm_id", "nunique"))
    coverage["duplicated"] = cells[list(key)].apply(lambda cell: cell.duplicated().sum())
    return coverage.reset_index()


def with_paths(registry):
    def decorator(function):
        @wraps(function)
        def wrapper(*args, paths=None, strict=True, **kwargs):
            paths = paths or registry()
            if strict and paths.missing:
                found = sum(len(f) for k in paths.files.values() for f in k.values())
                raise FileNotFoundError(
                    f"Some paths were not found, failing; {len(paths.missing)}/{found}, missing: {paths.missing[0]}"
                )
            return function(*args, paths=paths, **kwargs)

        return wrapper

    return decorator


def file_reader(path: Path) -> pd.DataFrame:
    if not path:
        raise ValueError("Missing file path")
    path = not_found(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)

    raise ValueError("Unexpected file format")


def select(available, requested) -> list:
    if requested is None:
        return list(available)
    requested = [requested] if isinstance(requested, str) else list(requested)
    missing = [key for key in requested if key not in set(available)]
    if missing:
        raise KeyError(f"{missing} not found in list of available paths {available}")
    return requested


@with_paths(SOAPNotesPaths)
def load_soap_notes(pipeline=None, backbone=None, paths=None) -> pd.DataFrame:
    dataframes = []
    for p in select(paths.files, pipeline):
        for b in select(paths.files[p], backbone):
            for path in paths.files[p][b]:
                dataframe = file_reader(path)
                dataframe["hadm_id"] = as_id(dataframe["hadm_id"])
                dataframe["pipeline"] = p
                dataframe["backbone"] = b
                dataframes.append(dataframe)
    return pd.concat(dataframes, ignore_index=True)


@with_paths(QAEvaluationsPaths)
def load_qa(judge=None, pipeline=None, backbone=None, paths=None) -> pd.DataFrame:
    pipelines = select(PIPELINES + ABLATIONS, pipeline)
    dataframes = []
    for judge_ in select(paths.files, judge):
        for back_ in select(paths.files[judge_], backbone):
            for path in paths.files[judge_][back_]:
                belongs_to = path.parent.name
                if belongs_to not in pipelines:
                    continue
                dataframe = file_reader(path)
                if set(dataframe["approach"].unique()) != {belongs_to}:
                    raise ValueError(f"Path disagrees with the approach for {path}")
                dataframe["hadm_id"] = as_id(dataframe["hadm_id"])
                dataframe["id"] = as_id(dataframe["id"])
                dataframe["judge"] = judge_
                dataframe["pipeline"] = belongs_to
                dataframe["backbone"] = back_
                dataframes.append(dataframe)

    qa_results = pd.concat(dataframes, ignore_index=True)
    requested = set(select(paths.files, judge))
    loaded = set(qa_results["judge"].unique())
    if loaded != requested:
        raise ValueError(f"asked for the judges {sorted(requested)}, the frame carries {sorted(loaded)}")
    for column in ["predicted", "answer"]:
        unknown = set(qa_results[column].dropna().unique()) - set(QA_ANSWERS)
        if unknown:
            raise ValueError(f"`{column}` carries labels outside {QA_ANSWERS}: {sorted(unknown)}")
    return qa_results


@dataclass(frozen=True)
class QuestionSets:

    golden: pd.DataFrame
    derived: pd.DataFrame

    @property
    def golden_ids(self) -> set:
        return set(self.golden["id"])

    @property
    def derived_ids(self) -> set:
        return set(self.derived["id"])


@with_paths(QuestionsPaths)
def load_question_sets(pipeline=None, backbone=None, paths=None) -> QuestionSets:
    discharge_questions = file_reader(paths.golden)
    discharge_questions["hadm_id"] = as_id(discharge_questions["hadm_id"])
    discharge_questions["id"] = as_id(discharge_questions["id"])

    dataframes = []
    for p in select(paths.files, pipeline):
        for b in select(paths.files[p], backbone):
            for path in paths.files[p][b]:
                dataframe = file_reader(path)
                dataframe["hadm_id"] = as_id(dataframe["hadm_id"])
                dataframe["id"] = as_id(dataframe["id"])
                dataframe["pipeline"] = p
                dataframe["backbone"] = b
                dataframes.append(dataframe)
    derived_questions = pd.concat(dataframes, ignore_index=True)

    overlap = set(discharge_questions["id"]) & set(derived_questions["id"])
    if overlap:
        raise ValueError(
            f"There's an overlap between questions, it appears both in the discharge derived questions and derived set: {overlap}"
        )

    return QuestionSets(golden=discharge_questions, derived=derived_questions)


@with_paths(JudgementPaths)
def load_judgements(judge=None, backbone=None, keep_rationale: bool = False, paths=None) -> pd.DataFrame:
    dataframes = []
    for j in select(paths.files, judge):
        for b in select(paths.files[j], backbone):
            for path in paths.files[j][b]:
                dataframe = file_reader(path)
                dataframe["hadm_id"] = as_id(dataframe["hadm_id"])
                if not keep_rationale:
                    dataframe = dataframe.drop(columns=["rationale"], errors="ignore")
                if sorted({*dataframe["model_a"], *dataframe["model_b"]}) != sorted(path.parent.name.split("_vs_")):
                    raise ValueError(f"Path disagrees with the comparison (vs) for {path}")
                dataframe = dataframe.rename(
                    columns={"judge": "judge_raw", "model": "backbone_display", "evaluation_type": "criterion"}
                ).drop(columns=["approach"], errors="ignore")
                unknown = set(dataframe["winner"].astype(str).unique()) - PAIRWISE_WINNERS
                if unknown:
                    raise ValueError(f"{path}: `winner` carries {sorted(unknown)}, outside {sorted(PAIRWISE_WINNERS)}")
                dataframe["judge"] = j
                dataframe["backbone"] = b
                dataframes.append(dataframe)
    return pd.concat(dataframes, ignore_index=True)


def load_panel(judge=None, backbone=None, keep_rationale: bool = False, paths=None, strict=True) -> pd.DataFrame:
    return load_judgements(
        judge=judge,
        backbone=backbone,
        keep_rationale=keep_rationale,
        paths=paths or JudgeAgreementPaths(),
        strict=strict,
    )


def load_panel_sample() -> pd.DataFrame:
    dataframe = file_reader(PANEL_SAMPLE_PATH)
    dataframe["hadm_id"] = as_id(dataframe["hadm_id"])
    return dataframe


@with_paths(HumanPairWisePaths)
def load_pairwise_human_protocol(paths=None) -> pd.DataFrame:
    win_maps = {"soapgraph": "soapgraph", "naive": "naive", "baseline": "naive"}
    protocol_winners = {"soapgraph", "naive"}
    dataframes = []
    paths = paths.files
    if not paths["llm"]:
        raise ValueError("no LLM judge export matched Config.llm_judge_panel; the protocol frame would be humans only")
    human_evals = file_reader(paths["human"]["ratings"][0])
    human_evals["is_human"] = True
    if not human_evals[~human_evals["rater_name"].isin(["Rater 1", "Rater 2"])].empty:
        raise ValueError("Human pairwise evaluation names mismatch expectation")
    human_evals["rater"] = human_evals["rater_name"]
    human_evals["winner"] = human_evals["winner_method"]
    dataframes.append(human_evals.drop(columns=["user_id", "rater_name", "criterion"], errors="ignore"))
    for judge in paths["llm"]:
        for path in paths["llm"][judge]:
            dataframe = file_reader(path)
            dataframe["rater"] = judge
            dataframe["is_human"] = False
            dataframes.append(dataframe.drop(columns=["user_id"], errors="ignore"))

    dataframes = pd.concat(dataframes, ignore_index=True)
    winners = dataframes["winner"].astype(str).str.lower()
    unknown = set(winners.unique()) - set(win_maps)
    if unknown:
        raise ValueError(f"Winner carries elements outside of {sorted(win_maps)}")
    dataframes["winner"] = winners.map(win_maps)
    if set(dataframes["winner"].unique()) - protocol_winners:
        raise ValueError(f"Some data is inconsistent in the human protocol pairwise evaluation {protocol_winners}")

    return dataframes


def load_discharge_notes(columns=None) -> pd.DataFrame:
    if columns is not None and not isinstance(columns, list):
        raise ValueError("Columns must be a list")
    dataframe = pd.read_csv(not_found(DISCHARGE_NOTES_PATH), usecols=columns)
    for column in ("hadm_id", "note_id"):
        if column in dataframe.columns:
            dataframe[column] = as_id(dataframe[column])
    return dataframe


@lru_cache(maxsize=1)
def note_id_to_hadm() -> dict:
    """`note_id` → `hadm_id`, for 01's cohort tables.

    The protocol frame does not need it: `source` is already the cluster key there.
    """
    frame = load_discharge_notes(columns=["note_id", "hadm_id"]).dropna(subset=["note_id", "hadm_id"])
    return dict(zip(frame["note_id"], frame["hadm_id"]))


@with_paths(HumanQAPaths)
def load_qa_human(paths=None) -> pd.DataFrame:
    exports = [file_reader(path) for batch in paths.files.values() for group in batch.values() for path in group]
    if not exports:
        raise FileNotFoundError(f"no clinician exports under {paths.path}")

    human_qa_cols = ["rater", "hadm_id", "phase", "id"]

    responses = pd.concat(exports, ignore_index=True)
    responses["hadm_id"] = as_id(responses["hadm_id"])
    responses["id"] = responses["question_key"].astype(str)
    responses = responses.rename(columns={"human_answer": "human", "user_id": "rater"})
    responses["rater"] = responses["rater"].astype(str)

    unknown = set(responses["human"].astype(str).unique()) - set(QA_ANSWERS)
    if unknown:
        raise ValueError(f"`human_answer` carries {sorted(unknown)}, outside {QA_ANSWERS}")
    if not responses["phase"].isin([1, 2]).all():
        raise ValueError("`phase` is 1 (note interrogated) or 2 (summary interrogated)")
    duplicated = responses.duplicated(human_qa_cols)
    if duplicated.any():
        raise ValueError(f"{duplicated.sum()} rows share {human_qa_cols}; an annotator answered twice")
    return responses
