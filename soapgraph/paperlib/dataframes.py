from itertools import combinations
from json import JSONDecodeError, loads
import re

import pandas as pd

from soapgraph.config import Config
from soapgraph.modeling.pipelines import NaivePipeline, SOAPGraphPipeline
from soapgraph.modeling.pipelines.pipelines import Pipeline
from soapgraph.modeling.pipelines.soapgraph_medsecid import MedSecIdGraphPipeline
from soapgraph.paperlib.loaders import (
    load_discharge_notes,
    load_judgements,
    load_pairwise_human_protocol,
    load_panel,
    load_qa,
    load_qa_human,
    load_question_sets,
    load_soap_notes,
    note_id_to_hadm,
)
from soapgraph.paperlib.metrics import (
    CEF_METRICS,
    cef_scores,
    facts_per_1k,
    token_count,
)
from soapgraph.paperlib.sharedvars import PIPELINES, SOAP_SECTIONS

NOTES_IDENTITY_COLUMNS = ["pipeline", "backbone"]
VEREDICT_COLUMNS = ["judge", "backbone", "pair", "hadm_id", "section", "criterion"]
SEARCH_JSON = re.compile(r"""["']\s*:\s*["']""")
QA_SCORES = ["judge", "pipeline", "backbone", "hadm_id"]
QA_AUDIT_KEYS = ["judge", "pipeline", "backbone"]


def is_json_check(text) -> bool:
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return False
    try:
        loads(stripped)
    except JSONDecodeError:
        return bool(SEARCH_JSON.search(stripped))
    return True


def get_analysable_rows(dataframe, columns) -> set:
    covered = dataframe.groupby(columns, observed=True)["hadm_id"].unique()
    if covered.empty:
        raise ValueError("Nothing is covered as part of analysis")
    return set.intersection(*(set(admissions) for admissions in covered))


# Columns build_notes derives from the SOAP section text. A notes table shipped without that
# text carries these precomputed instead, so every
# downstream filter -- usable_notes, pair_complete, the QA restriction -- behaves identically.
# Only what is actually read downstream is required: `status` gates usable_notes and every
# notebook, and notebook 02 reads the two lengths. has_json_drift, sections_populated and
# context_tokens are inputs to deriving `status`, so they are not needed once it is precomputed.
NOTES_DERIVED_COLUMNS = [
    "res_length",
    "source_tokens",
    "status",
]


def repeated_patient_admissions() -> set:
    """Admissions of patients sampled more than once. The graph's patient node is shared across a
    patient's admissions, so each of these notes may carry the other visit's information."""
    cohort = pd.read_csv(Config.interim_data_dir / "test_admissions.csv", dtype=str)
    owners = pd.read_csv(
        Config.interim_data_dir / "note" / "discharge.csv", usecols=["subject_id", "hadm_id"], dtype=str
    ).drop_duplicates()
    sampled = cohort.merge(owners, on="hadm_id")
    return set(sampled.loc[sampled["subject_id"].duplicated(keep=False), "hadm_id"])


def medsecid_shared_admissions() -> set:
    """Admissions whose discharge note is also a MedSecId note: the section classifier was trained on its
    sections, so the note is out of every analysis of the arm that classifier types."""
    path = Config.medsecid_interim_dir / "shared_admissions.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: build it with `make medsecid_corpus`")
    return set(pd.read_csv(path, dtype=str)["hadm_id"])


def build_notes(dataframe=None, min_tokens_proportion: float = 0.01) -> pd.DataFrame:
    dataframe = dataframe.copy() if dataframe is not None else load_soap_notes()
    dataframe = dataframe[~dataframe["hadm_id"].astype(str).isin(repeated_patient_admissions())]
    dataframe = dataframe[
        ~(
            dataframe["pipeline"].eq(MedSecIdGraphPipeline.label)
            & dataframe["hadm_id"].astype(str).isin(medsecid_shared_admissions())
        )
    ]

    if not set(SOAP_SECTIONS).issubset(dataframe.columns):
        missing = [c for c in NOTES_DERIVED_COLUMNS if c not in dataframe.columns]
        if missing:
            raise ValueError(
                "Notes carry neither the SOAP section text nor the precomputed columns "
                f"{missing}. Regenerate data/results/notes from the source discharge notes, "
                "or use a notes table produced by the packaging script."
            )
        return assert_uniqueness(dataframe, NOTES_IDENTITY_COLUMNS + ["hadm_id"])

    for sec in SOAP_SECTIONS:
        dataframe[sec] = dataframe[sec].fillna("").astype(str)

    sections = dataframe[SOAP_SECTIONS]
    dataframe["has_json_drift"] = sections.map(is_json_check).any(axis=1)
    dataframe["sections_populated"] = sections.apply(lambda column: column.str.strip().ne("")).sum(axis=1)
    dataframe["text"] = sections.agg(" ".join, axis=1).str.strip()
    dataframe["res_length"] = dataframe["text"].map(token_count)
    if "original_document_length" not in dataframe:
        source = load_discharge_notes(columns=["hadm_id", "text"]).drop_duplicates("hadm_id").set_index("hadm_id")
        dataframe["original_document_length"] = (
            dataframe["hadm_id"].astype(str).map(source["text"].map(Pipeline.estimate_tokens))
        )
    dataframe["source_tokens"] = pd.to_numeric(dataframe["original_document_length"])
    dataframe["source_tokens"] = dataframe["source_tokens"].fillna(
        dataframe["hadm_id"].map(dataframe.groupby("hadm_id")["source_tokens"].first())
    )
    sectioned = dataframe.get("sectioned_soap_context_tokens", pd.Series(index=dataframe.index, dtype=object))
    dataframe["context_tokens"] = [
        sum(v for v in section.values() if v is not None) if isinstance(section, dict) else source
        for section, source in zip(sectioned, dataframe["source_tokens"])
    ]
    dataframe["status"] = categorize_generation(dataframe, min_tokens_proportion)

    dataframe = dataframe.drop(columns=["model", "original_document_length"], errors="ignore")

    return assert_uniqueness(dataframe, NOTES_IDENTITY_COLUMNS + ["hadm_id"])


def usable_notes(notes=None) -> pd.DataFrame:
    notes = build_notes() if notes is None else notes
    return notes.loc[notes["status"].eq("keep"), ["pipeline", "backbone", "hadm_id"]]


def pair_complete(notes=None) -> pd.DataFrame:
    kept = usable_notes(notes)
    pairs = kept.merge(kept, on=["backbone", "hadm_id"], suffixes=("_first", "_second"))
    pairs = pairs[pairs["pipeline_first"] < pairs["pipeline_second"]]
    pairs["pair"] = pairs["pipeline_first"] + "_vs_" + pairs["pipeline_second"]
    return pairs[["backbone", "pair", "hadm_id"]]


def categorize_generation(dataframe, min_token_proportion: float = 0.01, min_tokens: int = 50) -> pd.Series:
    status = pd.Series("keep", index=dataframe.index)
    proportion = dataframe["res_length"] / dataframe["source_tokens"]
    status[proportion.lt(min_token_proportion) | dataframe["res_length"].lt(min_tokens)] = "small_generation"

    status[dataframe["sections_populated"].lt(3) | dataframe["has_json_drift"]] = "structural_failure"
    status[dataframe["text"].str.strip().eq("")] = "missing"
    return status


def assert_uniqueness(dataframe, columns) -> pd.DataFrame:
    duplicated = dataframe.duplicated(list(columns))
    if duplicated.any():
        raise ValueError(f"{list(columns)} is not unique, {duplicated.sum()} duplicated rows")
    return dataframe


def build_note_lengths(dataframe=None) -> pd.DataFrame:
    dataframe = dataframe.copy() if dataframe is not None else build_notes()
    dataframe = dataframe[dataframe["status"].eq("keep")]
    lengths = dataframe.melt(
        id_vars=list(NOTES_IDENTITY_COLUMNS + ["hadm_id", "source_tokens"]),
        value_vars=SOAP_SECTIONS,
        var_name="section",
        value_name="section_text",
    )
    lengths["tokens"] = lengths["section_text"].map(token_count)

    baseline = lengths[lengths["pipeline"].eq(NaivePipeline.label)]
    baseline = baseline[["hadm_id", "backbone", "section", "tokens"]].rename(columns={"tokens": "naive_tokens"})
    lengths = lengths.merge(baseline, on=["hadm_id", "backbone", "section"], how="left", validate="many_to_one")
    lengths["ratio_vs_naive"] = lengths["tokens"] / lengths["naive_tokens"].mask(lengths["naive_tokens"].eq(0))

    return assert_uniqueness(lengths.drop(columns="section_text"), NOTES_IDENTITY_COLUMNS + ["hadm_id", "section"])


def build_qa_items(dataframe=None, notes=None, questions=None, restrict: bool = True) -> pd.DataFrame:
    dataframe = dataframe.copy() if dataframe is not None else load_qa()
    questions = questions if questions is not None else load_question_sets()

    dataframe = dataframe.rename(columns={"source_document_type": "answered_against"})
    orphans = set(dataframe["id"]) - questions.golden_ids - questions.derived_ids
    if orphans:
        raise ValueError(f"{len(orphans)} questions are not in the golden ids nor in the soap generated question ids")
    dataframe["direction"] = dataframe["id"].isin(questions.golden_ids).map({True: "golden", False: "derived"})
    dataframe["is_idk"] = dataframe["predicted"].eq("IDK")
    dataframe["is_no"] = dataframe["predicted"].eq("NO")
    if restrict:
        dataframe = dataframe.merge(usable_notes(notes), on=["pipeline", "backbone", "hadm_id"], how="inner")
    return assert_uniqueness(dataframe, ["pipeline", "judge", "backbone", "hadm_id", "id"])


def build_qa_scores(dataframe=None) -> pd.DataFrame:
    dataframe = dataframe.copy() if dataframe is not None else build_qa_items()
    scores = cef_scores(dataframe, QA_SCORES)
    return assert_uniqueness(scores, QA_SCORES)


def build_qa_gaps(dataframe=None, pipelines=PIPELINES) -> pd.DataFrame:  # pylint: disable=dangerous-default-value
    dataframe = dataframe.copy() if dataframe is not None else build_qa_scores()
    uniqueness_columns = ["judge", "backbone", "hadm_id", "metric"]

    evaluations = dataframe.melt(
        id_vars=list(QA_SCORES), value_vars=list(CEF_METRICS), var_name="metric", value_name="score"
    )
    evaluations = evaluations.pivot_table(index=uniqueness_columns, columns="pipeline", values="score").reset_index()
    missing = set(pipelines) - set(evaluations.columns)
    if missing:
        raise ValueError(f"{sorted(missing)} produced no scores; contrasts would be silently absent")

    for first, second in combinations(pipelines, 2):
        evaluations[f"{second}_minus_{first}"] = evaluations[second] - evaluations[first]

    return assert_uniqueness(evaluations.rename_axis(columns=None), uniqueness_columns)


def build_qa_density(qa_items=None, notes=None) -> pd.DataFrame:
    qa_items = qa_items.copy() if qa_items is not None else build_qa_items()
    notes = notes.copy() if notes is not None else build_notes()

    golden_questions = qa_items[qa_items["direction"].eq("golden")]
    density = golden_questions.assign(recovered=golden_questions["predicted"].eq("YES"))

    density = density.groupby(list(QA_SCORES), observed=True)["recovered"].sum().reset_index()
    density = density.merge(
        notes[list(NOTES_IDENTITY_COLUMNS) + ["hadm_id", "res_length"]],
        on=list(NOTES_IDENTITY_COLUMNS) + ["hadm_id"],
        validate="many_to_one",
    )

    density["facts_per_1k"] = facts_per_1k(density["recovered"], density["res_length"])

    return assert_uniqueness(density, QA_SCORES)


def qa_answer_audit(dataframe=None, notes=None, questions=None, expected: int = None) -> pd.DataFrame:
    """Every answer on disk against every answer that reaches a table.

    `build_qa_items` restricts to usable notes, so an answer whose note the cohort filter rejected
    leaves no trace in the scores. This counts that drop per cell, next to the admissions the
    evaluator left half answered and the ones it never started because the golden set is missing them.
    """
    dataframe = load_qa() if dataframe is None else dataframe.copy()
    questions = load_question_sets() if questions is None else questions
    expected = int(Config.num_questions) if expected is None else expected
    identity = list(NOTES_IDENTITY_COLUMNS) + ["hadm_id"]

    dataframe["direction"] = dataframe["id"].isin(questions.golden_ids).map({True: "golden", False: "derived"})
    kept = usable_notes(notes)
    analysed = dataframe.merge(kept, on=identity, how="inner")

    asked = analysed.pivot_table(index=QA_AUDIT_KEYS + ["hadm_id"], columns="direction", values="id", aggfunc="size")
    partial = asked.reindex(columns=["golden", "derived"]).fillna(0).ne(expected).any(axis=1)

    golden_admissions = set(questions.golden["hadm_id"])
    startable = kept.merge(questions.derived[identity].drop_duplicates(), on=identity, how="inner")
    startable = startable[startable["hadm_id"].isin(golden_admissions)]
    startable = pd.concat(
        [startable.assign(judge=judge) for judge in sorted(dataframe["judge"].unique())], ignore_index=True
    )
    started = analysed[QA_AUDIT_KEYS + ["hadm_id"]].drop_duplicates().assign(answered=True)
    startable = startable.merge(started, on=QA_AUDIT_KEYS + ["hadm_id"], how="left")
    unanswered = startable[startable["answered"].isna()]

    audit = pd.DataFrame(
        {
            "on_disk": dataframe.groupby(QA_AUDIT_KEYS, observed=True).size(),
            "analysed": analysed.groupby(QA_AUDIT_KEYS, observed=True).size(),
            "admissions": analysed.groupby(QA_AUDIT_KEYS, observed=True)["hadm_id"].nunique(),
            "partial_admissions": partial.groupby(level=QA_AUDIT_KEYS, observed=True).sum(),
            "unanswered_admissions": unanswered.groupby(QA_AUDIT_KEYS, observed=True)["hadm_id"].nunique(),
        }
    ).fillna(0)
    audit["dropped_unusable_note"] = audit["on_disk"] - audit["analysed"]

    orphans = kept[~kept["hadm_id"].isin(golden_admissions)]
    orphans = orphans.groupby(list(NOTES_IDENTITY_COLUMNS), observed=True)["hadm_id"].nunique()
    audit["notes_without_golden_questions"] = [
        int(orphans.get((pipeline, backbone), 0)) for _, pipeline, backbone in audit.index
    ]

    columns = [
        "on_disk",
        "analysed",
        "dropped_unusable_note",
        "admissions",
        "partial_admissions",
        "unanswered_admissions",
        "notes_without_golden_questions",
    ]
    return audit[columns].astype(int).reset_index()


def build_pairwise_positional(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    judge=None, notes=None, backbone=None, panel: bool = False, strict: bool = True, paths=None
) -> pd.DataFrame:
    loader = load_panel if panel else load_judgements
    dataframe = loader(judge=judge, backbone=backbone, strict=strict, paths=paths)
    dataframe["pair"] = ["_vs_".join(sorted(pair)) for pair in zip(dataframe["model_a"], dataframe["model_b"])]
    dataframe = dataframe.merge(
        pair_complete(notes), on=["backbone", "pair", "hadm_id"], how="inner", validate="many_to_one"
    )
    dataframe["first_shown"] = dataframe["model_a"]
    dataframe["won_first_position"] = dataframe["winner"].eq(dataframe["first_shown"])

    return assert_uniqueness(dataframe, VEREDICT_COLUMNS + ["order"])


def incomplete_orders(dataframe) -> pd.DataFrame:
    orders = order_matrix(dataframe)
    return orders[orders.isna().any(axis=1)].reset_index()


def order_matrix(dataframe) -> pd.DataFrame:
    return dataframe.pivot_table(index=VEREDICT_COLUMNS, columns="order", values="winner", aggfunc="first")


def build_pairwise_verdicts(dataframe=None, **kwargs) -> pd.DataFrame:
    dataframe = build_pairwise_positional(**kwargs) if dataframe is None else dataframe

    orders = order_matrix(dataframe)
    incomplete = orders[orders.isna().any(axis=1)]
    orders = orders.drop(index=incomplete.index)
    if 2 * len(orders) + len(incomplete) != len(dataframe):
        raise ValueError(
            f"{len(dataframe)} order rows do not account for {len(orders)} complete items and "
            f"{len(incomplete)} half items; rows were duplicated or dropped on an unkeyable column"
        )

    veredicts = orders.reset_index()
    veredicts["split"] = veredicts["forward"].ne(veredicts["reversed"])
    veredicts["tie"] = veredicts[["forward", "reversed"]].eq("tie").any(axis=1)
    veredicts["winner"] = veredicts["forward"].mask(veredicts["split"] | veredicts["tie"], "undecided")

    return assert_uniqueness(
        veredicts.drop(columns=["forward", "reversed"]).rename_axis(columns=None), VEREDICT_COLUMNS
    )


def build_qa_human_items(human=None, qa=None, questions=None) -> pd.DataFrame:
    human = load_qa_human() if human is None else human
    qa = load_qa() if qa is None else qa
    questions = load_question_sets() if questions is None else questions
    human_qa_cols = ["rater", "hadm_id", "phase", "id"]  # after canonicalisation, not the raw header

    answers = qa.rename(columns={"predicted": "evaluator_answer", "judge": "evaluator"})
    answers = answers[["hadm_id", "id", "pipeline", "backbone", "evaluator", "evaluator_answer"]]

    items = human.merge(answers, on=["hadm_id", "id", "pipeline", "backbone"], how="inner")
    items["direction"] = items["id"].isin(questions.golden_ids).map({True: "golden", False: "derived"})
    items["agrees"] = items["human"].eq(items["evaluator_answer"])
    return assert_uniqueness(items, human_qa_cols + ["evaluator"])


def normalized_score(dataframe, pipeline: str) -> pd.Series:
    comparison = dataframe["pair"].str.split("_vs_").map(lambda pair: pipeline in pair)
    return dataframe["winner"].map({pipeline: 1, "undecided": 0.5}).fillna(0.0).where(comparison)


def build_protocol_items(dataframe=None, balanced: bool = True) -> pd.DataFrame:
    dataframe = load_pairwise_human_protocol() if dataframe is None else dataframe.copy()
    dataframe["hadm_id"] = dataframe["source"].map(note_id_to_hadm())
    dataframe["prefers_soapgraph"] = dataframe["winner"].eq(SOAPGraphPipeline.label)
    if balanced:
        dataframe = complete_cases(dataframe)
    return assert_uniqueness(dataframe, ["rater", "source", "author", "score_type"])


def complete_cases(dataframe, item=("source", "author", "score_type"), rater="rater") -> pd.DataFrame:
    scored_by = dataframe.groupby(list(item))[rater].transform("nunique")
    return dataframe[scored_by.eq(dataframe[rater].nunique())].reset_index(drop=True)


def item_matrix(dataframe, item, rater, value="winner") -> pd.DataFrame:
    return dataframe.pivot_table(index=list(item), columns=rater, values=value, aggfunc="first").reset_index()


def qa_admissions(notes=None, qa=None) -> set:
    notes = build_notes() if notes is None else notes.copy()
    qa = load_qa() if qa is None else qa
    generated = notes[notes["status"].eq("keep")]
    return get_analysable_rows(generated, ["pipeline", "backbone"]) & get_analysable_rows(
        qa, ["pipeline", "backbone", "judge"]
    )
