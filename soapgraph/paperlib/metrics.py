from functools import cache

import pandas as pd
import tiktoken

CEF_METRICS = ("coverage", "conformity", "consistency")
ENCODER = tiktoken.get_encoding("cl100k_base")
VERBOSITY_BANDS = (0.0, 1.25, 2.0, 4.0, float("inf"))
VERBOSITY_LABELS = ("<1.25x", "1.25-2x", "2-4x", ">4x")


@cache
def encoder(text):
    return ENCODER.encode(text)


def token_count(text) -> int:
    if not text:
        return 0
    return len(encoder(text))


def verbosity_band(ratios, edges=VERBOSITY_BANDS, labels=VERBOSITY_LABELS) -> pd.Series:
    return pd.cut(ratios, bins=list(edges), labels=list(labels), include_lowest=True)


def facts_per_1k(recovered, tokens) -> pd.Series:
    return 1000 * recovered / tokens.mask(tokens.eq(0))


def cef_scores(dataframe, get_scores) -> pd.DataFrame:
    """The three MEDIC scores, each 100 - X, one direction of questions each.

    Cross-examination asks the document's questions of the summary and the summary's questions of
    the document. Coverage is the IDK rate of the first, consistency the IDK rate of the second.
    Conformity reads the first only: every generated answer is YES, so a document question the
    summary answers NO is a contradiction, and the mirror case cannot arise. Adding the NO rate of
    the summary's questions would not be conformity -- MEDIC scores that direction as consistency.
    """
    golden = dataframe[dataframe["direction"].eq("golden")].groupby(list(get_scores), observed=True)
    derived = dataframe[dataframe["direction"].eq("derived")].groupby(list(get_scores), observed=True)

    scores = golden.agg(golden_questions=("id", "size"), idk_golden=("is_idk", "mean"), no_golden=("is_no", "mean"))
    scores = scores.join(
        derived.agg(derived_questions=("id", "size"), idk_derived=("is_idk", "mean")), how="outer"
    ).reset_index()

    if not scores[scores[["golden_questions", "derived_questions"]].isna().any(axis=1)].empty:
        raise ValueError("Some admissions carry only one question direction; audit the cell before scoring")

    scores["coverage"] = 100 * (1 - scores["idk_golden"])
    scores["consistency"] = 100 * (1 - scores["idk_derived"])
    scores["conformity"] = 100 * (1 - scores["no_golden"])
    return scores
