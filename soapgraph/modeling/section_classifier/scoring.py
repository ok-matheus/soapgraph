import numpy as np
import pandas as pd

from soapgraph.modeling.section_classifier.hmm import SectionHmm


def predicted_sets(confidences: list[dict], ids_by_name: dict[str, str], threshold: float) -> list[set[str]]:
    return [
        {ids_by_name[n] for n, c in conf.items() if c >= threshold} or {ids_by_name[max(conf, key=conf.get)]}
        for conf in confidences
    ]


def f1(true_positives: int, predicted: int, gold: int) -> float:
    return 2 * true_positives / max(1, predicted + gold)


def score_chunks(
    confidences: list[dict],
    gold: list[set[str]],
    ids_by_name: dict[str, str],
    threshold: float = 0.5,
    min_support: int = 20,
) -> dict:
    predicted = predicted_sets(confidences, ids_by_name, threshold)
    true_positives = sum(len(p & g) for p, g in zip(predicted, gold))
    n_predicted, n_gold = sum(map(len, predicted)), sum(map(len, gold))
    per_section = {}
    for section in sorted(set(ids_by_name.values())):
        support = sum(section in g for g in gold)
        if support >= min_support:
            hits = sum(section in p and section in g for p, g in zip(predicted, gold))
            per_section[section] = f1(hits, sum(section in p for p in predicted), support)
    return {
        "n_chunks": len(gold),
        "exact": float(np.mean([p == g for p, g in zip(predicted, gold)])),
        "top1": float(np.mean([ids_by_name[max(c, key=c.get)] in g for c, g in zip(confidences, gold)])),
        "precision": true_positives / n_predicted,
        "recall": true_positives / n_gold,
        "micro": f1(true_positives, n_predicted, n_gold),
        "macro": float(np.mean(list(per_section.values()))),
        "n_sections": len(per_section),
        "min_support": min_support,
        "per_section": per_section,
    }


def section_report(
    confidences: list[dict],
    gold: list[set[str]],
    ids_by_name: dict[str, str],
    threshold: float = 0.5,
    min_support: int = 20,
) -> pd.DataFrame:
    """Support, precision, recall and F1 of each section with at least min_support gold chunks."""
    predicted = predicted_sets(confidences, ids_by_name, threshold)
    rows = {}
    for section in sorted(set(ids_by_name.values())):
        support = sum(section in g for g in gold)
        if support < min_support:
            continue
        n_predicted = sum(section in p for p in predicted)
        hits = sum(section in p and section in g for p, g in zip(predicted, gold))
        rows[section] = {
            "support": support,
            "precision": hits / max(1, n_predicted),
            "recall": hits / support,
            "f1": f1(hits, n_predicted, support),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def primary_confusion(confidences: list[dict], primary: list[str], ids_by_name: dict[str, str]) -> pd.DataFrame:
    """Chunk counts by annotated primary section (rows) and the classifier's top section (columns)."""
    top = [ids_by_name[max(conf, key=conf.get)] for conf in confidences]
    return pd.crosstab(pd.Series(primary, name="primary"), pd.Series(top, name="top"))


def score_decoding(hmm: SectionHmm, notes: list[list[tuple[dict, str, set[str]]]], tau: float | None) -> dict:
    """Primary-section accuracy and label-set F1 over labelled chunks, decoded per note (tau 0: classifier top-1)."""
    n = top1 = decoded = true_positives = n_predicted = n_gold = 0
    for chunks in notes:
        confidences = [conf for conf, _, _ in chunks]
        if tau:
            labelled = hmm.label_sets(confidences, tau)
        else:
            labelled = [
                (hmm.top(conf), s)
                for conf, s in zip(confidences, predicted_sets(confidences, hmm.ids_by_name, hmm.threshold))
            ]
        for (conf, primary, gold), (decoded_primary, sections) in zip(chunks, labelled):
            n += 1
            top1 += hmm.top(conf) == primary
            decoded += decoded_primary == primary
            true_positives += len(sections & gold)
            n_predicted += len(sections)
            n_gold += len(gold)
    return {
        "n_chunks": n,
        "primary_top1": top1 / n,
        "primary_decoded": decoded / n,
        "set_f1": f1(true_positives, n_predicted, n_gold),
    }
