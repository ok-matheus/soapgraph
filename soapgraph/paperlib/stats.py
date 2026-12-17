# pylint: disable=too-many-arguments,too-many-positional-arguments
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chisquare, rankdata, spearmanr
from scipy.stats import t as t_dist
from scipy.stats import wilcoxon
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.inter_rater import aggregate_raters, cohens_kappa, fleiss_kappa
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from soapgraph.config import Config
from soapgraph.modeling.pipelines import SOAPGraphPipeline
from soapgraph.paperlib.dataframes import (
    build_pairwise_positional,
    build_pairwise_verdicts,
    normalized_score,
    order_matrix,
)
from soapgraph.paperlib.sharedvars import PAIRWISE_EVALUATION_JUDGES, QA_ANSWERS


@dataclass(frozen=True)
class Interval:
    point: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        return (self.low > 0) or (self.high < 0)


def complete_pairs(first, second) -> tuple:
    pair = pd.DataFrame({"first": pd.Series(first).to_numpy(), "second": pd.Series(second).to_numpy()})
    pair = pair[pair.notna().all(axis=1)]
    return pair["first"], pair["second"]


def cluster_bootstrap(
    dataframe,
    statistic,
    by="hadm_id",
    n_boot: int = Config.bootstrap_n,
    seed: int = Config.seed,
    percentiles=(2.5, 97.5),
) -> Interval:
    clusters = dataframe[by].dropna().unique()
    if len(clusters) < len(dataframe[by].unique()):
        raise ValueError(f"{by} carries nulls; a row with no cluster cannot be resampled")
    generator = np.random.default_rng(seed)
    indices = dataframe.groupby(by, observed=True).indices

    values = []
    for _ in range(n_boot):
        drawn = generator.choice(clusters, size=len(clusters), replace=True)
        rows = np.concatenate([indices[cluster] for cluster in drawn])
        values.append(statistic(dataframe.iloc[rows]))

    low, high = np.percentile(values, percentiles)
    return Interval(statistic(dataframe), low, high)


def paired_bootstrap(
    first, second, by, n_boot: int = Config.bootstrap_n, seed: int = Config.seed, percentiles=(2.5, 97.5)
) -> Interval:
    paired_data = pd.DataFrame(
        {"first": np.asarray(first, float), "second": np.asarray(second, float), "cluster": np.asarray(by)}
    )
    return cluster_bootstrap(
        paired_data,
        lambda frame: (frame["first"] - frame["second"]).mean(),
        by="cluster",
        n_boot=n_boot,
        seed=seed,
        percentiles=percentiles,
    )


def wilson(successes: int, total: int, alpha: float = 0.05) -> Interval:
    low, high = proportion_confint(successes, total, alpha=alpha, method="wilson")
    return Interval(successes / total if total else np.nan, low, high)


def cohens_kappa_ci(first, second, classes=tuple(QA_ANSWERS)) -> Interval:
    """Square the table on the full label set: a cell where a rare label is unused is not 2x3."""
    table = pd.crosstab(pd.Series(first), pd.Series(second)).reindex(index=classes, columns=classes, fill_value=0)
    result = cohens_kappa(table.to_numpy())
    return Interval(result.kappa, result.kappa_low, result.kappa_upp)


def fleiss(ratings, classes=tuple(QA_ANSWERS)) -> float:
    """Multi-rater agreement on a complete block: rows are items, columns are raters."""
    codes = pd.DataFrame(ratings).apply(lambda column: pd.Categorical(column, categories=list(classes)).codes)
    if (codes < 0).any(axis=None):
        raise ValueError("fleiss needs a complete block; an unrated item or an unknown label is present")
    table, _ = aggregate_raters(codes.to_numpy(), n_cat=len(classes))
    return float(fleiss_kappa(table, method="fleiss"))


def krippendorff_alpha(ratings, classes=tuple(QA_ANSWERS)) -> float:
    """Nominal alpha on a partially crossed design: rows are items, columns are raters, gaps allowed.

    The statistic `fleiss` refuses to compute. Fleiss needs every rater on every item, so on an
    export where one clinician has answered everything and the others a subset it can only be read
    on the complete block -- here a small fraction of the answers collected. Alpha is defined over
    whatever pairs each item happens to supply, so it uses the whole frame and is the coefficient to
    quote while annotation is in progress.

    Items rated once contribute no pair and are dropped, which is the definition and not a filter:
    a single rating carries no information about agreement. Disagreement is counted over the
    within-item rater pairs, normalised by the same quantity over the pooled marginal, so the two
    are on one scale; nominal difference means labels are either equal or not, with no ordering.
    """
    codes = pd.DataFrame(ratings).apply(lambda column: pd.Categorical(column, categories=list(classes)).codes)
    unknown = codes.mask(pd.DataFrame(ratings).isna(), 0)
    if (unknown < 0).any(axis=None):
        raise ValueError(f"a rating falls outside {list(classes)}; alpha is undefined on an unknown label")

    counts = pd.DataFrame({label: (pd.DataFrame(ratings) == label).sum(axis=1) for label in classes}, dtype=float)
    per_item = counts.sum(axis=1)
    scored = counts[per_item > 1]
    per_item = per_item[per_item > 1]
    if scored.empty:
        return np.nan

    # Observed disagreement: unequal rater pairs within an item, over all pairs the item supplies.
    unequal = (per_item**2 - (scored**2).sum(axis=1)) / (per_item - 1)
    total_pairs = float(per_item.sum())
    observed = float(unequal.sum()) / total_pairs

    # Expected: the same count over the pooled marginal, which is what alpha corrects against.
    marginal = scored.sum(axis=0)
    expected = float(total_pairs**2 - (marginal**2).sum()) / (total_pairs * (total_pairs - 1))
    return np.nan if expected == 0 else 1 - observed / expected


def specific_agreement(first, second, label) -> float:
    first, second = complete_pairs(first, second)
    used = int(first.eq(label).sum() + second.eq(label).sum())
    return np.nan if used == 0 else 2 * float((first.eq(label) & second.eq(label)).sum()) / used


def gwet_ac1(first, second, classes=None) -> float:
    first, second = complete_pairs(first, second)
    if first.empty:
        return np.nan
    classes = sorted(set(first) | set(second)) if classes is None else list(classes)
    if len(classes) < 2:
        return np.nan
    observed = float((first == second).mean())
    prevalence = pd.Series({label: (first.eq(label).mean() + second.eq(label).mean()) / 2 for label in classes})
    chance = float((prevalence * (1 - prevalence)).sum() / (len(classes) - 1))
    return np.nan if chance == 1 else (observed - chance) / (1 - chance)


def expected_agreement(first, second) -> float:
    first, second = complete_pairs(first, second)
    shared = first.value_counts(normalize=True).mul(second.value_counts(normalize=True), fill_value=0)
    return float(shared.sum())


def class_conditional_agreement(reference, comparison, classes=tuple(QA_ANSWERS)) -> pd.DataFrame:
    reference, comparison = complete_pairs(reference, comparison)
    rows = [
        {"class": label, "n": int(mask.sum()), "agreement": float((reference[mask] == comparison[mask]).mean())}
        for label in classes
        for mask in [reference.eq(label)]
    ]
    return pd.DataFrame(rows)


def spearman(first, second) -> tuple:
    """Rank correlation over the complete pairs: rho and its p-value.

    Monotone rather than linear, so a score that saturates near 100 does not flatten the estimate.
    """
    first, second = complete_pairs(first, second)
    if len(first) < 3 or first.nunique() < 2 or second.nunique() < 2:
        return np.nan, np.nan
    result = spearmanr(first, second)
    return float(result.statistic), float(result.pvalue)


def goodness_of_fit(counts, reference) -> tuple:
    """Chi-square of an observed composition against a reference one: statistic and p-value.

    The cohort is stratified for coverage rather than drawn at random, so a small p describes the
    deviation from the source population; it does not falsify an assumption the design ever made.
    """
    counts = np.asarray(counts, float)
    expected = np.asarray(reference, float)
    expected = expected / expected.sum() * counts.sum()
    result = chisquare(counts, expected)
    return float(result.statistic), float(result.pvalue)


def spread_difference(first, second, by, n_boot: int = Config.bootstrap_n, seed: int = Config.seed) -> Interval:
    """Cluster bootstrap of sd(first) - sd(second): a paired test on dispersion rather than location.

    Location and scale are separate claims -- a method can improve the mean and widen the spread --
    so the contrast tables report both from the same admissions.
    """
    paired = pd.DataFrame(
        {"first": np.asarray(first, float), "second": np.asarray(second, float), "cluster": np.asarray(by)}
    )
    return cluster_bootstrap(
        paired,
        lambda frame: frame["first"].std(ddof=1) - frame["second"].std(ddof=1),
        by="cluster",
        n_boot=n_boot,
        seed=seed,
    )


def wilcoxon_with_rank_biserial(first, second) -> tuple:
    if np.allclose(np.asarray(first, float), np.asarray(second, float)):
        raise ValueError("every pair is tied; wilcoxon has nothing to test")
    statistic, pvalue = wilcoxon(first, second)
    return statistic, pvalue, matched_pairs_rank_biserial(first, second)


def matched_pairs_rank_biserial(first, second) -> float:
    differences = np.asarray(first, float) - np.asarray(second, float)
    differences = differences[differences != 0]
    if differences.size == 0:
        return 0.0
    ranks = rankdata(np.abs(differences))
    return (ranks[differences > 0].sum() - ranks[differences < 0].sum()) / ranks.sum()


def by_adjust(pvalues) -> np.ndarray:
    """Benjamini-Yekutieli: the FDR procedure the alt-test specifies, valid under any dependence.

    Distinct from `bh_adjust`, which the QA and pairwise families use. The alt-test's per-annotator
    tests share the same LLM predictions and overlapping reference annotators, so independence is
    not available and the more conservative correction is the one its authors apply.
    """
    return multipletests(pvalues, method="fdr_by")[1]


def alt_test(differences, epsilon: float, alpha: float = 0.05) -> pd.DataFrame:
    """The alternative-annotator test of Calderon, Reichart & Dror (2025), per annotator.

    `differences` maps an excluded annotator to its per-instance d = W_human - W_llm, where each W
    indicates that rater's alignment with the remaining annotators is at least the other's (a tie
    sets both), so d_bar = rho_h - rho_f. The test is one-sided,
    H0: d_bar >= epsilon against H1: d_bar < epsilon, so epsilon is a cost-benefit penalty charged
    to the human: the LLM may sit up to epsilon below a clinician and still win the annotator.

    Epsilon is the caller's to justify. The authors' rule of thumb is 0.2 for trusted experts, 0.15
    for skilled annotators and 0.1 for crowd-workers, lowered to <= 0.1 wherever inter-annotator
    agreement is weak -- which is the case this project is in, so the notebook passes 0.1 and cites
    its own alpha for the choice rather than taking the expert default.
    """
    rows = []
    for annotator, values in differences.items():
        values = np.asarray(values, float)
        n = values.size
        statistic = (values.mean() - epsilon) / (values.std(ddof=1) / np.sqrt(n))
        rows.append(
            {
                "annotator": annotator,
                "n": n,
                "d_bar": values.mean(),
                "t": statistic,
                # One-sided against the lower tail: the alternative is that the human edge is under epsilon.
                "p": float(t_dist.cdf(statistic, df=n - 1)),
            }
        )
    table = pd.DataFrame(rows)
    table["q"] = by_adjust(table["p"])
    table["wins"] = table["q"] < alpha
    return table


def bh_adjust(pvalues) -> np.ndarray:
    return multipletests(pvalues, method="fdr_bh")[1]


def exact_mcnemar(table) -> float:
    return mcnemar(table, exact=True).pvalue


def icc_one_way(dataframe, group, value) -> float:
    dataframe = dataframe.dropna(subset=[value])
    grouped = dataframe.groupby(group, observed=True)[value]
    sizes, means = grouped.size(), grouped.mean()
    grand = dataframe[value].mean()
    between = ((means - grand) ** 2 * sizes).sum() / (len(means) - 1)
    within = grouped.var(ddof=1).mul(sizes - 1).sum() / (len(dataframe) - len(means))
    typical = sizes.mean()
    return (between - within) / (between + (typical - 1) * within)


def criterion_halo(dataframe, item: str, criterion: str, value: str) -> float:
    """Mean pairwise correlation between criteria, within rater: the plain reading of halo.

    Preferred to a one-way ICC across criteria, which this module also provides. Two reasons.
    An ICC is a between-item variance ratio, so a rater who varies little from item to item
    scores near zero however interchangeable their criteria are. And raw agreement across
    criteria is confounded by marginal skew -- a rater choosing one side 95% of the time agrees
    with itself by construction -- whereas a correlation is already marginal-corrected.

    Computed within one response format. Forced choice and a scale allowing ties do not give
    comparable numbers, because a shared `undecided` verdict moves every criterion together.
    """
    wide = dataframe.pivot_table(index=item, columns=criterion, values=value, aggfunc="first").dropna()
    columns = list(wide.columns)
    correlations = [
        correlation
        for first, second in combinations(columns, 2)
        if pd.notna(correlation := wide[first].corr(wide[second]))
    ]
    return float(np.mean(correlations)) if correlations else float("nan")


def design_effect(icc: float, cluster_size: float) -> float:
    return 1 + (cluster_size - 1) * icc


def bradley_terry(
    dataframe, outcome="focal_win", covariates=("judge", "criterion", "backbone", "first_shown"), clusters="hadm_id"
) -> pd.DataFrame:
    design = pd.get_dummies(dataframe[list(covariates)], drop_first=True).astype(float)
    design = sm.add_constant(design)
    model = sm.GLM(dataframe[outcome], design, family=sm.families.Binomial())
    fitted = model.fit(cov_type="cluster", cov_kwds={"groups": dataframe[clusters]})
    return pd.DataFrame(
        {
            "odds_ratio": np.exp(fitted.params),
            "low": np.exp(fitted.conf_int()[0]),
            "high": np.exp(fitted.conf_int()[1]),
        }
    )


def did(first, second, by, bootstrap_number: int = Config.bootstrap_n, seed: int = Config.seed) -> Interval:
    return paired_bootstrap(first, second, by, bootstrap_number, seed)


def tost(first, second, by, margin: float, boostrap_number: int = Config.bootstrap_n, seed: int = Config.seed) -> bool:
    interval = paired_bootstrap(first, second, by, boostrap_number, seed)
    return (interval.low > -margin) and (interval.high < margin)


def first_position_rate(
    dataframe,
    winner="winner",
    first="first_shown",
    by="hadm_id",
    bootstrap_n: int = Config.bootstrap_n,
    seed: int = Config.seed,
) -> Interval:
    decided = dataframe[dataframe[winner].ne("tie")]
    return cluster_bootstrap(
        decided, lambda frame: frame[winner].eq(frame[first]).mean(), by=by, n_boot=bootstrap_n, seed=seed
    )


def swap_kappa(orders, focal=SOAPGraphPipeline.label) -> float:
    return gwet_ac1(orders["forward"].eq(focal), orders["reversed"].eq(focal))


def build_judge_reliability(
    positional=None, verdicts=None, focal=SOAPGraphPipeline.label, strict: bool = True
) -> pd.DataFrame:
    """The three format-level reliability measures, indexed by judge id.

    Shared so the judge-selection table and the instrument table cannot report different numbers for
    the same judge. First position is the point estimate only -- the interval belongs to the
    selection table, which is where the screen is argued.
    """
    positional = build_pairwise_positional(panel=True, strict=strict) if positional is None else positional
    verdicts = build_pairwise_verdicts(positional) if verdicts is None else verdicts
    orders = order_matrix(positional).dropna().reset_index()

    decided = positional[positional["winner"].ne("tie")]
    return pd.DataFrame(
        {
            "first_position": decided.groupby("judge", observed=True).apply(
                lambda cell: cell["winner"].eq(cell["first_shown"]).mean(), include_groups=False
            ),
            "swap_ac1": orders.groupby("judge", observed=True).apply(
                lambda cell: swap_kappa(cell, focal=focal), include_groups=False
            ),
            "undecided": 100
            * verdicts.groupby("judge", observed=True)["winner"].apply(lambda cell: cell.eq("undecided").mean()),
        }
    ).dropna()


def summarize_panel(verdicts, matrix, focal=SOAPGraphPipeline.label) -> pd.DataFrame:
    rows = []
    for (criterion, backbone), cell in verdicts.groupby(["criterion", "backbone"], observed=True):
        judged = matrix[matrix["criterion"].eq(criterion) & matrix["backbone"].eq(backbone)]
        pairwise = [gwet_ac1(judged[a], judged[b]) for a, b in combinations(PAIRWISE_EVALUATION_JUDGES, 2)]
        judges = judged[PAIRWISE_EVALUATION_JUDGES]
        rows.append(
            {
                "criterion": criterion,
                "backbone": backbone,
                "soapgraph_rate": normalized_score(cell, focal).mean(),
                "mean_pairwise_ac1": np.nanmean(pairwise),
                "unanimous_rate": (judges.nunique(axis=1).eq(1) & judges.notna().all(axis=1)).mean(),
            }
        )
    return pd.DataFrame(rows)
