from pathlib import Path
import random

from loguru import logger
import pandas as pd
from tqdm import tqdm
import typer

from soapgraph.config import Config
from soapgraph.config.paths import slugify_model_name
from soapgraph.modeling.evaluator.evaluator import Evaluator
from soapgraph.modeling.evaluator.prompting import NOTE_LEVEL_PAIRWISE_PROMPTS

app = typer.Typer()

SECTIONS = [("subjective", "Subjective"), ("objective", "Objective"), ("assessment", "Assessment"), ("plan", "Plan")]

METHODS_LABELS = ["BASELINE", "SOAPGRAPH"]
METHOD_MAP = {"BASELINE": "naive", "SOAPGRAPH": "soapgraph"}

RESULT_COLUMNS = ["source", "author", "user_id", "score_type", "winner", "rationale", "parsed", "first_shown_method"]


def render_note(row) -> str:
    return "\n\n".join(f"### {sec} \n {str(row[section] or '').strip()}" for section, sec in SECTIONS)


def load_human_pairs(interim_path: Path) -> pd.DataFrame:
    summaries = pd.read_json(interim_path / "human-evaluations" / "summary_orig.json")
    summaries["note"] = summaries.apply(render_note, axis=1)
    pairs = summaries.pivot(index=["source", "author", "parsed"], columns="method", values="note").reset_index()
    incomplete = pairs[pairs[METHODS_LABELS].isna().any(axis=1)]
    if not incomplete.empty:
        logger.warning(f"Dropping {len(incomplete)} pairs missing a pipeline")
        pairs = pairs.dropna(subset=METHODS_LABELS)
    return pairs


def check_done_results(output_path: Path) -> tuple[pd.DataFrame, set[tuple[str, str]]]:
    if not output_path.exists():
        return pd.DataFrame(columns=RESULT_COLUMNS), set()
    done = pd.read_csv(output_path)
    complete = (
        done.groupby(["source", "author"])["score_type"]
        .nunique()
        .pipe(lambda counts: counts[counts == len(NOTE_LEVEL_PAIRWISE_PROMPTS)])
        .index
    )
    return done, set(complete)


def judge_pairs(pairs: pd.DataFrame, evaluator: Evaluator, max_concurrency: int, judge_title: str) -> list[dict]:
    evaluator.reset_branch()
    shown = {}
    for pair in pairs.itertuples(index=False):
        random_gen = random.Random(f"{Config.seed}|{pair.source}|{pair.author}")
        first_method, second_method = (
            tuple(sorted(METHODS_LABELS)) if random_gen.random() < 0.5 else tuple(sorted(METHODS_LABELS, reverse=True))
        )
        evaluator.add_pairwise_evaluation(
            section_name="overall",
            answer_1=getattr(pair, first_method),
            answer_2=getattr(pair, second_method),
            prefix=f"{pair.source}|{pair.author}|",
        )
        shown[(pair.source, pair.author)] = (first_method, second_method, bool(pair.parsed))
    if not shown:
        return []
    record_rows = []
    for separator, result in evaluator.pairwise_evaluation(max_concurrency=max_concurrency).items():
        source, author, _section, score_type = separator.split("|")
        first_method, second_method, parsed = shown[(source, author)]
        answer = result.winner.lower()
        if answer == "answer 1":
            winner_method = first_method
        elif answer == "answer 2":
            winner_method = second_method
        else:
            raise ValueError("Wrong answer given back by the Judge")
        record_rows.append(
            {
                "source": source,
                "author": author,
                "user_id": judge_title,
                "score_type": score_type,
                "winner": METHOD_MAP[winner_method],
                "rationale": result.rationale,
                "parsed": parsed,
                "first_shown_method": first_method,
            }
        )
    return record_rows


@app.command()
def main(
    results_path: Path = Config.results_data_dir,
    interim_path: Path = Config.interim_data_dir,
    batch_pairs: int = 1,
    max_concurrency: int = 4,
):
    output_dir = results_path / "human-eval" / "pairwise-evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = load_human_pairs(interim_path)

    for judge in Config.llm_judge_panel:
        output_path = output_dir / f"{slugify_model_name(judge.model_name)}.csv"
        results, done = check_done_results(output_path)
        pending = pairs[~pairs.set_index(["source", "author"]).index.isin(done)]
        logger.info(f"{judge.model_title}: {len(pending)} pairs pending, {len(done)} already judged")
        if pending.empty:
            continue

        # with_ties=False forces the binary verdict the raters were forced into
        evaluator = Evaluator(llm=judge.llm, with_ties=False, criteria_prompts=NOTE_LEVEL_PAIRWISE_PROMPTS)
        batches = [pending.iloc[i : i + batch_pairs] for i in range(0, len(pending), batch_pairs)]
        for batch in tqdm(batches, desc=judge.model_title, unit="batch"):
            try:
                rows = judge_pairs(batch, evaluator, max_concurrency, judge.model_title)
            except Exception as error:  # pylint: disable=broad-except
                logger.error(f"Batch failed ({error}), retrying one pair at a time")
                rows = []
                for index in range(len(batch)):
                    try:
                        rows.extend(
                            judge_pairs(batch.iloc[index : index + 1], evaluator, max_concurrency, judge.model_title)
                        )
                    except Exception as pair_error:  # pylint: disable=broad-except
                        logger.error(f"Pair failed: {pair_error}")
            if not rows:
                continue
            results = pd.concat([results, pd.DataFrame(rows)], ignore_index=True)
            tmp = output_path.with_suffix(".csv.tmp")
            results[RESULT_COLUMNS].to_csv(tmp, index=False)
            tmp.replace(output_path)

    logger.success("Finished the human-protocol replication for all judges")


if __name__ == "__main__":
    app()
