# pylint: disable=too-many-locals,too-many-statements,too-many-arguments
from collections import Counter
import hashlib
from itertools import combinations
import math
from pathlib import Path
import re

from loguru import logger
import pandas as pd
import typer

from soapgraph.config import Config
from soapgraph.config.paths import slugify_model_name

app = typer.Typer()

SECTIONS = ["subjective", "objective", "assessment", "plan"]
PIPELINES = ["naive", "rag_pipeline", "soapgraph"]
BANDS = {"L": 0, "M": 2, "H": 5}
DOCUMENTS = ["hadm_id", "is_core", "routing", "document_type", "text", "author_model", "author_pipeline"]
QUESTIONS = ["hadm_id", "question_id", "question_source", "question", "author_model", "author_pipeline"]
SELF_HEADING = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*\s*)?(?:subjective|objective|assessment|plan)\s*:?\s*(?:\*\*)?\s*:?\s*\n+",
    re.IGNORECASE,
)


def stable_hash(*parts) -> str:
    return hashlib.sha1("::".join(str(part) for part in parts).encode("utf-8")).hexdigest()


def load_questions(interim_dir: Path) -> pd.DataFrame:
    columns = ["hadm_id", "question_id", "question", "question_source", "pipeline", "backbone"]
    frames = [
        pd.read_csv(interim_dir / "qa/golden_question_discharge.csv", dtype={"hadm_id": str, "id": str})
        .rename(columns={"id": "question_id"})
        .assign(question_source="discharge", pipeline=pd.NA, backbone=pd.NA)[columns]
    ]
    for pipeline in PIPELINES:
        for csv in sorted((interim_dir / "qa" / pipeline).glob("*.csv")):
            frames.append(
                pd.read_csv(csv, dtype={"hadm_id": str, "id": str})
                .rename(columns={"id": "question_id"})
                .assign(question_source="soap", pipeline=pipeline, backbone=csv.stem)[columns]
            )

    bank = pd.concat(frames, ignore_index=True)
    logger.info(f"questions | {bank.question_source.value_counts().to_dict()}")
    return bank


def load_answers(qa_root: Path, bank: pd.DataFrame) -> pd.DataFrame:
    files = sorted(qa_root.glob("*/*.csv"))
    if not files:
        raise FileNotFoundError(f"no QA csv files under {qa_root}")

    answers = pd.concat(
        [
            pd.read_csv(f, dtype={"hadm_id": str, "id": str}).assign(pipeline=f.parent.name, backbone=f.stem)
            for f in files
        ],
        ignore_index=True,
    ).rename(columns={"id": "question_id", "predicted": "llm_answer"})

    # source_document_type names the document interrogated, which is the opposite of what the
    # upload's question_source means, and it flips between interim/, results/ and qa-bkp/.
    # Membership in the golden bank is stable across all of them.
    discharge_ids = set(bank.question_id[bank.question_source == "discharge"])
    answers["question_source"] = answers.question_id.isin(discharge_ids).map({True: "discharge", False: "soap"})
    answers["llm_answer"] = answers.llm_answer.astype("string").str.strip().str.upper()
    answers = answers[answers.llm_answer.isin(["YES", "NO", "IDK"]) & answers.question_id.isin(set(bank.question_id))]

    answers = answers.drop_duplicates(["hadm_id", "pipeline", "backbone", "question_id"]).reset_index(drop=True)
    logger.info(f"answers | {len(answers)} rows | {answers.question_source.value_counts().to_dict()}")
    return answers


def build_frame(answers: pd.DataFrame) -> pd.DataFrame:
    # a backbone scored for one pipeline but not the others enters the frame confounded with it
    by_pipeline = answers.groupby("pipeline").backbone.unique().apply(set)
    common = set.intersection(*by_pipeline)
    if dropped := set().union(*by_pipeline) - common:
        logger.warning(f"dropping backbones not scored for every pipeline: {sorted(dropped)}")
    answers = answers[answers.backbone.isin(common)]

    cells = (
        answers.assign(miss=answers.llm_answer.ne("YES"))
        .groupby(["hadm_id", "pipeline", "backbone", "question_source"])
        .agg(n=("miss", "size"), miss=("miss", "sum"))
        .unstack("question_source")
    )
    cells.columns = [f"{metric}_{source}" for metric, source in cells.columns]
    cells = cells.dropna().reset_index()
    cells = cells[cells.n_discharge.eq(10) & cells.n_soap.between(8, 12)].copy()

    cells["non_yes"] = (cells.miss_discharge + cells.miss_soap).astype(int)
    cells["band"] = pd.cut(cells.non_yes, list(BANDS.values()) + [10**6], right=False, labels=list(BANDS)).astype(str)
    logger.info(f"frame | {len(cells)} complete cells | bands {cells.band.value_counts().to_dict()}")
    return cells.reset_index(drop=True)


def drop_empty_notes(cells: pd.DataFrame, notes_dir: Path, min_chars: int) -> pd.DataFrame:
    frames = []
    for parquet in sorted(notes_dir.glob("*/*.parquet")):
        if parquet.stem.endswith("-bkp"):
            continue
        notes = pd.read_parquet(parquet)
        frames.append(
            notes.assign(
                hadm_id=notes.hadm_id.astype(str),
                pipeline=parquet.parent.name,
                backbone=parquet.stem,
                note_chars=notes[SECTIONS].astype(str).map(len).sum(axis=1),
            )[["hadm_id", "pipeline", "backbone", "note_chars"]]
        )
    if not frames:
        raise FileNotFoundError(f"no notes parquets under {notes_dir}")

    merged = cells.merge(pd.concat(frames, ignore_index=True), on=["hadm_id", "pipeline", "backbone"], how="left")
    if orphans := int(merged.note_chars.isna().sum()):
        logger.warning(f"{orphans} cells have no matching note row and are dropped")

    short = merged[merged.note_chars.fillna(0) < min_chars]
    if len(short):
        logger.warning(
            f"dropping {len(short)} cells with a note under {min_chars} chars: "
            + ", ".join(f"{r.hadm_id}/{r.pipeline}/{r.backbone}({int(r.note_chars or 0)})" for r in short.itertuples())
        )
    kept = merged[merged.note_chars.fillna(0) >= min_chars].drop(columns="note_chars")
    logger.info(f"frame after the note-length floor | {len(kept)} cells | bands {kept.band.value_counts().to_dict()}")
    return kept.reset_index(drop=True)


def sample_cells(cells: pd.DataFrame, n_cells: int, salt: str) -> pd.DataFrame:
    base, extra = divmod(n_cells, len(BANDS))
    quota = {band: base + (index < extra) for index, band in enumerate(BANDS)}

    cells = cells.assign(
        key=[stable_hash(salt, h, p, b) for h, p, b in zip(cells.hadm_id, cells.pipeline, cells.backbone)]
    )
    picked, seen, used = [], set(), {"pipeline": Counter(), "backbone": Counter()}

    for band in BANDS:
        pool = cells[cells.band == band].sort_values("key")
        for _ in range(quota[band]):
            # one cell per admission: hadm_id groups a document pair, so a repeat would collide
            free = pool[~pool.index.isin(picked) & ~pool.hadm_id.isin(seen)]
            if free.empty:
                logger.warning(f"band {band}: exhausted before filling its quota of {quota[band]}")
                break
            row = min(
                free.itertuples(), key=lambda r: (used["pipeline"][r.pipeline], used["backbone"][r.backbone], r.key)
            )
            picked.append(row.Index)
            seen.add(row.hadm_id)
            used["pipeline"][row.pipeline] += 1
            used["backbone"][row.backbone] += 1

    return cells.loc[picked].reset_index(drop=True)


def assign(sampled: pd.DataFrame, core_size: int, n_physicians: int, replication: int) -> pd.DataFrame:
    # core dealt round-robin over bands; filling by sorted band name would pile it all into "H"
    queues = {band: list(sampled[sampled.band == band].sort_values("key").index) for band in BANDS}
    core = []
    while len(core) < core_size and any(queues.values()):
        for band in BANDS:
            if len(core) < core_size and queues[band]:
                core.append(queues[band].pop(0))

    physicians = list(range(1, n_physicians + 1))
    # seed from the core actually dealt, not the core requested -- they differ when a band ran short
    load = Counter({physician: len(core) for physician in physicians})
    pairs, exposure = Counter(), {physician: Counter() for physician in physicians}

    def entry(cell, routing):
        return {
            "hadm_id": cell.hadm_id,
            "pipeline": cell.pipeline,
            "backbone": cell.backbone,
            "band": cell.band,
            "non_yes": cell.non_yes,
            "is_core": pd.isna(routing),
            "routing": routing,
        }

    rows = [entry(cell, pd.NA) for cell in sampled.loc[core].itertuples()]
    chosen = []
    for cell in sampled.drop(index=core).sort_values("key").itertuples():
        chosen = []
        for _ in range(replication):
            # least loaded, then least already paired with whoever is on this admission -- without
            # the pair term the same two physicians co-rate everything and a pooled kappa averages
            # over pairs that share no items
            pick = min(
                (p for p in physicians if p not in chosen),
                key=lambda p, current=cell: (
                    load[p],
                    sum(pairs[tuple(sorted((p, other)))] for other in chosen),
                    exposure[p][current.band],
                    exposure[p][current.pipeline],
                    exposure[p][current.backbone],
                    p,
                ),
            )
            chosen.append(pick)
            load[pick] += 1
            for facet in (cell.band, cell.pipeline, cell.backbone):
                exposure[pick][facet] += 1
            rows.append(entry(cell, pick))
        for first, second in combinations(sorted(chosen), 2):
            pairs[(first, second)] += 1

    if idle := [p for p in physicians if load[p] == len(core) and len(sampled) > len(core)]:
        raise ValueError(f"physicians {idle} received no non-core admissions")
    starved = [pair for pair in combinations(physicians, 2) if not pairs[pair]]
    if starved and core_size < len(sampled):
        logger.warning(f"rater pairs sharing no non-core admission, so kappa leans on the core: {starved}")

    roster = pd.DataFrame(rows)
    roster["routing"] = roster.routing.astype("Int64")
    return roster


def note_text(row) -> str:
    # naive never emits its own section heading, the other two usually do; strip it so the heading
    # style is not a pipeline tell for a supposedly blinded rater
    parts = []
    for section in SECTIONS:
        body = SELF_HEADING.sub("", str(row[section]), count=1).strip() if pd.notna(row[section]) else ""
        if body:
            parts.append(f"## {section.capitalize()}\n{body}")
    return "\n\n".join(parts)


def build_uploads(roster: pd.DataFrame, bank: pd.DataFrame, notes_dir: Path, interim_dir: Path):
    notes = pd.concat(
        [
            pd.read_parquet(notes_dir / f"{pipeline}/{backbone}.parquet")
            .dropna(subset=SECTIONS)
            .assign(hadm_id=lambda d: d.hadm_id.astype(str), pipeline=pipeline, backbone=backbone)
            .assign(text=lambda d: d.apply(note_text, axis=1))[["hadm_id", "pipeline", "backbone", "text"]]
            for pipeline, backbone in roster[["pipeline", "backbone"]].drop_duplicates().itertuples(index=False)
        ],
        ignore_index=True,
    ).drop_duplicates(["hadm_id", "pipeline", "backbone"])
    discharge = (
        pd.read_csv(interim_dir / "note/discharge.csv", usecols=["hadm_id", "text"], dtype={"hadm_id": str})
        .dropna()
        .drop_duplicates("hadm_id")
    )

    soap = roster.merge(notes, on=["hadm_id", "pipeline", "backbone"]).assign(document_type="soap")
    soap["author_model"], soap["author_pipeline"] = soap.backbone, soap.pipeline
    documents = pd.concat(
        [
            soap,
            roster.merge(discharge, on="hadm_id").assign(
                document_type="discharge", author_model="", author_pipeline=""
            ),
        ],
        ignore_index=True,
    )
    documents["document_type"] = pd.Categorical(documents.document_type, ["soap", "discharge"], ordered=True)
    documents = documents.sort_values(["hadm_id", "routing", "document_type"])[DOCUMENTS].reset_index(drop=True)

    # questions belong to the admission, not the routing, so a repeated admission gets one set --
    # which is also what keeps question_id unique
    once = roster.drop_duplicates("hadm_id")
    questions = pd.concat(
        [
            once.merge(bank[bank.question_source == "discharge"].drop(columns=["pipeline", "backbone"]), on="hadm_id"),
            once.merge(bank[bank.question_source == "soap"], on=["hadm_id", "pipeline", "backbone"]),
        ],
        ignore_index=True,
    )
    questions["author_model"], questions["author_pipeline"] = questions.backbone, questions.pipeline
    questions = questions.sort_values(["hadm_id", "question_source", "question_id"])[QUESTIONS].reset_index(drop=True)
    return documents, questions


def validate(documents: pd.DataFrame, questions: pd.DataFrame, n_physicians: int):  # pylint: disable=too-many-branches
    if "assigned_to" in documents:
        raise ValueError("assigned_to is rejected by the uploader; per-physician routing goes in `routing`")
    for frame, expected in ((documents, DOCUMENTS), (questions, QUESTIONS)):
        if list(frame.columns) != expected:
            raise ValueError(f"columns are {list(frame.columns)}, expected {expected}")
    if documents.text.fillna("").str.strip().eq("").any():
        raise ValueError("some document rows have empty text")
    if questions.question.fillna("").str.strip().eq("").any():
        raise ValueError("some question rows have empty text")
    if questions[["author_model", "author_pipeline"]].fillna("").apply(lambda c: c.str.strip().eq("")).any().any():
        raise ValueError("some question rows are missing author_model or author_pipeline")

    # the unit is the (admission, routing) pair, not the admission: one admission legitimately
    # carries several pairs that differ only in routing
    for (hadm_id, routing), pair in documents.groupby(["hadm_id", "routing"], dropna=False):
        where = f"{hadm_id}/routing={routing}"
        if len(pair) != 2 or set(pair.document_type) != {"soap", "discharge"}:
            raise ValueError(f"{where}: expected one soap and one discharge row, got {list(pair.document_type)}")
        if pair.is_core.nunique() != 1:
            raise ValueError(f"{where}: is_core disagrees between the two rows")
        if bool(pair.is_core.iloc[0]) != pd.isna(routing):
            raise ValueError(f"{where}: routing must be empty on core rows and set on non-core rows")
        if not pd.isna(routing) and not 1 <= int(routing) <= n_physicians:
            raise ValueError(f"{where}: routing outside 1..{n_physicians}")

        soap = pair[pair.document_type == "soap"].iloc[0]
        discharge = pair[pair.document_type == "discharge"].iloc[0]
        if not (str(soap.author_model).strip() and str(soap.author_pipeline).strip()):
            raise ValueError(f"{where}: soap row is missing author_model or author_pipeline")
        if str(discharge.author_model).strip() or str(discharge.author_pipeline).strip():
            raise ValueError(f"{where}: discharge row must leave the author columns empty")

    # repeated pairs must agree on everything but routing -- physicians comparing notes on one
    # admission have to have read the same bytes
    for hadm_id, group in documents.groupby("hadm_id"):
        varies = group.groupby("document_type", observed=True)[["is_core", "text", "author_model", "author_pipeline"]]
        if varies.nunique().gt(1).any().any():
            raise ValueError(f"{hadm_id}: repeated document pairs disagree on content")

    if questions.question_id.duplicated().any():
        raise ValueError("question_id is not unique")
    if unknown := set(questions.hadm_id) - set(documents.hadm_id):
        raise ValueError(f"questions reference admissions absent from documents: {sorted(unknown)[:5]}")
    if bad := set(questions.question_source) - {"soap", "discharge"}:
        raise ValueError(f"unexpected question_source values: {sorted(bad)}")

    notes = documents[documents.document_type == "soap"].drop_duplicates("hadm_id").set_index("hadm_id")
    soap_questions = questions[questions.question_source == "soap"]
    if (soap_questions.author_model.values != notes.loc[soap_questions.hadm_id, "author_model"].values).any():
        raise ValueError("soap-sourced questions disagree with the admission's note author")

    pairs = documents.groupby(["hadm_id", "routing"], dropna=False).ngroups
    logger.success(f"valid | {len(documents)} document rows, {pairs} pairs, {len(questions)} questions")


def design_effect(frame, outcome="miss", group="hadm_id"):
    # one-way random-effects ICC on a binary outcome; questions about one admission are not
    # independent, so a naive interval on a question-level rate is too narrow
    sizes, means = frame.groupby(group)[outcome].size(), frame.groupby(group)[outcome].mean()
    n, k, overall = len(frame), len(sizes), frame[outcome].mean()
    if k < 2 or n == k:
        return 1.0, 0.0
    between = (sizes * (means - overall) ** 2).sum() / (k - 1)
    within = (sizes * means * (1 - means)).sum() / (n - k)
    m0 = (n - (sizes**2).sum() / n) / (k - 1)
    denominator = between + (m0 - 1) * within
    icc = 0.0 if denominator == 0 else max(0.0, (between - within) / denominator)
    return 1 + (m0 - 1) * icc, icc


def rate_ci(hits, n, deff):
    # Wilson interval on the effective sample size
    if not n:
        return float("nan"), float("nan")
    z, p, m = 1.959964, hits / n, n / deff
    centre = (p + z**2 / (2 * m)) / (1 + z**2 / m)
    half = z * math.sqrt(p * (1 - p) / m + z**2 / (4 * m**2)) / (1 + z**2 / m)
    return max(0.0, centre - half), min(1.0, centre + half)


def answer_statistics(answers: pd.DataFrame, sampled: pd.DataFrame):
    batch = answers.merge(sampled[["hadm_id", "pipeline", "backbone"]], on=["hadm_id", "pipeline", "backbone"])
    batch = batch.assign(miss=batch.llm_answer.ne("YES").astype(int))
    deff, icc = design_effect(batch)

    rows = []

    def add(group, frame):
        n, hits = len(frame), int(frame.miss.sum())
        low, high = rate_ci(hits, n, deff)
        rows.append(
            {
                "group": group,
                "questions": n,
                "non_yes": hits,
                "rate": round(hits / n, 3),
                "ci_95": f"[{low:.3f}, {high:.3f}]",
            }
        )

    add("batch", batch)
    for source, frame in batch.groupby("question_source"):
        add(f"source={source}", frame)
    for pipeline, frame in batch.groupby("pipeline"):
        add(f"pipeline={pipeline}", frame)
    for band, frame in batch.merge(sampled[["hadm_id", "band"]], on="hadm_id").groupby("band"):
        add(f"band={band}", frame)
    return pd.DataFrame(rows), icc, deff


def agreement_capacity(roster: pd.DataFrame, questions: pd.DataFrame, n_physicians: int) -> pd.DataFrame:
    # how many questions each rater pair will have in common -- the n behind any agreement
    # statistic, known exactly in advance because it is a property of the design
    per_admission = questions.groupby("hadm_id").size()
    core = set(roster[roster.is_core].hadm_id)
    non_core = roster[~roster.is_core]

    rows = []
    for pair in combinations(range(1, n_physicians + 1), 2):
        shared = set(core) | {hadm for hadm, group in non_core.groupby("hadm_id") if set(pair) <= set(group.routing)}
        rows.append(
            {
                "rater_pair": f"{pair[0]}+{pair[1]}",
                "admissions": len(shared),
                "questions": int(per_admission.reindex(sorted(shared)).sum()),
            }
        )
    return pd.DataFrame(rows)


def summary(sampled, roster, documents, questions, n_physicians) -> pd.DataFrame:
    core = roster[roster.is_core]
    non_core = roster[~roster.is_core]
    load = {p: len(core) + int((non_core.routing == p).sum()) for p in range(1, n_physicians + 1)}
    overlap = Counter()
    for _, group in non_core.groupby("hadm_id"):
        for pair in combinations(sorted(group.routing), 2):
            overlap[pair] += 1
    per_admission = questions.groupby("hadm_id").size()

    return pd.DataFrame(
        [
            {"metric": "admissions_sampled", "value": sampled.hadm_id.nunique()},
            {"metric": "bands", "value": sampled.band.value_counts().to_dict()},
            {"metric": "pipelines", "value": sampled.pipeline.value_counts().to_dict()},
            {"metric": "backbones", "value": sampled.backbone.value_counts().to_dict()},
            {"metric": "core_admissions", "value": len(core)},
            {"metric": "non_core_admissions", "value": non_core.hadm_id.nunique()},
            {"metric": "document_pairs", "value": len(roster)},
            {"metric": "pairs_per_physician", "value": load},
            {"metric": "shared_non_core_per_rater_pair", "value": dict(sorted(overlap.items()))},
            {"metric": "document_rows", "value": len(documents)},
            {"metric": "question_rows", "value": len(questions)},
            {"metric": "questions_per_admission", "value": f"{per_admission.min()}-{per_admission.max()}"},
            {"metric": "questions_rated_by_all", "value": int(per_admission.reindex(core.hadm_id).sum())},
        ]
    )


@app.command()
def main(  # pylint: disable=too-many-positional-arguments
    out_dir: Path = Config.interim_data_dir / "human-evaluation-qa",
    qa_root: Path | None = None,
    interim_dir: Path = Config.interim_data_dir,
    notes_dir: Path = Config.results_data_dir / "notes",
    n_cells: int = 26,
    n_physicians: int = 4,
    core_size: int = 10,
    replication: int = 2,
    salt: str = "cef-validation",
    min_note_chars: int = 200,
):
    qa_root = qa_root or Config.results_data_dir / "qa" / slugify_model_name(Config.qa_root_evaluator.model_name)
    if not 2 <= replication <= n_physicians:
        raise ValueError(f"replication must be in 2..{n_physicians}, got {replication}")
    if not 0 <= core_size <= n_cells:
        raise ValueError(f"core_size must be in 0..{n_cells}, got {core_size}")

    bank = load_questions(interim_dir)
    answers = load_answers(qa_root, bank)
    bank = bank[bank.question_id.isin(set(answers.question_id))]

    frame = drop_empty_notes(build_frame(answers), notes_dir, min_note_chars)
    sampled = sample_cells(frame, n_cells, salt)
    if len(sampled) < n_cells:
        raise ValueError(f"only {len(sampled)} cells could be drawn, {n_cells} requested; lower --n-cells")
    roster = assign(sampled, core_size, n_physicians, replication)
    documents, questions = build_uploads(roster, bank, notes_dir, interim_dir)
    validate(documents, questions, n_physicians)

    out_dir.mkdir(parents=True, exist_ok=True)
    documents.assign(is_core=documents.is_core.map({True: "true", False: "false"})).to_csv(
        out_dir / "documents.csv", index=False, na_rep="", lineterminator="\n"
    )
    questions.to_csv(out_dir / "questions.csv", index=False, lineterminator="\n")

    for name, frame, column in (("documents.csv", documents, "text"), ("questions.csv", questions, "question")):
        reread = pd.read_csv(out_dir / name, dtype=str, keep_default_na=False)
        if not reread[column].equals(frame[column].astype(str)):
            raise ValueError(f"{name}: {column} did not survive the round trip")

    statistics, icc, deff = answer_statistics(answers, sampled)
    logger.info("\n" + summary(sampled, roster, documents, questions, n_physicians).to_string(index=False))
    logger.info("\n" + agreement_capacity(roster, questions, n_physicians).to_string(index=False))
    logger.info(
        f"automated answers on the drawn batch (intra-admission ICC {icc:.3f}, design effect {deff:.2f})\n"
        + statistics.to_string(index=False)
    )
    full = answers.assign(miss=answers.llm_answer.ne("YES")).miss.mean()
    logger.info(
        f"batch non-YES rate {statistics.rate.iloc[0]:.3f} vs {full:.3f} over the whole frame -- "
        "the draw is band-stratified, so it over-represents both tails and is not a population estimate"
    )
    logger.success(f"Upload documents.csv then questions.csv from {out_dir}")


if __name__ == "__main__":
    app()
