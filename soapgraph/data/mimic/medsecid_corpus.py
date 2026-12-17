import csv
import io
import json
from pathlib import Path
import random
import re
import zipfile

from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import _Logger as Logger
import pandas as pd
from requests.auth import HTTPBasicAuth

from soapgraph.config import Config
from soapgraph.data.download import download_file
from soapgraph.data.mimic.node_properties import MEDSECID_TEMPLATE_TYPES

SPLITS = ("train", "val", "test")


class MedSecIdCorpus:
    """
    MedSecId section annotations over MIMIC-III discharge summaries, chunked with the ingestion splitter.
    Each chunk is labelled with the sections it overlaps by at least `min_overlap` characters and split by admission.
    """

    annotations_zip = "section-id-annotations.zip"
    category = "Discharge summary"

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        logger: Logger,
        raw_dir: Path = Config.medsecid_raw_dir,
        interim_dir: Path = Config.medsecid_interim_dir,
        notes_path: Path = Config.mimic_iii_notes_path,
        min_overlap: int = 30,
        seed: int = 0,
    ):
        self.logger = logger
        self.raw_dir = Path(raw_dir)
        self.interim_dir = Path(interim_dir)
        self.notes_path = Path(notes_path)
        self.min_overlap = min_overlap
        self.seed = seed
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=550,
            chunk_overlap=100,
            length_function=len,
            separators=["\n\n", "\n", ". "],
            keep_separator=True,
        )

    @property
    def chunks_path(self) -> Path:
        return self.interim_dir / "chunks.jsonl"

    @property
    def sections_path(self) -> Path:
        return self.interim_dir / "sections.json"

    @property
    def shared_path(self) -> Path:
        return self.interim_dir / "shared_admissions.csv"

    def download(self, auth: HTTPBasicAuth | None = None):
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        if not (self.raw_dir / self.annotations_zip).exists():
            self.logger.info(f"Downloading MedSecId annotations to {self.raw_dir}")
            download_file(Config.medsecid_annotations_url, self.raw_dir / self.annotations_zip, auth=None)
        if not self.notes_path.exists():
            if not auth:
                raise ValueError(f"{self.notes_path} is missing and no PhysioNet credentials were given.")
            self.logger.info(f"Downloading MIMIC-III NOTEEVENTS to {self.notes_path}")
            self.notes_path.parent.mkdir(parents=True, exist_ok=True)
            download_file(Config.physionet_mimic_iii_notes_url, self.notes_path, auth=auth)

    def read_annotations(self) -> tuple[dict[int, dict], dict[str, str]]:
        annotations, names = {}, {}
        with zipfile.ZipFile(self.raw_dir / self.annotations_zip) as archive:
            for member in archive.namelist():
                if member.endswith("ontology.csv"):
                    with io.TextIOWrapper(archive.open(member), encoding="utf-8") as ontology:
                        for row in csv.DictReader(ontology):
                            names.setdefault(row["section_id"], row["section_name"])
                elif member.endswith(".json") and "/annotations/" in member:
                    annotation = json.loads(archive.read(member))
                    if annotation["category"] == self.category:
                        annotations[int(annotation["row_id"])] = annotation
        return annotations, names

    def read_notes(self, row_ids: set[int]) -> dict[int, tuple[str, str]]:
        notes = {}
        reader = pd.read_csv(
            self.notes_path,
            usecols=["ROW_ID", "HADM_ID", "CATEGORY", "TEXT"],
            dtype=str,
            keep_default_na=False,
            encoding_errors="replace",
            chunksize=100_000,
        )
        for frame in reader:
            frame = frame[frame["ROW_ID"].astype(int).isin(row_ids)]
            for row in frame.itertuples(index=False):
                if row.CATEGORY != self.category:
                    raise ValueError(f"Annotated note {row.ROW_ID} is a {row.CATEGORY}, not a {self.category}")
                notes[int(row.ROW_ID)] = (row.HADM_ID, row.TEXT)
            if len(notes) == len(row_ids):
                break
        return notes

    def split_admissions(self, hadm_ids: set[str]) -> dict[str, str]:
        ordered = sorted(hadm_ids)
        random.Random(self.seed).shuffle(ordered)
        n = len(ordered)
        return {h: "test" if i < n // 10 else "val" if i < n // 5 else "train" for i, h in enumerate(ordered)}

    def locate_chunks(self, text: str) -> list[tuple[int, int, str]]:
        located, position = [], 0
        for chunk in self.text_splitter.split_text(text):
            start = text.find(chunk, max(0, position - 600))
            start = text.find(chunk) if start < 0 else start
            if start < 0:
                raise ValueError("Chunk not found in its own note")
            position = start + len(chunk)
            located.append((start, position, chunk))
        return located

    def label_chunks(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, row_id: int, hadm_id: str, text: str, annotation: dict, split: str
    ) -> list[dict]:
        spans = []
        for section in annotation["sections"]:
            begin = min([section["body_span"]["begin"]] + [h["begin"] for h in section.get("header_spans", [])])
            spans.append((begin, section["body_span"]["end"], section["id"]))
        rows = []
        for start, end, chunk in self.locate_chunks(text):
            overlaps = {sid: min(end, e) - max(start, b) for b, e, sid in spans if min(end, e) - max(start, b) > 0}
            labelled = [
                sid
                for b, e, sid in spans
                if e <= len(text) and sid in MEDSECID_TEMPLATE_TYPES and min(end, e) - max(start, b) >= self.min_overlap
            ]
            rows.append(
                {
                    "row_id": row_id,
                    "hadm_id": hadm_id,
                    "split": split,
                    "text": chunk,
                    "primary": max(overlaps, key=overlaps.get) if overlaps else None,
                    "medsecid": sorted(set(labelled)),
                }
            )
        return rows

    def build(self) -> list[dict]:
        annotations, names = self.read_annotations()
        notes = self.read_notes(set(annotations))
        if len(notes) != len(annotations):
            raise ValueError(f"{len(annotations) - len(notes)} annotated notes are missing from {self.notes_path}")
        splits = self.split_admissions({hadm_id for hadm_id, _ in notes.values()})
        rows = [
            row
            for row_id, (hadm_id, text) in sorted(notes.items())
            for row in self.label_chunks(row_id, hadm_id, text, annotations[row_id], splits[hadm_id])
        ]
        sections = sorted({sid for row in rows for sid in row["medsecid"]})
        self.interim_dir.mkdir(parents=True, exist_ok=True)
        with open(self.chunks_path, "w", encoding="utf-8") as file:
            file.writelines(json.dumps(row) + "\n" for row in rows)
        self.sections_path.write_text(
            json.dumps([{"id": s, "name": names[s][0].upper() + names[s][1:]} for s in sections], indent=1),
            encoding="utf-8",
        )
        self.logger.info(
            f"{len(notes)} notes, {len(rows)} chunks, {len(sections)} sections "
            + ", ".join(f"{s} {sum(r['split'] == s for r in rows)}" for s in SPLITS)
        )
        return rows

    def notes_text(self) -> dict[int, tuple[str, str]]:
        annotations, _ = self.read_annotations()
        notes = self.read_notes(set(annotations))
        splits = self.split_admissions({hadm_id for hadm_id, _ in notes.values()})
        return {row_id: (splits[hadm_id], text) for row_id, (hadm_id, text) in notes.items()}

    def shared_admissions(self, evaluated: pd.DataFrame, threshold: float = 0.8) -> pd.DataFrame:
        """
        Evaluated admissions whose discharge note is also a MedSecId note, released in both MIMIC-III and MIMIC-IV:
        at least `threshold` of each note's shingles are found in the other.
        """
        notes = self.notes_text()
        targets = dict(zip(evaluated["hadm_id"], evaluated["text"]))
        matches = containment(targets, {row_id: text for row_id, (_, text) in notes.items()})
        rows = []
        for hadm_id, (row_id, share) in matches.items():
            if row_id is None:
                continue
            own, other = shingles(targets[hadm_id]), shingles(notes[row_id][1])
            rows.append(
                {
                    "hadm_id": hadm_id,
                    "split": notes[row_id][0],
                    "containment": share,
                    "reverse_containment": len(own & other) / len(other),
                }
            )
        shared = pd.DataFrame(rows)
        shared = shared[(shared["containment"] >= threshold) & (shared["reverse_containment"] >= threshold)]
        shared.to_csv(self.shared_path, index=False)
        self.logger.info(f"{len(shared)} of {len(targets)} evaluated notes are also MedSecId notes")
        return shared

    def load(self) -> tuple[dict[str, list[dict]], list[dict]]:
        rows = [json.loads(line) for line in self.chunks_path.read_text(encoding="utf-8").splitlines()]
        sections = json.loads(self.sections_path.read_text(encoding="utf-8"))
        return {split: [row for row in rows if row["split"] == split] for split in SPLITS}, sections


def shingles(text: str, size: int = 8) -> set[int]:
    words = re.findall(r"[a-z0-9]+", re.sub(r"\[\*\*[^\]]*\*\*\]|_{2,}", " ", text.lower()))
    return {hash(" ".join(words[i : i + size])) for i in range(max(0, len(words) - size + 1))}


def containment(targets: dict, sources: dict, size: int = 8) -> dict:
    """
    For each target text, the share of its word shingles found in the single source text that contains most of them.
    De-identification placeholders of either MIMIC release are dropped first, so a note re-released in both
    releases still matches.
    """
    index = {}
    for key, text in sources.items():
        for shingle in shingles(text, size):
            index.setdefault(shingle, set()).add(key)
    result = {}
    for key, text in targets.items():
        own, hits = shingles(text, size), {}
        for shingle in own:
            for source in index.get(shingle, ()):
                if source != key:
                    hits[source] = hits.get(source, 0) + 1
        best = max(hits, key=hits.get) if hits else None
        result[key] = (best, hits[best] / len(own) if best is not None else 0.0)
    return result
