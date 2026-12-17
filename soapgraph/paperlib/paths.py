# pylint: disable=too-few-public-methods
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

from soapgraph.config import Config, PathConfigs
from soapgraph.config.paths import slugify_model_name
from soapgraph.paperlib.sharedvars import (
    GOLDEN_QUESTION_PATH,
    INTERIM_QA_DIR,
    PAIRWISE_EVALUATION_JUDGES,
    PAIRWISE_HUMAN_EVALUATION_TABLES,
    PIPELINES,
    RESULTS_DIR,
    VALIDATION_DIR,
)


@dataclass
class Paths:
    base_dir: Path
    path: Path
    files: dict[str, dict[str, list[Path]]] = field(default_factory=dict)
    missing: list[Path] = field(default_factory=list)

    def add_path(self, wrapper: str, backbone: str, file_path: Path) -> None:
        if not file_path.exists():
            self.missing.append(file_path)
            return
        self.files.setdefault(wrapper, {}).setdefault(backbone, []).append(file_path)


@dataclass
class OutputPaths:
    tables: Path = PathConfigs.tables_export_path
    figures: Path = PathConfigs.image_export_path

    def __post_init__(self):
        self.tables.mkdir(parents=True, exist_ok=True)
        self.figures.mkdir(parents=True, exist_ok=True)


def tables_dir() -> Path:
    return OutputPaths().tables


def figures_dir() -> Path:
    return OutputPaths().figures


class SOAPNotesPaths(Paths):
    def __init__(self, base_dir: Path = RESULTS_DIR, pipelines=PIPELINES):  # pylint: disable=dangerous-default-value
        path = base_dir / "notes"

        super().__init__(base_dir=base_dir, path=path)
        evaluated_backbones = [slugify_model_name(backbone.model_name) for backbone in Config.evaluated_models]
        for pipeline in pipelines:
            for backbone in evaluated_backbones:
                self.add_path(pipeline, backbone, path / pipeline / f"{backbone}.parquet")


class JudgementPaths(Paths):
    def __init__(self, base_dir: Path = RESULTS_DIR, pipelines=PIPELINES):  # pylint: disable=dangerous-default-value
        path = base_dir / "evaluations"
        super().__init__(base_dir=base_dir, path=path)
        evaluated_backbones = [slugify_model_name(backbone.model_name) for backbone in Config.evaluated_models]
        evaluator_models = Config.evaluator_models
        for eval_model in evaluator_models:
            eval_model_name = slugify_model_name(eval_model.model_name)
            pipeline_vs_pipeline = combinations(pipelines, 2)
            for pipeline1, pipeline2 in pipeline_vs_pipeline:
                pipeline1, pipeline2 = sorted([pipeline1, pipeline2])
                if not (self.path / eval_model_name / f"{pipeline1}_vs_{pipeline2}").exists():
                    continue
                for backbone in evaluated_backbones:
                    self.add_path(
                        eval_model_name,
                        backbone,
                        self.path / eval_model_name / f"{pipeline1}_vs_{pipeline2}" / f"{backbone}.parquet",
                    )


class JudgeAgreementPaths(Paths):
    def __init__(self, base_dir: Path = VALIDATION_DIR / "results"):
        path = base_dir / "agreement-evaluations"
        super().__init__(base_dir=base_dir, path=path)
        evaluated_backbones = [slugify_model_name(backbone.model_name) for backbone in Config.evaluated_models]
        evaluator_models = Config.llm_judge_panel
        for eval_model in evaluator_models:
            eval_model_name = slugify_model_name(eval_model.model_name)
            pipeline_vs_pipeline = combinations(PIPELINES, 2)
            for pipeline1, pipeline2 in pipeline_vs_pipeline:
                pipeline1, pipeline2 = sorted([pipeline1, pipeline2])
                if not (self.path / eval_model_name / f"{pipeline1}_vs_{pipeline2}").exists():
                    continue
                for backbone in evaluated_backbones:
                    self.add_path(
                        eval_model_name,
                        backbone,
                        self.path / eval_model_name / f"{pipeline1}_vs_{pipeline2}" / f"{backbone}.parquet",
                    )


class QAEvaluationsPaths(Paths):
    def __init__(self, base_dir: Path = RESULTS_DIR, pipelines=PIPELINES):  # pylint: disable=dangerous-default-value
        path = base_dir / "qa"
        super().__init__(base_dir=base_dir, path=path)
        evaluated_backbones = [slugify_model_name(backbone.model_name) for backbone in Config.evaluated_models]
        evaluator_models = Config.qa_evaluator_models
        for eval_model in evaluator_models:
            eval_model_name = slugify_model_name(eval_model.model_name)
            if not (self.path / eval_model_name).exists():
                continue
            for pipeline_label in pipelines:
                for backbone in evaluated_backbones:
                    self.add_path(
                        eval_model_name,
                        backbone,
                        self.path / eval_model_name / pipeline_label / f"{backbone}.csv",
                    )


class HumanPairWisePaths(Paths):
    def __init__(self, base_dir: Path = VALIDATION_DIR / "results"):
        path = base_dir / "human-eval"
        super().__init__(base_dir=base_dir, path=path)
        pairwise_path = path / "pairwise-evaluation"
        for table in PAIRWISE_HUMAN_EVALUATION_TABLES:
            file_path = pairwise_path / f"human-evaluations-{table}.csv"
            self.add_path("human", table, file_path)
        for judge in PAIRWISE_EVALUATION_JUDGES:
            judge_path = pairwise_path / f"{judge}.csv"
            self.add_path("llm", judge, judge_path)


class QuestionsPaths(Paths):
    def __init__(self, path: Path = INTERIM_QA_DIR, pipelines=PIPELINES):  # pylint: disable=dangerous-default-value
        base_dir = path.parent
        super().__init__(base_dir=base_dir, path=path)
        self.golden = GOLDEN_QUESTION_PATH if GOLDEN_QUESTION_PATH.exists() else None
        evaluated_backbones = [slugify_model_name(backbone.model_name) for backbone in Config.evaluated_models]
        for pipeline in pipelines:
            for backbone in evaluated_backbones:
                file_path = path / pipeline / f"{backbone}.csv"
                self.add_path(pipeline, backbone, file_path)


class HumanQAPaths(Paths):
    def __init__(self, base_dir: Path = VALIDATION_DIR / "results"):
        path = base_dir / "human-eval" / "qa"
        super().__init__(base_dir=base_dir, path=path)
        for export in sorted(path.glob("*.csv")):
            self.add_path("human", export.stem, export)
