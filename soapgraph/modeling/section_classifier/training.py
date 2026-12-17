# pylint: disable=import-outside-toplevel
import json
from pathlib import Path
import random
import shutil
import time

from loguru import _Logger as Logger

from soapgraph.data.mimic.medsecid_corpus import MedSecIdCorpus
from soapgraph.modeling.section_classifier.hmm import SectionHmm
from soapgraph.modeling.section_classifier.scoring import score_chunks, score_decoding

CURVE_POINTS = (1_000, 2_000, 4_160, 8_000, 12_000, 16_000)
TAU_GRID = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
THRESHOLD_GRID = tuple(round(0.05 * i, 2) for i in range(1, 20))


class SectionClassifier:  # pylint: disable=too-many-instance-attributes
    """
    GLiNER2 with LoRA for multi-label classification over the MedSecId sections. Training is one pass over the
    shuffled training split at a constant learning rate after warmup, so the checkpoint after n examples equals a
    model trained on the first n: a single run gives the learning curve, from which the size is picked on validation.
    """

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        logger: Logger,
        base_model_path: Path,
        output_dir: Path,
        device: str = "cuda",
        threshold: float = 0.5,
        tolerance: float = 0.005,
        batch_size: int = 8,
        micro_batch_size: int = 4,
        inference_batch_size: int = 16,
        lr_encoder: float = 1e-4,
        lr_head: float = 5e-4,
        warmup_steps: int = 100,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        seed: int = 0,
    ):
        self.logger = logger
        self.base_model_path = Path(base_model_path)
        self.output_dir = Path(output_dir)
        self.device = device
        self.threshold = threshold
        self.tolerance = tolerance
        self.batch_size = batch_size
        self.micro_batch_size = micro_batch_size
        self.inference_batch_size = inference_batch_size
        self.lr_encoder = lr_encoder
        self.lr_head = lr_head
        self.warmup_steps = warmup_steps
        self.lora = {"r": lora_r, "alpha": lora_alpha, "dropout": lora_dropout}
        self.seed = seed
        self.model = None
        self.adapter = None

    @property
    def hyperparameters(self) -> dict:
        return {
            "base_model": self.base_model_path.name,
            "lora": self.lora,
            "batch_size": self.batch_size,
            "micro_batch_size": self.micro_batch_size,
            "lr_encoder": self.lr_encoder,
            "lr_head": self.lr_head,
            "warmup_steps": self.warmup_steps,
            "threshold": self.threshold,
            "tolerance": self.tolerance,
            "seed": self.seed,
        }

    def load_base(self):
        from gliner2 import GLiNER2  # pylint: disable=no-name-in-module
        from gliner2.processor import SamplingConfig
        import torch

        torch.manual_seed(self.seed)
        self.model = GLiNER2.from_pretrained(str(self.base_model_path)).to(self.device)
        self.model.processor.sampling_config = SamplingConfig(
            remove_classification_prob=0.0,
            shuffle_classification_labels=False,
            remove_classification_label_prob=0.0,
            synthetic_label_prob=0.0,
            include_true_label_prob=0.0,
        )
        self.adapter = self.model.apply_lora(**self.lora)
        self.model.to(self.device)
        for name, parameter in self.model.named_parameters():
            if name.split(".")[0] == "classifier" or ".classifier." in name:
                parameter.requires_grad = True

    def load_trained(self, model_dir: Path):
        from soapgraph.modeling.wrappers.local_wrapper.gliner_wrapper import (
            GlinerWrapper,
        )

        model_dir = Path(model_dir)
        wrapper = GlinerWrapper(str(self.base_model_path), model_dir / "adapter", model_dir / "head.pt")
        self.model = wrapper.model.to(self.device)

    def load_zero_shot(self):
        from soapgraph.modeling.wrappers.local_wrapper.gliner_wrapper import (
            GlinerWrapper,
        )

        self.model = GlinerWrapper(str(self.base_model_path)).model.to(self.device)

    def head_state(self) -> dict:
        return {n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad and "lora_" not in n}

    def save_checkpoint(self, directory: Path):
        import torch

        directory.mkdir(parents=True, exist_ok=True)
        self.adapter.save_pretrained(directory / "adapter")
        torch.save(self.head_state(), directory / "head.pt")

    def classify(self, texts: list[str], labels: list[str]) -> list[dict]:
        import torch

        task = {"label": {"labels": labels, "multi_label": True, "cls_threshold": 0.0}}
        self.model.eval()
        confidences = []
        with torch.no_grad():
            for i in range(0, len(texts), 1_000):
                results = self.model.batch_classify_text(
                    texts[i : i + 1_000], task, batch_size=self.inference_batch_size, include_confidence=True
                )
                confidences += [{d["label"]: round(d["confidence"], 5) for d in result["label"]} for result in results]
        return confidences

    def set_checkpointing(self, enabled: bool):
        if enabled:
            self.model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            self.model.encoder.gradient_checkpointing_disable()

    def train_curve(self, corpus: MedSecIdCorpus) -> dict:  # pylint: disable=too-many-statements
        import torch

        splits, sections = corpus.load()
        names = {section["id"]: section["name"] for section in sections}
        ids_by_name = {name: section_id for section_id, name in names.items()}
        labels = [names[s] for s in sorted(names)]
        train = [row for row in splits["train"] if row["medsecid"]]
        val = [row for row in splits["val"] if row["medsecid"]]
        points = [n for n in CURVE_POINTS if n < len(train)] + [len(train)]
        self.load_base()
        encoder = [p for n, p in self.model.named_parameters() if p.requires_grad and "lora_" in n]
        head = [p for n, p in self.model.named_parameters() if p.requires_grad and "lora_" not in n]
        optimizer = torch.optim.AdamW(
            [{"params": encoder, "lr": self.lr_encoder}, {"params": head, "lr": self.lr_head}], weight_decay=0.01
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / self.warmup_steps))
        order = list(range(len(train)))
        random.Random(self.seed).shuffle(order)
        curve, seen, step, loss_ema, started = [], 0, 0, None, time.perf_counter()
        self.model.train()
        self.set_checkpointing(True)
        for i in range(0, len(order), self.batch_size):
            batch, total = order[i : i + self.batch_size], 0.0
            for j in range(0, len(batch), self.micro_batch_size):
                examples = [
                    (
                        train[k]["text"],
                        {
                            "classifications": [
                                {
                                    "task": "label",
                                    "labels": labels,
                                    "true_label": [names[s] for s in train[k]["medsecid"]],
                                    "multi_label": True,
                                }
                            ]
                        },
                    )
                    for k in batch[j : j + self.micro_batch_size]
                ]
                loss = self.model(self.model.processor.collate_fn_train(examples))["total_loss"] / len(batch)
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(encoder + head, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            loss_ema = total if loss_ema is None else 0.98 * loss_ema + 0.02 * total
            step, seen = step + 1, seen + len(batch)
            if step % 500 == 0:
                minutes = (time.perf_counter() - started) / 60
                self.logger.info(f"step {step}, {seen}/{len(train)} examples, loss {loss_ema:.4f}, {minutes:.1f} min")
            while len(curve) < len(points) and seen >= points[len(curve)]:
                self.set_checkpointing(False)
                confidences = self.classify([row["text"] for row in val], labels)
                metrics = score_chunks(confidences, [set(row["medsecid"]) for row in val], ids_by_name, self.threshold)
                self.save_checkpoint(self.output_dir / "checkpoints" / str(points[len(curve)]))
                curve.append(
                    {
                        "n": points[len(curve)],
                        "step": step,
                        "loss_ema": loss_ema,
                        "train_min": (time.perf_counter() - started) / 60,
                    }
                    | {k: v for k, v in metrics.items() if k != "per_section"}
                )
                self.logger.info(
                    f"n {curve[-1]['n']}: val exact {metrics['exact']:.3f}, macro-F1 {metrics['macro']:.3f}"
                )
                self.model.train()
                self.set_checkpointing(True)
        best = max(point["macro"] for point in curve)
        pick = min((p for p in curve if p["macro"] >= best - self.tolerance), key=lambda p: p["n"])["n"]
        shutil.copytree(self.output_dir / "checkpoints" / str(pick) / "adapter", self.output_dir / "adapter")
        shutil.copy(self.output_dir / "checkpoints" / str(pick) / "head.pt", self.output_dir / "head.pt")
        result = {"pick": pick, "tol": self.tolerance, "curve": curve}
        (self.output_dir / "curve.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        self.logger.info(f"picked n = {pick} (smallest within {self.tolerance} of the best val macro-F1 {best:.3f})")
        return result

    def evaluate(self, corpus: MedSecIdCorpus, model_dir: Path) -> dict:
        import torch

        model_dir = Path(model_dir)
        splits, sections = corpus.load()
        names = {section["id"]: section["name"] for section in sections}
        ids_by_name = {name: section_id for section_id, name in names.items()}
        labels = [names[s] for s in sorted(names)]
        self.load_trained(model_dir)
        confidences, scores = {}, {}
        for split in ("val", "test"):
            rows = [row for row in splits[split] if row["medsecid"]]
            confidences[split] = self.classify([row["text"] for row in rows], labels)
            scores[split] = score_chunks(confidences[split], [set(r["medsecid"]) for r in rows], ids_by_name)
        metrics = {
            "hardware": torch.cuda.get_device_name(0) if self.device == "cuda" else self.device,
            "hyperparameters": self.hyperparameters,
            "splits": {
                split: {
                    "notes": len({row["row_id"] for row in rows}),
                    "chunks": len(rows),
                    "labelled_chunks": sum(bool(row["medsecid"]) for row in rows),
                }
                for split, rows in splits.items()
            },
            "scores": scores,
        }
        if all(row["primary"] is None for row in splits["train"]):
            self.logger.warning("The corpus has no primary sections: build it from NOTEEVENTS to fit the NEXT HMM")
        else:
            metrics["decoding"] = self.fit_decoder(splits, sections, confidences, model_dir)
        (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
        (model_dir / "test_confidences.json").write_text(json.dumps(confidences["test"]), encoding="utf-8")
        return metrics

    def compare_zero_shot(self, corpus: MedSecIdCorpus, model_dir: Path) -> dict:
        """
        The base GLiNER2, without adapter or trained head, against the trained model of model_dir as chunk classifiers:
        same test chunks, section names and threshold, scored against the MedSecId annotations. Test chunks whose text
        also occurs in the training split are left out for both, and the NEXT HMM is not used, since it is fitted on the
        training notes. The base model is also scored at the threshold with its best val macro-F1, because its
        confidences were never calibrated for these labels. The test confidences and annotated sections, without
        any note text, are saved beside the scores, so tables and figures need no further inference.
        """
        splits, sections = corpus.load()
        names = {section["id"]: section["name"] for section in sections}
        ids_by_name = {name: section_id for section_id, name in names.items()}
        labels = [names[s] for s in sorted(names)]
        trained_texts = {row["text"].strip() for row in splits["train"]}
        labelled = {split: [row for row in splits[split] if row["medsecid"]] for split in ("val", "test")}
        rows = {split: [r for r in labelled[split] if r["text"].strip() not in trained_texts] for split in labelled}
        gold = {split: [set(row["medsecid"]) for row in rows[split]] for split in rows}
        confidences = {}
        for name, load in (("zero_shot", self.load_zero_shot), ("fine_tuned", lambda: self.load_trained(model_dir))):
            load()
            confidences[name] = {s: self.classify([row["text"] for row in rows[s]], labels) for s in rows}
        threshold_grid = {
            t: score_chunks(confidences["zero_shot"]["val"], gold["val"], ids_by_name, t)["macro"]
            for t in THRESHOLD_GRID
        }
        tuned = max(THRESHOLD_GRID, key=threshold_grid.get)
        metrics = {
            "base_model": self.base_model_path.name,
            "n_test_chunks": len(rows["test"]),
            "n_test_chunks_in_train": len(labelled["test"]) - len(rows["test"]),
            "threshold": self.threshold,
            "tuned_threshold": tuned,
            "threshold_grid": threshold_grid,
            "test": {
                name: score_chunks(confidences[model]["test"], gold["test"], ids_by_name, threshold)
                for name, model, threshold in (
                    ("zero_shot", "zero_shot", self.threshold),
                    ("zero_shot_tuned", "zero_shot", tuned),
                    ("fine_tuned", "fine_tuned", self.threshold),
                )
            },
        }
        (Path(model_dir) / "zero_shot.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
        predictions = {
            "gold": [row["medsecid"] for row in rows["test"]],
            "primary": [row["primary"] for row in rows["test"]],
            "confidences": {name: by_split["test"] for name, by_split in confidences.items()},
        }
        (Path(model_dir) / "zero_shot_predictions.json").write_text(json.dumps(predictions), encoding="utf-8")
        return metrics

    def fit_decoder(self, splits: dict, sections: list[dict], confidences: dict, model_dir: Path) -> dict:
        sequences = {}
        for row in splits["train"]:
            sequences.setdefault(row["row_id"], []).append(row["primary"])
        hmm = SectionHmm.fit(sections, list(sequences.values()), threshold=self.threshold)
        notes = {}
        for split in ("val", "test"):
            notes[split] = {}
            rows = [row for row in splits[split] if row["medsecid"]]
            for row, conf in zip(rows, confidences[split]):
                notes[split].setdefault(row["row_id"], []).append((conf, row["primary"], set(row["medsecid"])))
            notes[split] = list(notes[split].values())
        tau_grid = {tau: score_decoding(hmm, notes["val"], tau) for tau in TAU_GRID}
        hmm.tau = max(TAU_GRID, key=lambda tau: tau_grid[tau]["primary_decoded"])
        decoding = {"tau_grid": tau_grid, "tau": hmm.tau}
        decoding |= {
            f"{split}_{tau_name}": score_decoding(hmm, notes[split], tau)
            for split in ("val", "test")
            for tau_name, tau in (("plain", 0), ("decoded", hmm.tau))
        }
        hmm_path = model_dir / "next_hmm.json"
        if hmm_path.exists():
            saved = SectionHmm.load(hmm_path)
            decoding["matches_saved_hmm"] = bool(
                saved.ids == hmm.ids
                and saved.tau == hmm.tau
                and abs(saved.start - hmm.start).max() < 1e-9
                and abs(saved.transitions - hmm.transitions).max() < 1e-9
            )
        else:
            hmm.save(
                hmm_path,
                f"MedSecId train split ({len(sequences):,} MIMIC-III discharge summaries): primary-section start and "
                "transition counts, add-one smoothing; tau chosen on val",
            )
        return decoding
