import json
from pathlib import Path

import numpy as np


class SectionHmm:  # pylint: disable=too-many-instance-attributes
    """
    Decodes the primary section of each chunk jointly along a note: the classifier's confidences are the emissions,
    and the start and transition probabilities come from the section sequences of the training notes.
    """

    def __init__(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, sections: list[dict], start, transitions, tau: float = 1.0, threshold: float = 0.5
    ):
        self.sections = sections
        self.ids = [section["id"] for section in sections]
        self.names = {section["id"]: section["name"] for section in sections}
        self.ids_by_name = {name: section_id for section_id, name in self.names.items()}
        self.start = np.asarray(start, dtype=float)
        self.transitions = np.asarray(transitions, dtype=float)
        self.tau = float(tau)
        self.threshold = float(threshold)

    @classmethod
    def fit(cls, sections: list[dict], sequences: list[list[str]], **kwargs) -> "SectionHmm":
        index = {section["id"]: i for i, section in enumerate(sections)}
        start, transitions = np.ones(len(sections)), np.ones((len(sections), len(sections)))
        for sequence in sequences:
            states = [index[s] for s in sequence if s in index]
            if not states:
                continue
            start[states[0]] += 1
            for a, b in zip(states, states[1:]):
                transitions[a, b] += 1
        return cls(sections, start / start.sum(), transitions / transitions.sum(1, keepdims=True), **kwargs)

    @classmethod
    def load(cls, path: Path) -> "SectionHmm":
        decoder = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(decoder["labels"], decoder["start"], decoder["transitions"], decoder["tau"], decoder["threshold"])

    def save(self, path: Path, source: str):
        decoder = {
            "labels": self.sections,
            "start": self.start.tolist(),
            "transitions": self.transitions.tolist(),
            "tau": self.tau,
            "threshold": self.threshold,
            "source": source,
        }
        Path(path).write_text(json.dumps(decoder), encoding="utf-8")

    def top(self, confidence: dict) -> str:
        return self.ids_by_name[max(confidence, key=confidence.get)]

    def decode(self, confidences: list[dict], tau: float | None = None) -> list[str]:
        tau = self.tau if tau is None else tau
        scores = np.array([[max(conf.get(self.names[s], 0.0), 1e-6) for s in self.ids] for conf in confidences])
        emissions = tau * np.log(scores / scores.sum(axis=1, keepdims=True))
        log_transitions = np.log(self.transitions)
        viterbi = np.zeros(emissions.shape)
        backpointers = np.zeros(emissions.shape, dtype=int)
        viterbi[0] = np.log(self.start) + emissions[0]
        for t in range(1, len(emissions)):
            step = viterbi[t - 1][:, None] + log_transitions
            backpointers[t] = step.argmax(0)
            viterbi[t] = step.max(0) + emissions[t]
        path = [int(viterbi[-1].argmax())]
        for t in range(len(emissions) - 1, 0, -1):
            path.append(int(backpointers[t, path[-1]]))
        return [self.ids[i] for i in reversed(path)]

    def label_sets(self, confidences: list[dict], tau: float | None = None) -> list[tuple[str, set[str]]]:
        labelled = []
        for conf, primary in zip(confidences, self.decode(confidences, tau)):
            top = self.top(conf)
            others = {
                self.ids_by_name[n] for n, c in conf.items() if c >= self.threshold and self.ids_by_name[n] != top
            }
            labelled.append((primary, {primary} | others))
        return labelled
