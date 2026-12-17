# SOAPGraph

This is the code of my Master's dissertation, *Structure-Aware Medical SOAP Notes Using Graph-Based Retrieval-Augmented
Generation*, which I defended at UFMG in November 2026.

A SOAP note is how many physicians document a visit: what the patient says (Subjective), what was observed and
measured (Objective), what they think is going on (Assessment) and what to do about it (Plan). I wanted to know if an
LLM could write one from a real hospital discharge note, which is usually long and messy, without losing information
along the way or making things up.

The idea behind SOAPGraph is simple. Instead of giving the whole discharge note to the model, I split it into passages,
a small classifier says which section of the note each passage comes from, and that type decides which parts of the
SOAP note get to see it. Each of the four sections is then written on its own, from its own passages. The passages live
in a small graph in Neo4j, so you can always go back and check what a section was written from.

## What I found

I tested it on 569 discharge notes from MIMIC-IV with four open models (Llama 3.3 70B, Qwen 3 Next 80B, Phi-4 and
MediPhi).

- Most of the gain over just asking for the whole SOAP note comes from writing it one section at a time. The graph is
  not what does the heavy lifting there, and I think it is important to be upfront about that.
- SOAPGraph keeps up with giving the full note to every section (non-inferior in 12 of 12 tests, with a margin of 2
  points) and reads about 37% fewer input tokens to do it.
- When an LLM judge compares the notes side by side, it still prefers the full-note version on Comprehensiveness and
  Empowerment. So the result above is about factual content, not about preference.
- You don't need an LLM to build the graph. A fine-tuned GLiNER2 types a whole note in under a second on my RTX 5060 Ti,
  or in about 22 seconds on a CPU.

The notebooks are saved with their outputs, so you can look at the tables and figures without running anything.

## About the data

There is no patient data in this repository, and there won't be. MIMIC is only available to credentialed researchers,
under a data use agreement, and that also covers what I generated from it. So you won't find discharge notes, generated
SOAP notes, graph dumps or admission IDs here. The classifier weights are out too, since it was trained on MIMIC-III
notes, but the training code is here and uses the same split and hyperparameters.

If you have access to MIMIC-IV and need the results per admission (judge verdicts, QA answers, clinician ratings and
the list of sampled IDs), write to me at research@biomas.dev.

One warning: some of the models I used run on hosted APIs. Before sending any MIMIC text to one, check what PhysioNet
currently allows. That responsibility is yours.

## Running it

You will need:

- Python 3.10 to 3.12. I use [uv](https://docs.astral.sh/uv/), but pip works.
- Docker, for Neo4j.
- Access on PhysioNet to [MIMIC-IV](https://physionet.org/content/mimiciv/3.1/),
  [MIMIC-IV-ED](https://physionet.org/content/mimic-iv-ed/2.2/) and
  [MIMIC-IV-Note](https://physionet.org/content/mimic-iv-note/2.2/), plus
  [MIMIC-III](https://physionet.org/content/mimiciii/1.4/) if you want to train the classifier.
- A GPU to train the classifier. I used one with 16 GB.
- Somewhere to run the LLMs. They are all declared in `soapgraph/config/models.py`, and you will most likely have to
  edit it: I used a mix of OpenAI-compatible servers, Vertex AI and Hugging Face.

Create the `.env` before anything else, because the Makefile reads it:

```bash
cp .env_example .env          # fill in your PhysioNet login and your model endpoints
make install
make models                   # GLiNER2, GLiREL and the embedding model
make databases                # three Neo4j databases, one per graph
```

Then get the data and build the graphs:

```bash
make raw_data                 # downloads MIMIC-IV
make sample                   # draws the stratified sample
make llm_graphs               # the two graphs that need an LLM, and the reference questions for the QA
make classifier               # builds the MedSecId corpus, trains and evaluates the classifier
make soapgraph_graph          # the SOAPGraph graph, typed by that classifier
```

`make llm_graphs` is the slow and expensive one, since it calls a 70B model for every passage. SOAPGraph itself doesn't
use those graphs, but some of the conditions I compare it with do.

Then generate the notes and evaluate them:

```bash
make notes                    # every condition with every model
make qa_evaluation            # Coverage, Conformity and Consistency
make pairwise_evaluation      # pairwise LLM judge
make judge_agreement          # the panel of judges
```

That is a lot of LLM calls. To start smaller, choose the conditions and the models:

```bash
make notes PIPELINES="soapgraph per-section" MODELS="mediphi_3_8b"
```

These are the conditions, with the same names as in the dissertation:

| Name | What it does | Folder in `data/results` |
|---|---|---|
| `soapgraph` | SOAPGraph, the final version | `soapgraph_medsecid` |
| `baseline` | the whole note in a single call | `naive` |
| `per-section` | the whole note, but one call per section | `per_section` |
| `rag` | passages retrieved by embedding similarity | `rag_pipeline` |
| `summary-routing` | summaries routed to the sections, without the graph | `summary_routing` |
| `soapgraph-summary` | the first version, where an LLM summarizes and routes the passages | `soapgraph` |
| `soapgraph-llmtyped` | passages typed from titles written by an LLM | `soapgraph_raw_typed_dep_ord` |

Watch out for the folders: they kept the names I used during development, so the results of `soapgraph` are in
`soapgraph_medsecid`, and the folder called `soapgraph` has the first version. If you run the conditions one by one, run
`soapgraph-summary` before `rag` and `summary-routing`, because both take their token budgets from its notes. The
ablations are `raw-llm-routed`, `raw-typed` and `summary-typed`.

`make help` lists all the commands.

## The notebooks

| Notebook | What is in it |
|---|---|
| `01-cohort-and-sampling` | who is in the sample, and which notes were usable |
| `02-automated-qa-evaluation` | the main results: QA scores and the non-inferiority tests |
| `03-human-evaluations` | what the clinicians answered and how well the automatic evaluators match them |
| `04-judge-panel` | how I picked the LLM judge |
| `05-pairwise-results` | the pairwise comparisons |
| `06-ablations` | what each change to the pipeline does |
| `08-section-classifier` | the classifier, including how it compares with GLiNER2 without fine-tuning |

`make reports` runs all of them, but not in numerical order: 04 has to come before 03 and 05, and everything depends on
01. It writes the LaTeX tables and figures to `reports/`. Notebooks 03 and 04 also need the human ratings, which of
course you can't regenerate by running code. There is no 07, it only had extra analyses for the defense slides.

## Where things are

```
soapgraph/
  config/      models, paths and settings
  data/        MIMIC download, sampling, graph construction, MedSecId corpus
  modeling/    the pipelines, retrievers, evaluators and the section classifier
  results/     scripts that generate and evaluate the notes
  paperlib/    statistics, tables and figures used by the notebooks
notebooks/
```

## Citing

```bibtex
@mastersthesis{alves2026soapgraph,
  author = {Alves, Matheus da Silva},
  title  = {Structure-Aware Medical {SOAP} Notes Using Graph-Based Retrieval-Augmented Generation},
  school = {Universidade Federal de Minas Gerais},
  year   = {2026}
}
```

The classifier only exists because of the [MedSecId](https://zenodo.org/record/7150451) annotations, so please cite them
too if you use it.

## Thanks

To my advisors, to the clinicians who gave their time to read and score the notes, and to the people at the SPEED lab.

If something doesn't work or isn't clear, open an issue. The code is under the [MIT license](LICENSE). MIMIC and the
models have their own terms.

Matheus Alves
