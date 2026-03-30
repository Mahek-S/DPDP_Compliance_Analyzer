# DPDP Compliance Analyzer

An NLP-assisted privacy policy analyzer aligned with India’s Digital Personal Data Protection Act, 2023.

## Project Purpose

This project analyzes privacy policy text and checks whether it contains evidence for major DPDP-aligned compliance areas such as:

- notice and transparency
- consent and withdrawal
- purpose limitation
- data minimisation
- accuracy and correction
- retention and erasure
- security safeguards
- grievance redressal
- children’s data and parental consent
- accountability and governance

The goal is not to replace legal review. The goal is to make privacy-policy review faster, more explainable, and more structured.

## What The Project Actually Does

The application accepts privacy policy text through:

- paste text
- upload file
- curated sample policies

Then it:

1. splits the policy into sentences
2. evaluates each sentence using a hybrid pipeline
3. scores each DPDP checkpoint
4. surfaces the strongest evidence sentence for each checkpoint
5. marks the checkpoint as `Covered` or `Needs work`
6. provides gap analysis and exportable reports

## Core Approach

This project uses a hybrid compliance-analysis pipeline.

### 1. Sentence embedding model

The backend uses:

- `SentenceTransformer("all-MiniLM-L6-v2")`

This model converts each sentence into a dense semantic embedding.

### 2. Legacy sentence classifier

The project loads a saved classifier from:

- [`models/sentence_sbert_model_path.pth`](models/sentence_sbert_model_path.pth)

This classifier is a BiLSTM-based model on top of SBERT sentence embeddings. It predicts an older privacy label set such as:

- Lawfulness, Fairness and Transparency
- Purpose Limitation
- Data Minimization
- Accuracy
- Storage Limitation
- Integrity and Confidentiality
- Accountability

### 3. DPDP-specific rule layer

Because the legacy classifier is not DPDP-native, the project also uses explicit keyword and evidence matching for each DPDP checkpoint.

### 4. Hybrid checkpoint scoring

For every checkpoint, the backend compares all policy sentences and keeps the highest-scoring sentence as the evidence sentence.

This lets the tool remain:

- explainable
- practical for demos
- honest about model limitations

## Why A Real Company Policy May Not Score 100%

This analyzer measures **textual evidence** in the privacy policy.

It does **not** directly prove whether a company is legally compliant in real life.

A real company may still score lower if:

- its wording is legally broad rather than explicit
- the clause does not match the project’s checkpoint keywords strongly enough
- the legacy classifier does not align perfectly with DPDP-specific concepts
- the selected threshold is conservative

So the output should be interpreted as:

`policy-text coverage under this analyzer`, not a final legal verdict

## Current UI Features

The Streamlit app provides:

- configurable threshold-based scoring
- summary metrics for covered checkpoints, gaps, readiness, and risk
- a centered radar chart for checkpoint coverage
- checkpoint-level evidence sentences
- recommendations only for missing or weak checkpoints
- exportable CSV, JSON, HTML, and PDF reports

## Important Files

### Main application

- [`main.py`](main.py): Streamlit user interface
- [`dpdp_compliance.py`](dpdp_compliance.py): scoring logic, sentence analysis, checkpoint definitions
- [`dpdp_compliance_report.py`](dpdp_compliance_report.py): HTML and PDF report generation
- [`dpdp_compliance_checker.py`](dpdp_compliance_checker.py): lightweight compatibility wrapper

### Models

- [`models/sentence_sbert_model_path.pth`](models/sentence_sbert_model_path.pth): main model file used by the app

### Samples

- [`sample_policy.txt`](sample_policy.txt): strong sample policy
- [`samples/sample_policy_mixed.txt`](samples/sample_policy_mixed.txt): partially covered sample
- [`samples/sample_policy_weak.txt`](samples/sample_policy_weak.txt): weak sample for gap-analysis demos

### Reference / background material

- [`dataset/dpdp_annotation_template.csv`](dataset/dpdp_annotation_template.csv): starter schema for future DPDP-native annotation work
- [`docs/FACULTY_PRESENTATION_GUIDE.md`](docs/FACULTY_PRESENTATION_GUIDE.md): project presentation support
- [`docs/DPDP_PROJECT_ROADMAP.md`](docs/DPDP_PROJECT_ROADMAP.md): future direction and model-upgrade roadmap

## How Evidence Sentences Are Chosen

For each DPDP checkpoint:

1. the backend checks every sentence in the policy
2. it computes a keyword score
3. it computes a mapped model score where applicable
4. it takes the stronger signal
5. the highest-scoring sentence becomes the displayed evidence sentence

This is why the system can explain *why* a checkpoint was marked covered or weak.

## Threshold Recommendation

The default threshold in the app is:

- `0.70`

Why:

- `0.75` is stricter and better for conservative screening
- `0.60` is more permissive and may over-credit weak clauses
- `0.70` is a balanced default for both curated examples and real policy excerpts

## Installation

### Prerequisites

- Python 3.10+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

## Running The Project

### Streamlit app

```bash
streamlit run main.py
```

## Limitations

- the classifier is not trained on a fully DPDP-labelled dataset
- some checkpoints rely heavily on explicit wording
- threshold choice affects how strict the results appear
- legal review is still required for real-world compliance assessment

## Future Improvements

- build a DPDP-native labelled dataset
- fine-tune a dedicated India-specific classifier
- improve retrieval of cleaner evidence clauses
- add clause-level remediation templates
- expand support for data principal rights workflows and transfer disclosures

