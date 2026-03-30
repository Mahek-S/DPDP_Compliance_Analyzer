# Faculty Presentation Guide

## Suggested Problem Statement

Privacy policies are long, inconsistent, and difficult to audit manually against India’s Digital Personal Data Protection Act, 2023. This project builds a DPDP compliance analyzer that helps reviewers identify likely coverage gaps, supporting evidence, and improvement areas quickly.

## What The System Does

- accepts privacy policy text through upload, paste, or curated samples
- splits the policy into sentences
- evaluates each sentence using a hybrid pipeline:
  - mapped signal from an existing SBERT + BiLSTM sentence classifier
  - DPDP-specific keyword and evidence checks
- scores each checkpoint and highlights:
  - covered areas
  - missing areas
  - supporting evidence
  - recommended improvements
- exports CSV, JSON, HTML, and PDF reports

## Key Academic Positioning

This is a hybrid compliance-support system, not a fully DPDP-native classifier and not a legal advice system.

That is a strength because:

- it is honest about model limitations
- it improves explainability through rule-based evidence
- it shows how legacy privacy NLP assets can be adapted to a new legal framework

## Viva-Friendly Explanation Of The Model

The project uses Sentence-BERT embeddings and a BiLSTM-based classifier trained on an earlier privacy-policy label set. Those outputs are not treated as final DPDP truth. Instead, they are mapped into relevant DPDP checkpoints and combined with explicit DPDP evidence rules.

## Good Demo Flow

1. Start with a weak policy sample.
2. Show how the system flags missing checkpoints.
3. Run a stronger sample and show improved coverage.
4. Optionally run a real company policy excerpt to demonstrate real-world use.

## Limitations To State Clearly

- the classifier is not trained on a fully DPDP-labelled dataset
- keyword matches can overestimate coverage if policy wording is vague
- legal review is still required before real-world use
