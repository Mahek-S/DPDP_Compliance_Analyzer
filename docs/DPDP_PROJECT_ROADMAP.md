# DPDP Project Roadmap

## Current State

The current project is a DPDP-oriented compliance accelerator built on top of an earlier privacy sentence-classification system. It is suitable for:

- privacy policy gap reviews
- internal demonstrations
- compliance workshop preparation
- evidence gathering before legal review

It is not yet a dedicated DPDP-native ML system.

## Phase 1: Stabilise The Hybrid Analyzer

Goals:

- add tests for checkpoint scoring and summary calculations
- keep the Streamlit UI and CLI outputs aligned
- create curated sample policies for covered and non-covered scenarios
- document assumptions and legal limitations clearly

Deliverables:

- unit tests for scoring logic
- sample policy fixtures
- release notes for each checkpoint

## Phase 2: Build A DPDP Label Taxonomy

Create a label set grounded in the Digital Personal Data Protection Act, 2023. Suggested labels:

- Notice
- Consent capture
- Consent withdrawal
- Purpose limitation
- Data minimisation
- Accuracy and correction
- Retention and erasure
- Security safeguards
- Grievance redressal
- Children's data
- Parental consent
- Accountability and vendor governance
- Cross-border transfer disclosure
- Data principal rights handling

## Phase 3: Create A DPDP Training Dataset

Recommended sources:

- public privacy policies from Indian consumer apps, fintechs, healthtechs, edtechs, SaaS, and ecommerce services
- internal anonymised policy clauses if available
- synthetic clauses drafted by privacy teams to cover rare scenarios

## Phase 4: Model Upgrade

Recommended experiments:

- baseline transformer classifier with sigmoid multi-label outputs
- legal-domain sentence embeddings if available
- checkpoint-specific binary heads for scarce labels
- retrieval-assisted evidence extraction for report generation

## Phase 5: Compliance Workflow Features

Suggested product additions:

- remediation templates by checkpoint
- clause library for compliant wording
- issue severity scoring
- owner assignment and review status
- audit trail for policy versions

## Recommended Immediate Next Step

Build a first DPDP-labelled dataset spreadsheet and freeze the annotation guide before retraining anything.
