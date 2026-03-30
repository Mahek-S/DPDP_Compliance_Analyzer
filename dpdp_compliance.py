from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List


@dataclass(frozen=True)
class Checkpoint:
    name: str
    description: str
    recommendation: str
    keyword_groups: List[List[str]]
    mapped_model_label: str | None = None
    priority: str = "medium"


DPDP_CHECKPOINTS: List[Checkpoint] = [
    Checkpoint(
        name="Notice and transparent processing",
        description="The policy should explain what data is collected, why it is processed, and how individuals can understand the processing.",
        recommendation="Add a plain-language notice describing the categories of personal data, processing purposes, and the main ways people can contact the organisation.",
        keyword_groups=[
            ["notice", "privacy notice", "privacy policy"],
            ["personal data", "personal information"],
            ["collect", "process", "use"],
            ["purpose", "why we collect"],
        ],
        mapped_model_label="Lawfulness, Fairness and Transparency",
        priority="high",
    ),
    Checkpoint(
        name="Consent management and withdrawal",
        description="The policy should explain how consent is obtained where required and how it can be withdrawn.",
        recommendation="State how consent is captured, how users can withdraw it, and what happens after withdrawal requests are received.",
        keyword_groups=[
            ["consent", "agree", "permission"],
            ["withdraw", "revoke", "opt out", "unsubscribe"],
            ["request", "settings", "contact us"],
        ],
        priority="high",
    ),
    Checkpoint(
        name="Purpose limitation",
        description="Personal data should be tied to specific and communicated purposes.",
        recommendation="List the specific business purposes for each major category of personal data instead of using broad catch-all wording.",
        keyword_groups=[
            ["purpose", "purposes"],
            ["provide", "deliver", "service"],
            ["marketing", "analytics", "support", "billing", "security"],
        ],
        mapped_model_label="Purpose Limitation",
        priority="medium",
    ),
    Checkpoint(
        name="Data minimisation",
        description="The policy should show that only data necessary for the stated purposes is collected.",
        recommendation="Clarify that collection is limited to data needed for the stated purposes and identify any optional fields separately.",
        keyword_groups=[
            ["necessary", "limited to", "minimum"],
            ["only collect", "only use", "relevant"],
            ["optional", "mandatory"],
        ],
        mapped_model_label="Data Minimization",
        priority="medium",
    ),
    Checkpoint(
        name="Accuracy and correction",
        description="Individuals should be able to correct or update personal data, and the organisation should keep data reasonably accurate.",
        recommendation="Explain how users can access, update, or correct their personal data and how correction requests are handled.",
        keyword_groups=[
            ["accurate", "accuracy", "up to date"],
            ["correct", "rectify", "update"],
            ["access", "review", "edit profile"],
        ],
        mapped_model_label="Accuracy",
        priority="medium",
    ),
    Checkpoint(
        name="Retention limitation and erasure",
        description="The policy should explain how long data is kept and when it is deleted or erased.",
        recommendation="Add retention periods or criteria, and describe when personal data is erased after the purpose is complete or consent is withdrawn.",
        keyword_groups=[
            ["retain", "retention", "store"],
            ["delete", "erase", "remove"],
            ["as long as necessary", "retention period", "no longer needed"],
        ],
        mapped_model_label="Storage Limitation",
        priority="high",
    ),
    Checkpoint(
        name="Security safeguards",
        description="Reasonable security measures should be described for protecting personal data.",
        recommendation="Describe the technical and organisational safeguards used to protect personal data and how incidents are escalated internally.",
        keyword_groups=[
            ["security", "safeguard", "protect"],
            ["encryption", "access control", "secure", "ssl"],
            ["breach", "incident", "unauthorised"],
        ],
        mapped_model_label="Integrity and Confidentiality",
        priority="high",
    ),
    Checkpoint(
        name="Grievance redressal",
        description="The policy should offer a grievance or complaint route and identify a contact path for privacy-related concerns.",
        recommendation="Include a grievance redressal process with contact details, expected response timelines, and escalation guidance.",
        keyword_groups=[
            ["grievance", "complaint", "concern"],
            ["contact us", "email us", "support"],
            ["response", "resolve", "escalate"],
        ],
        priority="high",
    ),
    Checkpoint(
        name="Children's data and parental consent",
        description="If the service is used by children, the policy should describe age-gating and verifiable parental or guardian consent controls.",
        recommendation="If children may use the service, explain age thresholds, parental or guardian consent, and restrictions on tracking or behavioural monitoring.",
        keyword_groups=[
            ["child", "children", "minor"],
            ["parent", "guardian", "parental consent"],
            ["age verification", "age gate", "verifiable consent"],
        ],
        priority="high",
    ),
    Checkpoint(
        name="Accountability and governance",
        description="The organisation should show ownership over compliance through responsible contacts, internal controls, and vendor oversight.",
        recommendation="Identify who owns privacy compliance, how service providers are managed, and how the organisation reviews compliance over time.",
        keyword_groups=[
            ["accountable", "responsible", "compliance"],
            ["service provider", "processor", "vendor", "third party"],
            ["contact", "officer", "governance", "audit"],
        ],
        mapped_model_label="Accountability",
        priority="medium",
    ),
]


MODEL_LABELS = {
    0: "Lawfulness, Fairness and Transparency",
    1: "Purpose Limitation",
    2: "Data Minimization",
    3: "Accuracy",
    4: "Storage Limitation",
    5: "Integrity and Confidentiality",
    6: "Accountability",
}


@lru_cache(maxsize=1)
def load_models():
    import nltk
    import torch
    from sentence_transformers import SentenceTransformer
    from torch import nn

    for resource_path, resource_name in [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    ]:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(resource_name, quiet=True)

    class SBertClassifier(nn.Module):
        def __init__(self, embedding_dim: int, num_labels: int):
            super().__init__()
            self.lstm = nn.LSTM(embedding_dim, 128, batch_first=True, bidirectional=True)
            self.fc = nn.Linear(256, num_labels)

        def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
            _, (hidden, _) = self.lstm(embeddings.unsqueeze(1))
            hidden = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)
            return self.fc(hidden)

    sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
    embedding_dim = sentence_model.get_sentence_embedding_dimension()
    classifier = SBertClassifier(embedding_dim, num_labels=7)
    classifier.load_state_dict(
        torch.load("./models/sentence_sbert_model_path.pth", map_location=torch.device("cpu"))
    )
    classifier.eval()
    return sentence_model, classifier, "cpu", torch


def split_policy_sentences(policy_text: str) -> List[str]:
    normalized_text = (
        policy_text.replace("Pvt. Ltd.", "Pvt Ltd")
        .replace("Pvt. Ltd", "Pvt Ltd")
        .replace("Private Ltd.", "Private Ltd")
        .replace("Private Limited.", "Private Limited")
        .replace("Ltd.", "Ltd")
        .replace("Pvt.", "Pvt")
    )
    try:
        from nltk.tokenize import sent_tokenize

        raw_sentences = sent_tokenize(normalized_text)
    except Exception:
        raw_sentences = normalized_text.replace("\n", " ").split(".")

    sentences = [sentence.strip() for sentence in raw_sentences if sentence.strip()]
    ignored_fragments = {
        "ltd.",
        "ltd",
        "pvt.",
        "pvt",
        "private ltd.",
        "private limited",
        "pvt. ltd.",
        "pvt ltd.",
    }
    cleaned_sentences = []
    for sentence in sentences:
        sentence_lower = sentence.lower().strip()
        if sentence_lower in ignored_fragments:
            continue
        if len(sentence.split()) < 3:
            continue
        if _is_low_value_sentence(sentence):
            continue
        cleaned_sentences.append(sentence)
    return cleaned_sentences


def _is_low_value_sentence(sentence: str) -> bool:
    normalized = (
        sentence.lower()
        .replace(".", " ")
        .replace(",", " ")
        .replace("(", " ")
        .replace(")", " ")
    )
    tokens = [token for token in normalized.split() if token]
    corporate_tokens = {
        "ltd",
        "pvt",
        "private",
        "limited",
        "inc",
        "llp",
        "corp",
        "company",
        "services",
    }
    if len(tokens) <= 4 and all(token in corporate_tokens for token in tokens):
        return True
    return False


def classify_sentences_with_model(policy_sentences: List[str], threshold: float = 0.8):
    sentence_model, classifier, device, torch = load_models()
    results = []

    for sentence in policy_sentences:
        label_scores: Dict[str, float] = {}
        if len(sentence.split()) > 11:
            embedding = sentence_model.encode(sentence, convert_to_tensor=True).to(device)
            with torch.no_grad():
                outputs = classifier(embedding.unsqueeze(0))
                probs = torch.sigmoid(outputs).squeeze(0).cpu().numpy()
            for idx, score in enumerate(probs):
                label_name = MODEL_LABELS.get(idx)
                if label_name:
                    label_scores[label_name] = float(score)

        results.append(
            {
                "sentence": sentence,
                "label_scores": label_scores,
                "predicted_labels": [
                    label for label, score in label_scores.items() if score >= threshold
                ],
            }
        )

    return results


def _sentence_keyword_score(sentence: str, keyword_groups: List[List[str]]) -> tuple[float, int]:
    sentence_lower = sentence.lower()
    matched_groups = 0
    for group in keyword_groups:
        if any(term in sentence_lower for term in group):
            matched_groups += 1

    total_groups = len(keyword_groups) or 1
    return matched_groups / total_groups, matched_groups


def analyze_dpdp_compliance(policy_text: str, threshold: float = 0.75):
    sentences = split_policy_sentences(policy_text)
    sentence_results = classify_sentences_with_model(sentences, threshold=threshold)
    findings = {}

    for checkpoint in DPDP_CHECKPOINTS:
        best_score = 0.0
        best_sentence = None
        matched_groups = 0
        keyword_signal = 0.0
        model_signal = 0.0

        for sentence_result in sentence_results:
            sentence = sentence_result["sentence"]
            kw_score, kw_matches = _sentence_keyword_score(sentence, checkpoint.keyword_groups)
            model_score = 0.0
            if checkpoint.mapped_model_label:
                model_score = sentence_result["label_scores"].get(checkpoint.mapped_model_label, 0.0)

            combined_score = max(kw_score, model_score)
            if combined_score > best_score:
                best_score = combined_score
                best_sentence = sentence
                matched_groups = kw_matches
                keyword_signal = kw_score
                model_signal = model_score

        findings[checkpoint.name] = {
            "compliant": best_score >= threshold,
            "score": round(best_score, 3),
            "keyword_signal": round(keyword_signal, 3),
            "model_signal": round(model_signal, 3),
            "matched_keyword_groups": matched_groups,
            "description": checkpoint.description,
            "recommendation": checkpoint.recommendation,
            "evidence": best_sentence,
            "mapped_model_label": checkpoint.mapped_model_label,
            "priority": checkpoint.priority,
            "signal_source": determine_signal_source(keyword_signal, model_signal),
        }

    return {
        "sentences": sentences,
        "sentence_results": sentence_results,
        "findings": findings,
        "summary": build_summary(findings),
        "gap_summary": build_gap_summary(findings),
    }


def build_summary(findings: Dict[str, Dict]):
    total = len(findings)
    compliant = sum(1 for details in findings.values() if details["compliant"])
    score = round((compliant / total) * 100, 1) if total else 0.0
    return {
        "total_checkpoints": total,
        "compliant_checkpoints": compliant,
        "non_compliant_checkpoints": total - compliant,
        "overall_score": score,
    }


def determine_signal_source(keyword_signal: float, model_signal: float) -> str:
    if keyword_signal > 0 and model_signal > 0:
        return "Hybrid"
    if keyword_signal > 0:
        return "Keyword evidence"
    if model_signal > 0:
        return "Mapped model"
    return "No evidence"


def build_gap_summary(findings: Dict[str, Dict]):
    priority_gaps = [
        checkpoint
        for checkpoint, details in findings.items()
        if not details["compliant"] and details.get("priority") == "high"
    ]
    secondary_gaps = [
        checkpoint
        for checkpoint, details in findings.items()
        if not details["compliant"] and details.get("priority") != "high"
    ]
    strong_areas = [
        checkpoint
        for checkpoint, details in findings.items()
        if details["compliant"] and details["score"] >= 0.85
    ]
    return {
        "priority_gaps": priority_gaps,
        "secondary_gaps": secondary_gaps,
        "strong_areas": strong_areas,
    }


def build_export_rows(findings: Dict[str, Dict]):
    return [
        {
            "Checkpoint": checkpoint,
            "Priority": details["priority"].title(),
            "Status": "Covered" if details["compliant"] else "Needs work",
            "Score": details["score"],
            "Keyword Signal": details["keyword_signal"],
            "Model Signal": details["model_signal"],
            "Signal Source": details["signal_source"],
            "Evidence": details["evidence"] or "",
            "Recommendation": details["recommendation"],
        }
        for checkpoint, details in findings.items()
    ]
