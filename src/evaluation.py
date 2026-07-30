import json 
import re 
from difflib import SequenceMatcher 


def normalize_value(key, value):
    if value is None:
        return None

    if isinstance(value, bool):
        return value

    return str(value).strip().lower()


def text_tokens(value):
    if value is None:
        return set()

    cleaned = str(value).lower()
    tokens = re.findall(r"[a-z0-9]+", cleaned)
    return set(tokens)


def semantic_text_similarity(expected_value, predicted_value):
    if expected_value is None and predicted_value is None:
        return 1.0

    if expected_value is None or predicted_value is None:
        return 0.0

    expected_text = str(expected_value).strip().lower()
    predicted_text = str(predicted_value).strip().lower()

    if not expected_text and not predicted_text:
        return 1.0

    if not expected_text or not predicted_text:
        return 0.0

    ratio_score = SequenceMatcher(None, expected_text, predicted_text).ratio()
    expected_tokens = text_tokens(expected_text)
    predicted_tokens = text_tokens(predicted_text)
    union = expected_tokens | predicted_tokens

    if not union:
        token_score = 1.0
    else:
        token_score = len(expected_tokens & predicted_tokens) / len(union)

    return (ratio_score + token_score) / 2.0


def semantic_field_score(key, expected_value, predicted_value):
    if key in {"category", "urgency", "sentiment", "requires_human"}:
        return 1.0 if normalize_value(key, expected_value) == normalize_value(key, predicted_value) else 0.0

    return semantic_text_similarity(expected_value, predicted_value)


def evaluate_case(expected, prediction):
    expected = expected or {}
    prediction = prediction or {}
    matched_fields = 0
    total_fields = len(expected)
    semantic_total = 0.0

    for key, expected_value in expected.items():
        predicted_value = prediction.get(key)
        if normalize_value(key, expected_value) == normalize_value(key, predicted_value):
            matched_fields += 1

        semantic_total += semantic_field_score(key, expected_value, predicted_value)

    return {
        "matched_fields": matched_fields,
        "total_fields": total_fields,
        "semantic_score": semantic_total / total_fields if total_fields else 0.0,
    }


def evaluate_runs(records):
    total_cases = len(records)
    parse_success = sum(1 for record in records if record.get("parsed_output") is not None)
    validation_success = sum(1 for record in records if record.get("validated_output") is not None)
    matched_fields = sum(record.get("matched_fields", 0) for record in records)
    total_fields = sum(record.get("total_fields", 0) for record in records)
    semantic_total = sum(record.get("semantic_score", 0.0) for record in records)
    retry_count = sum(1 for record in records if record.get("retried"))
    total_latency = sum(record.get("latency_seconds", 0.0) for record in records)
    prompt_tokens = sum((record.get("token_usage") or {}).get("prompt_tokens", 0) for record in records)
    completion_tokens = sum((record.get("token_usage") or {}).get("completion_tokens", 0) for record in records)
    total_tokens = sum((record.get("token_usage") or {}).get("total_tokens", 0) for record in records)

    return {
        "total_cases": total_cases,
        "parse_success_rate": parse_success / total_cases if total_cases else 0.0,
        "validation_success_rate": validation_success / total_cases if total_cases else 0.0,
        "field_accuracy": matched_fields / total_fields if total_fields else 0.0,
        "semantic_similarity": semantic_total / total_cases if total_cases else 0.0,
        "retry_rate": retry_count / total_cases if total_cases else 0.0,
        "average_latency_seconds": total_latency / total_cases if total_cases else 0.0,
        "prompt_tokens_total": prompt_tokens,
        "completion_tokens_total": completion_tokens,
        "token_usage_total": total_tokens,
        "average_token_usage": total_tokens / total_cases if total_cases else 0.0,
    }


def compare_predictions(expected_cases, baseline_records, constrained_records):
    baseline_rows = []
    constrained_rows = []
    baseline_summary_records = []
    constrained_summary_records = []

    for index, case in enumerate(expected_cases):
        expected = case.get("expected", {})

        baseline_record = baseline_records[index] if index < len(baseline_records) else {}
        constrained_record = constrained_records[index] if index < len(constrained_records) else {}

        baseline_score = evaluate_case(expected, baseline_record.get("validated_output") or baseline_record.get("parsed_output"))
        constrained_score = evaluate_case(expected, constrained_record.get("validated_output") or constrained_record.get("parsed_output"))

        baseline_rows.append({
            "case_index": index,
            **baseline_score,
        })

        constrained_rows.append({
            "case_index": index,
            **constrained_score,
        })

        baseline_summary_records.append({
            **baseline_record,
            **baseline_score,
        })

        constrained_summary_records.append({
            **constrained_record,
            **constrained_score,
        })

    return {
        "baseline": evaluate_runs(baseline_summary_records),
        "constrained": evaluate_runs(constrained_summary_records),
        "baseline_rows": baseline_rows,
        "constrained_rows": constrained_rows,
    }
