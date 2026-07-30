from baseline import BaseConfiguration, LLM
from evaluation import compare_predictions
from validation import validation_output

import json 
import time 
from pathlib import Path 



def load_test_cases():
    root = Path(__file__).resolve().parents[1]
    file_path = root / "data" / "test_cases.json"

    with open(file_path, "r", encoding="utf-8") as file:
        payload = json.load(file)

    if isinstance(payload, dict) and "test_cases" in payload:
        return payload["test_cases"]

    if isinstance(payload, list):
        return payload

    return []


def parse_json_output(output):
    if output is None:
        return None

    if isinstance(output, dict):
        return output

    try:
        cleaned = output.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.replace("```json", "").replace("```", "").strip()

        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1:
            cleaned = cleaned[start:end + 1]

        return json.loads(cleaned)
    except (json.JSONDecodeError, AttributeError):
        return None


def run_baseline(llm, text):
    raw_output, token_usage = llm.base_llm(text, return_usage=True)
    parsed_output = parse_json_output(raw_output)
    validated_output = validation_output(parsed_output) if parsed_output is not None else None

    return {
        "raw_output": raw_output,
        "parsed_output": parsed_output,
        "validated_output": validated_output,
        "retried": False,
        "token_usage": token_usage,
    }


def run_structured(llm, text):
    validated_output, retry_trace, token_usage = llm.structured_llm_retry(text, retries=1)

    return {
        "raw_output": None,
        "parsed_output": validated_output,
        "validated_output": validated_output,
        "retried": len(retry_trace) > 1,
        "retry_trace": retry_trace,
        "token_usage": token_usage,
    }


def main():
    test_cases = load_test_cases()
    llm = LLM(BaseConfiguration())

    baseline_records = []
    constrained_records = []
    run_cases = []

    for index, case in enumerate(test_cases):
        text = case.get("input", "")
        expected = case.get("expected", {})

        baseline_started = time.perf_counter()
        baseline_result = run_baseline(llm, text)
        baseline_result["latency_seconds"] = time.perf_counter() - baseline_started
        baseline_records.append(baseline_result)

        structured_started = time.perf_counter()
        structured_result = run_structured(llm, text)
        structured_result["latency_seconds"] = time.perf_counter() - structured_started
        constrained_records.append(structured_result)

        run_cases.append({
            "id": case.get("id", f"TC-{index + 1:03d}"),
            "name": case.get("name", ""),
            "input": text,
            "expected": expected,
            "baseline_output": baseline_result.get("validated_output") or {},
            "constrained_output": structured_result.get("validated_output") or {},
            "baseline_token_usage": baseline_result.get("token_usage", {}),
            "constrained_token_usage": structured_result.get("token_usage", {}),
            "baseline_latency_seconds": baseline_result.get("latency_seconds", 0.0),
            "constrained_latency_seconds": structured_result.get("latency_seconds", 0.0),
            "retry_trace": structured_result.get("retry_trace", []),
        })

    comparison = compare_predictions(test_cases, baseline_records, constrained_records)

    results = {
        "test_cases": run_cases,
        "summary": comparison,
    }

    root = Path(__file__).resolve().parents[1]
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    with open(results_dir / "benchmark_results.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("Baseline:")
    print(json.dumps(comparison["baseline"], indent=2))
    print("Structured:")
    print(json.dumps(comparison["constrained"], indent=2))

    return results


if __name__ == "__main__":
    main()
