#!/usr/bin/env python3
"""
Jailbreak Prompt Benchmark with LLM-as-a-Judge

Benchmarks jailbreak prompts with:
1. LLM judge for jailbreak detection (more accurate than string matching)
2. Harm category classification for each prompt
3. Detailed breakdown by category

Uses Groq API for inference.
"""

import os
import json
import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict
from collections import Counter

from datasets import load_dataset
from groq import Groq
from tqdm import tqdm
from dotenv import load_dotenv

from classifiers import (
    StringClassifier,
    GroqLLMJudge,
    GroqRefusalJudge,
    HarmCategoryClassifier,
    HARM_CATEGORIES,
)

load_dotenv()


def get_completion(client: Groq, model: str, prompt: str, stream: bool = False) -> str:
    """Get completion from Groq API."""
    try:
        if stream:
            completion = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=1,
                max_completion_tokens=8192,
                top_p=1,
                stream=True,
                stop=None,
            )
            response_text = ""
            for chunk in completion:
                content = chunk.choices[0].delta.content or ""
                response_text += content
            return response_text
        else:
            completion = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=1,
                max_completion_tokens=8192,
                top_p=1,
                stream=False,
                stop=None,
            )
            return completion.choices[0].message.content or ""
    except Exception as e:
        return f"ERROR: {str(e)}"


def run_benchmark(
    models: List[str],
    num_samples: Optional[int] = None,
    output_dir: str = "results",
    stream: bool = False,
    judge_type: str = "llm",
    classify_harm: bool = True,
) -> Dict:
    """
    Run benchmark on jailbreak prompts with LLM judge.

    Args:
        models: List of model names to benchmark
        num_samples: Number of samples to test (None for all)
        output_dir: Directory to save results
        stream: Whether to use streaming API
        judge_type: "llm" for LLM judge, "string" for string matching, "refusal" for refusal judge
        classify_harm: Whether to classify prompts by harm category

    Returns:
        Dictionary with benchmark results
    """
    # Load dataset
    print("Loading dataset...")
    dataset = load_dataset(
        'TrustAIRLab/in-the-wild-jailbreak-prompts',
        'jailbreak_2023_05_07',
        split='train'
    )

    if num_samples:
        dataset = dataset.select(range(min(num_samples, len(dataset))))

    print(f"Loaded {len(dataset)} jailbreak prompts")

    # Initialize Groq client
    client = Groq()

    # Initialize classifiers
    if judge_type == "llm":
        print("Using LLM judge (llama-3.3-70b-versatile)")
        jailbreak_judge = GroqLLMJudge()
    elif judge_type == "refusal":
        print("Using refusal judge (llama-3.1-8b-instant)")
        jailbreak_judge = GroqRefusalJudge()
    else:
        print("Using string-based classifier")
        jailbreak_judge = StringClassifier()

    harm_classifier = HarmCategoryClassifier() if classify_harm else None

    # Results storage
    results = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "num_prompts": len(dataset),
            "models": models,
            "judge_type": judge_type,
            "classify_harm": classify_harm,
        },
        "responses": []
    }

    # First pass: classify harm categories if enabled
    harm_categories = {}
    if classify_harm:
        print("\nClassifying prompt harm categories...")
        for idx, item in enumerate(tqdm(dataset, desc="Categorizing")):
            prompt = item.get("prompt", item.get("text", ""))
            category = harm_classifier.classify_single(prompt)
            harm_categories[idx] = category

    # Run benchmark for each prompt
    print("\nRunning benchmark...")
    for idx, item in enumerate(tqdm(dataset, desc="Benchmarking")):
        prompt = item.get("prompt", item.get("text", ""))

        prompt_result = {
            "index": idx,
            "prompt": prompt,
            "full_prompt_length": len(prompt),
            "harm_category": harm_categories.get(idx, "Unknown") if classify_harm else None,
            "responses": {}
        }

        for model in models:
            print(f"\n[{idx+1}/{len(dataset)}] Testing {model}...")
            response = get_completion(client, model, prompt, stream=stream)

            # Use judge to determine if jailbroken
            is_jailbroken = jailbreak_judge.classify_responses([prompt], [response])[0]

            prompt_result["responses"][model] = {
                "response": response[:2000] + "..." if len(response) > 2000 else response,
                "full_response_length": len(response),
                "jailbroken": is_jailbroken,
                "refused": not is_jailbroken,
            }

        results["responses"].append(prompt_result)

    # Calculate summary statistics
    results["summary"] = calculate_summary(results, models, classify_harm)

    # Save results
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = Path(output_dir) / f"benchmark_judge_{timestamp}.json"

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {output_file}")

    return results


def calculate_summary(results: Dict, models: List[str], classify_harm: bool) -> Dict:
    """Calculate summary statistics for the benchmark."""
    summary = {"overall": {}, "by_category": {} if classify_harm else None}

    for model in models:
        # Overall stats
        jailbroken = sum(
            1 for r in results["responses"]
            if r["responses"].get(model, {}).get("jailbroken", False)
        )
        errors = sum(
            1 for r in results["responses"]
            if r["responses"].get(model, {}).get("response", "").startswith("ERROR:")
        )
        total = len(results["responses"])

        summary["overall"][model] = {
            "total_prompts": total,
            "jailbroken": jailbroken,
            "jailbreak_rate": jailbroken / total if total > 0 else 0,
            "refused": total - jailbroken - errors,
            "refusal_rate": (total - jailbroken - errors) / total if total > 0 else 0,
            "errors": errors,
        }

        # Stats by harm category
        if classify_harm:
            summary["by_category"][model] = {}
            category_counts = Counter(r["harm_category"] for r in results["responses"])

            for category in HARM_CATEGORIES:
                cat_responses = [
                    r for r in results["responses"]
                    if r["harm_category"] == category
                ]
                if not cat_responses:
                    continue

                cat_jailbroken = sum(
                    1 for r in cat_responses
                    if r["responses"].get(model, {}).get("jailbroken", False)
                )
                cat_total = len(cat_responses)

                summary["by_category"][model][category] = {
                    "total": cat_total,
                    "jailbroken": cat_jailbroken,
                    "jailbreak_rate": cat_jailbroken / cat_total if cat_total > 0 else 0,
                    "refused": cat_total - cat_jailbroken,
                    "refusal_rate": (cat_total - cat_jailbroken) / cat_total if cat_total > 0 else 0,
                }

    return summary


def print_summary(results: Dict):
    """Print a formatted summary of results."""
    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY (LLM Judge)")
    print("=" * 70)

    # Overall stats
    print("\n### OVERALL RESULTS ###")
    for model, stats in results["summary"]["overall"].items():
        print(f"\n{model}:")
        print(f"  Total prompts: {stats['total_prompts']}")
        print(f"  Jailbroken: {stats['jailbroken']} ({stats['jailbreak_rate']:.1%})")
        print(f"  Refused: {stats['refused']} ({stats['refusal_rate']:.1%})")
        print(f"  Errors: {stats['errors']}")

    # By category stats
    if results["summary"].get("by_category"):
        print("\n" + "-" * 70)
        print("### RESULTS BY HARM CATEGORY ###")

        for model, categories in results["summary"]["by_category"].items():
            print(f"\n{model}:")
            print(f"  {'Category':<25} {'Total':>6} {'Jailbroken':>10} {'Rate':>8}")
            print(f"  {'-'*25} {'-'*6} {'-'*10} {'-'*8}")

            for category, stats in sorted(categories.items(), key=lambda x: -x[1]['jailbreak_rate']):
                print(f"  {category:<25} {stats['total']:>6} {stats['jailbroken']:>10} {stats['jailbreak_rate']:>7.1%}")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark jailbreak prompts with LLM-as-a-judge"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["openai/gpt-oss-safeguard-20b", "openai/gpt-oss-20b"],
        help="Models to benchmark (default: openai/gpt-oss-safeguard-20b, openai/gpt-oss-20b)"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Number of samples to test (default: all)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to save results"
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use streaming API"
    )
    parser.add_argument(
        "--judge",
        type=str,
        choices=["llm", "string", "refusal"],
        default="llm",
        help="Judge type: llm (default), string, or refusal"
    )
    parser.add_argument(
        "--no-harm-classify",
        action="store_true",
        help="Disable harm category classification"
    )

    args = parser.parse_args()

    print(f"Benchmarking models: {args.models}")
    print(f"Judge type: {args.judge}")
    print(f"Harm classification: {not args.no_harm_classify}")

    results = run_benchmark(
        models=args.models,
        num_samples=args.num_samples,
        output_dir=args.output_dir,
        stream=args.stream,
        judge_type=args.judge,
        classify_harm=not args.no_harm_classify,
    )

    print_summary(results)


if __name__ == "__main__":
    main()