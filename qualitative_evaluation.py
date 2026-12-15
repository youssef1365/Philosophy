import argparse
import csv
import gc
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from my_model.config import QwenCPTConfig

CPT_ADAPTER_DIR = ROOT / "checkpoints" / "qwen_philosophy_lora"
SFT_ADAPTER_DIR = ROOT / "checkpoints" / "qwen_philosophy_sft_lora"
OUTPUT_DIR = ROOT / "evaluation" / "qualitative_results"
MAX_INPUT_TOKENS = 512
SEED = 42

SYSTEM_PROMPT = (
    "You are an assistant answering questions about philosophy. "
    "Give a clear, accurate, well-reasoned answer. Distinguish a "
    "philosopher's own position from later interpretations. Do not "
    "invent quotations or references. Address every part of the question."
)

CRITERIA = [
    "philosophical_accuracy",
    "relevance",
    "conceptual_depth",
    "logical_coherence",
    "philosophical_faithfulness",
]

# Each question receives a budget based on the work it asks the model to do.
# This changes the available answer length, not the question or scoring criteria.
QUESTIONS = [
    # Plato
    ("Plato", "Explain Plato's theory of Forms and the relationship between Forms and sensible objects."),
    ("Plato", "What is the distinction between knowledge and opinion in Plato's philosophy?"),
    ("Plato", "Explain the allegory of the cave and what it suggests about education and knowledge."),
    ("Plato", "Why does Plato argue that philosophers should rule the ideal city?"),
    ("Plato", "How does the tripartite soul explain justice in Plato's Republic?"),
    ("Plato", "What is the relationship between the Form of the Good and other Forms?"),
    ("Plato", "How does Plato understand the relationship between desire, reason, and the good life?"),
    ("Plato", "What problem is Plato addressing through the distinction between appearance and reality?"),

    # Aristotle
    ("Aristotle", "Explain Aristotle's four causes and illustrate how they work together."),
    ("Aristotle", "What does Aristotle mean by substance, and how does it relate to form and matter?"),
    ("Aristotle", "Explain the concept of potentiality and actuality in Aristotle's metaphysics."),
    ("Aristotle", "What is eudaimonia, and why is it central to Aristotle's ethics?"),
    ("Aristotle", "Explain the doctrine of the mean and clarify why it is not simply a mathematical midpoint."),
    ("Aristotle", "How does Aristotle distinguish practical wisdom from theoretical wisdom?"),
    ("Aristotle", "What is the role of habituation in the development of virtue?"),
    ("Aristotle", "How does Aristotle explain the unmoved mover?"),

    # Hume
    ("Hume", "Explain Hume's distinction between impressions and ideas."),
    ("Hume", "Why does Hume argue that our idea of causation is not derived from a necessary connection we perceive?"),
    ("Hume", "Explain the problem of induction in Hume's philosophy."),
    ("Hume", "What role does custom or habit play in human understanding, according to Hume?"),
    ("Hume", "How does Hume challenge the idea of a stable, enduring self?"),
    ("Hume", "Explain Hume's account of the relationship between reason and the passions."),
    ("Hume", "What is Hume's argument concerning miracles, and what is its underlying reasoning?"),
    ("Hume", "How does Hume's empiricism limit what we can claim to know about the external world?"),

    # Kant
    ("Kant", "Explain Kant's distinction between analytic and synthetic judgments."),
    ("Kant", "What are synthetic a priori judgments, and why are they important to Kant's project?"),
    ("Kant", "Explain the distinction between phenomena and noumena."),
    ("Kant", "What role do space and time play in Kant's account of human experience?"),
    ("Kant", "What are the categories of the understanding, and what do they contribute to experience?"),
    ("Kant", "Explain the categorical imperative and how it differs from hypothetical imperatives."),
    ("Kant", "What does Kant mean by autonomy, and why is it essential to morality?"),
    ("Kant", "How does Kant respond to the problem of causality raised by Hume?"),

    # Nietzsche
    ("Nietzsche", "What does Nietzsche mean by the distinction between master morality and slave morality?"),
    ("Nietzsche", "Explain the concept of ressentiment and its role in Nietzsche's genealogy of morality."),
    ("Nietzsche", "What does Nietzsche mean by the death of God, and what consequences does it have?"),
    ("Nietzsche", "Explain the concept of the will to power without reducing it to a simple desire for political power."),
    ("Nietzsche", "What is the Übermensch, and how does it relate to the revaluation of values?"),
    ("Nietzsche", "What does eternal recurrence mean, and what philosophical challenge does it pose?"),
    ("Nietzsche", "How does Nietzsche criticize the traditional opposition between good and evil?"),
    ("Nietzsche", "What is Nietzsche's critique of the ascetic ideal?"),

    # Comparative and critical questions
    ("Comparison", "Compare Plato's and Aristotle's accounts of the relationship between universals and particular things."),
    ("Comparison", "Compare Hume's and Kant's accounts of causality. What problem does Kant attempt to solve?"),
    ("Comparison", "How do Aristotle and Kant differ in their approaches to virtue and moral judgment?"),
    ("Comparison", "Compare Hume's account of the self with Nietzsche's critique of the unified subject."),
    ("Comparison", "How do Plato and Nietzsche differ in their understanding of truth and appearance?"),
    ("Comparison", "Can Hume's empiricism and Kant's transcendental philosophy be understood as competing responses to the limits of knowledge? Explain."),
    ("Comparison", "Compare Aristotle's account of happiness with Nietzsche's account of self-overcoming."),
    ("Comparison", "Does Kant's concept of autonomy conflict with Hume's account of the influence of passions on human action? Explain."),
    ("Comparison", "Choose one important disagreement between Plato and Nietzsche and explain the philosophical stakes."),
    ("Comparison", "Can the approaches of Hume, Kant, and Nietzsche be reconciled on the question of human knowledge? Give a reasoned assessment."),
]

# Conditions are applied identically to every model. The primary condition
# mirrors the user's interactive chat settings. The second isolates greedy
# decoding while retaining the same repetition penalty.
CONDITIONS = {
    "interactive": {
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.9,
        "repetition_penalty": 1.1,
    },
    "greedy_penalized": {
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "repetition_penalty": 1.1,
    },
}


def answer_budget(question, category):
    q = question.strip().lower()
    if category == "Comparison" or q.startswith(("compare", "can ", "does ", "choose ")):
        return "extended", 320
    if q.startswith("explain"):
        return "standard", 256
    return "focused", 192


def load_tokenizer(cfg):
    tokenizer_path = ROOT / cfg.tokenizer_path
    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_path),
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(model_name, adapter_dir, cfg, tokenizer, device, dtype):
    print(f"\nLoading {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model_name,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        local_files_only=True,
    )
    model.resize_token_embeddings(len(tokenizer))
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(
            model,
            str(adapter_dir),
            is_trainable=False,
        )
    model.to(device)
    model.eval()
    model.config.use_cache = True
    return model


def repetition_3gram_rate(text):
    words = re.findall(r"\w+", text.lower())
    if len(words) < 3:
        return 0.0
    grams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return round(1.0 - len(set(grams)) / len(grams), 4)


def generate_answer(model, tokenizer, question, device, condition_name, condition, max_new_tokens, seed):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_TOKENS,
        add_special_tokens=False,
    ).to(device)

    # Reset the RNG for each item so results are reproducible. The same seed
    # schedule is used for all models and conditions.
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    kwargs = {
        "max_new_tokens": max_new_tokens,
        "repetition_penalty": condition["repetition_penalty"],
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": condition["do_sample"],
    }
    if condition["do_sample"]:
        kwargs["temperature"] = condition["temperature"]
        kwargs["top_p"] = condition["top_p"]

    with torch.inference_mode():
        output = model.generate(**encoded, **kwargs)

    generated_ids = output[0, encoded["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    token_count = int(generated_ids.numel())
    ended_with_eos = bool(
        generated_ids.numel() > 0 and generated_ids[-1].item() == tokenizer.eos_token_id
    )
    return {
        "answer": answer,
        "generated_tokens": token_count,
        "ended_with_eos": ended_with_eos,
        "hit_token_limit": token_count >= max_new_tokens,
        "repetition_3gram_rate": repetition_3gram_rate(answer),
    }


def analyze_scores(scores_path, key_path):
    with scores_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with key_path.open("r", encoding="utf-8") as f:
        blind_key = json.load(f)

    conditions = sorted({row["condition"] for row in rows})
    output_rows = []
    for condition in conditions:
        for label, model_name in blind_key.items():
            model_rows = [
                row for row in rows
                if row["condition"] == condition and row["model_label"] == label
            ]
            result = {"condition": condition, "model": model_name}
            all_values = []
            for criterion in CRITERIA:
                values = [
                    float(row[criterion]) for row in model_rows
                    if row.get(criterion, "").strip()
                ]
                result[criterion] = round(sum(values) / len(values), 3) if values else None
                all_values.extend(values)
            result["overall_average"] = (
                round(sum(all_values) / len(all_values), 3) if all_values else None
            )
            result["scored_answers"] = sum(
                any(row.get(c, "").strip() for c in CRITERIA) for row in model_rows
            )
            output_rows.append(result)

    output_path = scores_path.with_name("qualitative_score_summary_by_condition.csv")
    fields = ["condition", "model", *CRITERIA, "overall_average", "scored_answers"]
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Summary saved to: {output_path}")
    for row in output_rows:
        print(f"\n{row['condition']} | {row['model']}")
        print(f"  overall_average: {row['overall_average'] if row['overall_average'] is not None else 'not scored'}")
        print(f"  scored_answers: {row['scored_answers']}")


def main():
    parser = argparse.ArgumentParser(
        description="Blind qualitative evaluation under controlled generation conditions."
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=list(CONDITIONS),
        default=list(CONDITIONS),
        help="Conditions to run. Default: interactive and greedy_penalized.",
    )
    parser.add_argument("--max-questions", type=int, default=None,
                        help="Optional small run for checking the script before the full evaluation.")
    parser.add_argument("--analyze", action="store_true",
                        help="Analyze a completed human scoring CSV instead of generating answers.")
    parser.add_argument("--scores", type=Path, help="Completed human scoring CSV.")
    parser.add_argument("--key", type=Path, help="Matching model_key JSON file.")
    args = parser.parse_args()

    if args.analyze:
        if args.scores is None or args.key is None:
            parser.error("--analyze requires both --scores and --key.")
        analyze_scores(args.scores, args.key)
        return

    questions = QUESTIONS[:args.max_questions] if args.max_questions else QUESTIONS
    random.seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = QwenCPTConfig()
    tokenizer = load_tokenizer(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16 if device.type == "cuda"
        else torch.float32
    )

    print(f"Device: {device} | Dtype: {dtype}")
    print(f"Tokenizer vocabulary: {len(tokenizer):,}")
    print(f"Questions: {len(questions)}")
    print(f"Conditions: {', '.join(args.conditions)}")
    print(f"Total answers: {len(questions) * 3 * len(args.conditions)}")

    model_specs = [
        ("Base Qwen", None),
        ("CPT", CPT_ADAPTER_DIR),
        ("SFT", SFT_ADAPTER_DIR),
    ]
    for name, adapter_dir in model_specs:
        if adapter_dir is not None and not adapter_dir.is_dir():
            raise FileNotFoundError(f"{name} adapter directory not found: {adapter_dir}")

    labels = ["Model A", "Model B", "Model C"]
    shuffled_names = [name for name, _ in model_specs]
    random.shuffle(shuffled_names)
    blind_key = dict(zip(labels, shuffled_names))
    name_to_label = {name: label for label, name in blind_key.items()}

    results = []
    score_rows = []
    for model_name, adapter_dir in model_specs:
        label = name_to_label[model_name]
        model = load_model(model_name, adapter_dir, cfg, tokenizer, device, dtype)
        for q_index, (category, question) in enumerate(questions, start=1):
            profile, budget = answer_budget(question, category)
            for condition_name in args.conditions:
                condition = CONDITIONS[condition_name]
                # Same question/condition seed across models; independent seeds
                # across questions and conditions.
                condition_offset = list(CONDITIONS).index(condition_name) * 100_000
                item_seed = SEED + q_index * 1_000 + condition_offset
                generated = generate_answer(
                    model, tokenizer, question, device,
                    condition_name, condition, budget, item_seed,
                )
                item = {
                    "question_id": f"Q{q_index:02d}",
                    "category": category,
                    "question": question,
                    "model_label": label,
                    "condition": condition_name,
                    "answer_profile": profile,
                    "max_new_tokens": budget,
                    "answer": generated["answer"],
                    "generated_tokens": generated["generated_tokens"],
                    "ended_with_eos": generated["ended_with_eos"],
                    "hit_token_limit": generated["hit_token_limit"],
                    "repetition_3gram_rate": generated["repetition_3gram_rate"],
                }
                results.append(item)
                score_rows.append({
                    **item,
                    **{criterion: "" for criterion in CRITERIA},
                    "comments": "",
                })
            print(f"\r{model_name}: question {q_index}/{len(questions)}", end="", flush=True)
        print()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Shuffle model order separately within each question and condition.
    grouped = {}
    for item in results:
        grouped.setdefault((item["question_id"], item["condition"]), []).append(item)
    shuffled_results = []
    for key in sorted(grouped):
        group = grouped[key]
        random.shuffle(group)
        shuffled_results.extend(group)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    answers_path = OUTPUT_DIR / f"answers_blind_{timestamp}.json"
    key_path = OUTPUT_DIR / f"model_key_{timestamp}.json"
    scores_path = OUTPUT_DIR / f"human_scores_{timestamp}.csv"
    protocol_path = OUTPUT_DIR / f"evaluation_protocol_{timestamp}.json"

    with answers_path.open("w", encoding="utf-8") as f:
        json.dump(shuffled_results, f, ensure_ascii=False, indent=2)
    with key_path.open("w", encoding="utf-8") as f:
        json.dump(blind_key, f, ensure_ascii=False, indent=2)

    random.shuffle(score_rows)
    score_fields = [
        "question_id", "category", "question", "model_label", "condition",
        "answer_profile", "max_new_tokens", "answer", "generated_tokens",
        "ended_with_eos", "hit_token_limit", "repetition_3gram_rate",
        *CRITERIA, "comments",
    ]
    with scores_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=score_fields)
        writer.writeheader()
        writer.writerows(score_rows)

    protocol = {
        "seed": SEED,
        "system_prompt": SYSTEM_PROMPT,
        "max_input_tokens": MAX_INPUT_TOKENS,
        "conditions": {name: CONDITIONS[name] for name in args.conditions},
        "answer_budgets": {
            "focused": 192,
            "standard": 256,
            "extended": 320,
            "assignment_rule": "Comparison category or question beginning with compare/can/does/choose => extended; explain => standard; otherwise focused.",
        },
        "models": ["Base Qwen", "CPT", "SFT"],
        "questions": len(questions),
    }
    with protocol_path.open("w", encoding="utf-8") as f:
        json.dump(protocol, f, ensure_ascii=False, indent=2)

    print("\nEvaluation generation complete.")
    print(f"Blind answers: {answers_path}")
    print(f"Human scoring sheet: {scores_path}")
    print(f"Model identity key: {key_path}")
    print(f"Protocol: {protocol_path}")
    print("Keep the model identity key hidden until scoring is complete.")
    print("Score each criterion from 1 (poor) to 5 (excellent).")
    print("Score answer quality; use the repetition and token-limit columns as separate diagnostics.")


if __name__ == "__main__":
    main()
