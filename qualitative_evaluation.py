import argparse
import csv
import gc
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from my_model.config import QwenCPTConfig


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

CPT_ADAPTER_DIR = ROOT / "checkpoints" / "qwen_philosophy_lora"
SFT_ADAPTER_DIR = ROOT / "checkpoints" / "qwen_philosophy_sft_lora"

OUTPUT_DIR = ROOT / "evaluation" / "qualitative_results"
MAX_INPUT_TOKENS = 512
MAX_NEW_TOKENS = 300
SEED = 42

SYSTEM_PROMPT = (
    "You are an assistant answering questions about philosophy. "
    "Give a clear, accurate, well-reasoned answer. Distinguish a "
    "philosopher's own position from later interpretations. Do not "
    "invent quotations or references."
)

CRITERIA = [
    "philosophical_accuracy",
    "relevance",
    "conceptual_depth",
    "logical_coherence",
    "philosophical_faithfulness",
]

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


def load_tokenizer(cfg):
    tokenizer_path = ROOT / cfg.tokenizer_path
    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_path),
        trust_remote_code=True,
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
    )

    # All three models use the same extended tokenizer vocabulary.
    model.resize_token_embeddings(len(tokenizer))

    if adapter_dir is not None:
        model = PeftModel.from_pretrained(
            model,
            str(adapter_dir),
            is_trainable=False,
        )

    model.to(device)
    model.eval()
    return model


def generate_answer(model, tokenizer, question, device):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    rendered_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    encoded = tokenizer(
        rendered_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_TOKENS,
        add_special_tokens=False,
    )

    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output[0, input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def analyze_scores(scores_path, key_path):
    with scores_path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    with key_path.open("r", encoding="utf-8") as file:
        blind_key = json.load(file)

    summary = {}
    for label, model_name in blind_key.items():
        model_rows = [row for row in rows if row["model_label"] == label]
        summary[model_name] = {}
        for criterion in CRITERIA:
            values = [
                float(row[criterion])
                for row in model_rows
                if row.get(criterion, "").strip()
            ]
            summary[model_name][criterion] = (
                round(sum(values) / len(values), 3) if values else None
            )

        all_scores = [
            float(row[criterion])
            for row in model_rows
            for criterion in CRITERIA
            if row.get(criterion, "").strip()
        ]
        summary[model_name]["overall_average"] = (
            round(sum(all_scores) / len(all_scores), 3) if all_scores else None
        )

    output_path = scores_path.with_name("qualitative_score_summary.csv")
    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        fieldnames = ["model", *CRITERIA, "overall_average"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for model_name, values in summary.items():
            writer.writerow({"model": model_name, **values})

    print(f"Summary saved to: {output_path}")
    for model_name, values in summary.items():
        print(f"\\n{model_name}")
        for criterion, value in values.items():
            print(f"  {criterion}: {value if value is not None else 'not scored'}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate blind qualitative answers or analyze completed human scores."
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Analyze a completed human scoring CSV instead of generating answers.",
    )
    parser.add_argument("--scores", type=Path, help="Completed human scoring CSV.")
    parser.add_argument("--key", type=Path, help="Matching model_key JSON file.")
    args = parser.parse_args()

    if args.analyze:
        if args.scores is None or args.key is None:
            parser.error("--analyze requires both --scores and --key.")
        analyze_scores(args.scores, args.key)
        return

    random.seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = QwenCPTConfig()
    tokenizer = load_tokenizer(cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    print(f"Device: {device}")
    print(f"Dtype: {dtype}")
    print(f"Tokenizer vocabulary: {len(tokenizer):,}")
    print(f"Questions: {len(QUESTIONS)}")
    print(f"Total answers to generate: {len(QUESTIONS) * 3}")

    model_specs = [
        ("Base Qwen", None),
        ("CPT", CPT_ADAPTER_DIR),
        ("SFT", SFT_ADAPTER_DIR),
    ]

    for name, adapter_dir in model_specs:
        if adapter_dir is not None and not adapter_dir.is_dir():
            raise FileNotFoundError(f"{name} adapter directory not found: {adapter_dir}")

    # Random anonymous labels. Keep model_key.json away from the evaluator
    # until scoring is complete.
    labels = ["Model A", "Model B", "Model C"]
    shuffled_names = [name for name, _ in model_specs]
    random.shuffle(shuffled_names)
    blind_key = dict(zip(labels, shuffled_names))
    name_to_label = {name: label for label, name in blind_key.items()}

    blind_results = []
    score_rows = []

    for model_name, adapter_dir in model_specs:
        label = name_to_label[model_name]
        model = load_model(
            model_name,
            adapter_dir,
            cfg,
            tokenizer,
            device,
            dtype,
        )

        for index, (category, question) in enumerate(QUESTIONS, start=1):
            print(
                f"\r{model_name}: question {index}/{len(QUESTIONS)}",
                end="",
                flush=True,
            )
            answer = generate_answer(model, tokenizer, question, device)

            blind_results.append({
                "question_id": f"Q{index:02d}",
                "category": category,
                "question": question,
                "model_label": label,
                "answer": answer,
            })

            score_rows.append({
                "question_id": f"Q{index:02d}",
                "category": category,
                "question": question,
                "model_label": label,
                "answer": answer,
                **{criterion: "" for criterion in CRITERIA},
                "comments": "",
            })

        print()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Shuffle answer order within each question to reduce order bias.
    grouped = {}
    for item in blind_results:
        grouped.setdefault(item["question_id"], []).append(item)

    shuffled_results = []
    for question_id in sorted(grouped):
        items = grouped[question_id]
        random.shuffle(items)
        shuffled_results.extend(items)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    answers_path = OUTPUT_DIR / f"answers_blind_{timestamp}.json"
    key_path = OUTPUT_DIR / f"model_key_{timestamp}.json"
    scores_path = OUTPUT_DIR / f"human_scores_{timestamp}.csv"

    with answers_path.open("w", encoding="utf-8") as file:
        json.dump(shuffled_results, file, ensure_ascii=False, indent=2)

    with key_path.open("w", encoding="utf-8") as file:
        json.dump(blind_key, file, ensure_ascii=False, indent=2)

    random.shuffle(score_rows)
    with scores_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "question_id",
                "category",
                "question",
                "model_label",
                "answer",
                *CRITERIA,
                "comments",
            ],
        )
        writer.writeheader()
        writer.writerows(score_rows)

    print("\nEvaluation generation complete.")
    print(f"Blind answers: {answers_path}")
    print(f"Human scoring sheet: {scores_path}")
    print(f"Model identity key: {key_path}")
    print("\nDo not open the model identity key until scoring is finished.")
    print("Score each criterion from 1 (poor) to 5 (excellent).")


if __name__ == "__main__":
    main()
