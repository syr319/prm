"""Prepare AdaptivePRM training records without model or GPU dependencies."""

import argparse
import json
import math
import tempfile
from pathlib import Path


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def probability(value, label):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{label} must be a probability in [0, 1]")
    return float(value)


def position(record):
    conversation = record["conv_idx"]
    index = record["step_index"]
    length = record["total_steps"]
    if type(conversation) not in (int, str):
        raise ValueError("conv_idx must identify a single conversation")
    if type(index) is not int or type(length) is not int or not 0 <= index < length:
        raise ValueError("step_index must be zero-based and below total_steps")
    return conversation, index, length


def refine_records(records, method):
    """Supply a separate KL target while retaining the original routing score."""
    if method not in {"adjacent", "mc"}:
        raise ValueError(f"Unknown RFPR method: {method}")
    scores = {}
    lengths = {}
    for record in records:
        conversation, index, length = position(record)
        if lengths.setdefault(conversation, length) != length:
            raise ValueError(f"Inconsistent total_steps in {conversation!r}")
        key = conversation, index
        if key in scores:
            raise ValueError(f"Duplicate step: {key!r}")
        scores[key] = probability(record["soft_score"], f"soft_score at {key!r}")

    refined = []
    for record in records:
        conversation, index, length = position(record)
        score = scores[conversation, index]
        if index == length - 1:
            target = score
        elif method == "adjacent":
            neighbor = conversation, index + 1
            if neighbor not in scores:
                raise ValueError(f"Missing successor {neighbor!r}")
            # With phi(r) = min(1, r), this is also defined at score == 0.
            target = min(score, scores[neighbor])
        else:
            ratio = record["progress_ratio"]
            if type(ratio) not in (int, float) or ratio < 0 or not math.isfinite(ratio):
                raise ValueError("progress_ratio must be finite and nonnegative")
            target = score * min(1, ratio)
        refined.append({**record, "kl_target": target})
    return refined


def first_error_records(problems):
    """Convert separately labeled training solutions to verified step labels."""
    for problem in problems:
        question = problem["problem"]
        steps = problem["steps"]
        first_error = problem["label"]
        if not isinstance(question, str) or not isinstance(steps, list) or not steps:
            raise ValueError("Every training solution needs a problem and nonempty steps")
        if type(first_error) is not int or not -1 <= first_error < len(steps):
            raise ValueError("label must be -1 or a zero-based first-error index")
        context = []
        for index, step in enumerate(steps):
            if not isinstance(step, str) or not step.strip():
                raise ValueError("Each step must be nonempty text")
            yield {
                "question": question,
                "context": "\n\n".join(context),
                "current_step": step,
                "hard_label": int(first_error == -1 or index < first_error),
            }
            if index == first_error:
                break
            context.append(step)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("adjacent", "mc"), required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose a separate output file for refined records.")
    try:
        data = json.loads(args.input.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not data:
            raise ValueError("Expected a nonempty JSON list of step records")
        write_json(args.output, refine_records(data, args.method))
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
