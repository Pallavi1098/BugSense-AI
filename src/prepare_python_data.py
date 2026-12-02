
import ast
import io
import tokenize
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "pytracebugs"

FEATURES = [
    "loc",
    "v(g)",
    "branchCount",
    "lOCode",
    "lOComment",
    "lOBlank",
]


def extract_metrics(code):
    """Extract basic structural metrics from a Python code sample."""

    lines = code.splitlines()

    loc = len(lines)
    blank_lines = sum(not line.strip() for line in lines)

    comment_lines = set()

    try:
        tokens = tokenize.generate_tokens(io.StringIO(code).readline)

        for token in tokens:
            if token.type == tokenize.COMMENT:
                comment_lines.add(token.start[0])

    except (tokenize.TokenError, IndentationError):
        pass

    code_lines = sum(
        1 for line in lines
        if line.strip()
        and not line.lstrip().startswith("#")
    )

    branch_count = 0

    try:
        tree = ast.parse(code)

        for node in ast.walk(tree):
            if isinstance(
                node,
                (
                    ast.If,
                    ast.For,
                    ast.AsyncFor,
                    ast.While,
                    ast.ExceptHandler,
                    ast.IfExp,
                ),
            ):
                branch_count += 1

            elif isinstance(node, ast.BoolOp):
                branch_count += max(0, len(node.values) - 1)

    except SyntaxError:
        # Keep basic line metrics even when code cannot be parsed.
        branch_count = 0

    return {
        "loc": loc,
        "v(g)": branch_count + 1,
        "branchCount": branch_count,
        "lOCode": code_lines,
        "lOComment": len(comment_lines),
        "lOBlank": blank_lines,
    }


def prepare_split(filename, split_name):
    """Convert each before/after pair into labelled feature rows."""

    file_path = DATA_DIR / filename

    print(f"\nReading {filename}...")

    data = pd.read_csv(
        file_path,
        usecols=["before_merge", "after_merge", "url"],
        keep_default_na=False,
    )

    records = []
    skipped = 0

    for _, row in data.iterrows():
        before_code = str(row["before_merge"])
        after_code = str(row["after_merge"])

        if not before_code.strip() or not after_code.strip():
            skipped += 1
            continue

        if before_code.strip() == after_code.strip():
            skipped += 1
            continue

        # Pre-fix code: class 1.
        before_metrics = extract_metrics(before_code)
        before_metrics["label"] = 1
        before_metrics["pair_url"] = row["url"]
        records.append(before_metrics)

        # Corresponding post-fix code: class 0.
        after_metrics = extract_metrics(after_code)
        after_metrics["label"] = 0
        after_metrics["pair_url"] = row["url"]
        records.append(after_metrics)

    result = pd.DataFrame(records)

    output_path = DATA_DIR / f"processed_{split_name}.csv"
    result.to_csv(output_path, index=False)

    print(f"Original pairs: {len(data)}")
    print(f"Prepared code samples: {len(result)}")
    print(f"Skipped pairs: {skipped}")
    print(f"Label counts:\n{result['label'].value_counts().sort_index()}")
    print(f"Saved: {output_path}")

    return result


def main():
    splits = [
        ("bugfixes_train.csv", "train"),
        ("bugfixes_valid.csv", "valid"),
        ("bugfixes_test.csv", "test"),
    ]

    for filename, split_name in splits:
        prepare_split(filename, split_name)

    print("\nPython dataset preparation completed.")


if __name__ == "__main__":
    main()
