
import ast
import io
import tokenize


def analyze_code(source_code):
    """
    Extract approximate software metrics from Python source code.
    """

    if not source_code or not source_code.strip():
        raise ValueError("Please enter Python code to analyze.")

    # Parse Python source code
    try:
        tree = ast.parse(source_code)
    except SyntaxError as error:
        raise ValueError(
            f"Invalid Python syntax: {error.msg} at line {error.lineno}"
        )

    lines = source_code.splitlines()

    # Count blank and comment lines
    blank_lines = 0
    comment_lines = set()

    try:
        tokens = tokenize.generate_tokens(
            io.StringIO(source_code).readline
        )

        for token in tokens:
            if token.type == tokenize.COMMENT:
                comment_lines.add(token.start[0])

    except tokenize.TokenError:
        pass

    code_lines = 0

    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()

        if not stripped:
            blank_lines += 1
        elif stripped.startswith("#"):
            continue
        else:
            code_lines += 1

    # Approximate branch and complexity metrics
    branch_count = 0

    decision_nodes = (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.ExceptHandler,
        ast.IfExp
    )

    for node in ast.walk(tree):

        if isinstance(node, decision_nodes):
            branch_count += 1

        # Additional conditions in Boolean expressions
        elif isinstance(node, ast.BoolOp):
            branch_count += len(node.values) - 1

    # Cyclomatic complexity estimate
    vg = branch_count + 1

    metrics = {
        "loc": len(lines),
        "v(g)": vg,
        "branchCount": branch_count,
        "lOCode": code_lines,
        "lOComment": len(comment_lines),
        "lOBlank": blank_lines
    }

    return metrics
