
import ast
import re


def review_code(source_code):
    """
    Reviews Python source code using static analysis rules.
    Returns potential issues, explanations and improvement suggestions.
    """

    findings = []

    def add_finding(severity, title, line, explanation, suggestion):
        findings.append({
            "severity": severity,
            "title": title,
            "line": line,
            "explanation": explanation,
            "suggestion": suggestion
        })

    if not source_code or not source_code.strip():
        return {
            "score": 0,
            "summary": "No code provided.",
            "findings": [],
            "total_issues": 0
        }

    # Check Python syntax
    try:
        tree = ast.parse(source_code)
    except SyntaxError as error:
        add_finding(
            "Critical",
            "Python Syntax Error",
            error.lineno or 1,
            error.msg,
            "Correct the syntax error before running the code."
        )

        return {
            "score": 0,
            "summary": "The submitted code contains a syntax error.",
            "findings": findings,
            "total_issues": len(findings)
        }

    lines = source_code.splitlines()

    # 1. Check for risky function calls
    risky_calls = {
        "eval": (
            "High",
            "Use of eval()",
            "eval() executes dynamically supplied expressions and can be dangerous.",
            "Avoid eval(). Use safer alternatives such as ast.literal_eval() when appropriate."
        ),
        "exec": (
            "High",
            "Use of exec()",
            "exec() dynamically executes Python code.",
            "Avoid executing untrusted or dynamically constructed code."
        ),
        "pickle.load": (
            "High",
            "Unsafe pickle loading",
            "Loading untrusted pickle files can execute malicious code.",
            "Only load trusted pickle files. Consider safer data formats."
        )
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                call_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                call_name = node.func.attr
                if isinstance(node.func.value, ast.Name):
                    call_name = node.func.value.id + "." + call_name
            else:
                call_name = ""

            if call_name in risky_calls:
                severity, title, explanation, suggestion = risky_calls[call_name]
                add_finding(
                    severity, title, node.lineno,
                    explanation, suggestion
                )

            # shell=True check
            if any(
                keyword.arg == "shell"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value is True
                for keyword in node.keywords
            ):
                add_finding(
                    "High",
                    "Command executed with shell=True",
                    node.lineno,
                    "Shell execution can introduce command-injection risks.",
                    "Avoid shell=True where possible. Pass commands as argument lists."
                )

            # TLS certificate verification disabled
            if any(
                keyword.arg == "verify"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value is False
                for keyword in node.keywords
            ):
                add_finding(
                    "High",
                    "SSL verification disabled",
                    node.lineno,
                    "Disabling certificate verification weakens HTTPS security.",
                    "Keep certificate verification enabled."
                )

    # 2. Detect possible hardcoded credentials
    secret_pattern = re.compile(
        r"(?i)(password|passwd|secret|api_key|apikey|access_token)"
        r"\s*=\s*['\"][^'\"]{4,}['\"]"
    )

    for line_number, line in enumerate(lines, start=1):
        if secret_pattern.search(line):
            add_finding(
                "High",
                "Possible hardcoded credential",
                line_number,
                "A password, secret or token may be stored directly in source code.",
                "Use environment variables or a secure secrets manager."
            )

    # 3. Analyze Python structures
    for node in ast.walk(tree):

        # Bare except
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            add_finding(
                "Medium",
                "Bare except clause",
                node.lineno,
                "A bare except catches almost every exception and can hide errors.",
                "Catch specific exception types instead."
            )

        # Mutable default arguments
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defaults = node.args.defaults + [
                default for default in node.args.kw_defaults
                if default is not None
            ]

            for default in defaults:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    add_finding(
                        "Medium",
                        "Mutable default argument",
                        node.lineno,
                        "Mutable default values can be shared between function calls.",
                        "Use None as the default and create the mutable object inside the function."
                    )
                    break

            # Long functions
            function_end = getattr(node, "end_lineno", node.lineno)
            function_length = function_end - node.lineno + 1

            if function_length > 50:
                add_finding(
                    "Medium",
                    "Long function",
                    node.lineno,
                    f"This function contains approximately {function_length} lines.",
                    "Consider dividing the function into smaller, focused functions."
                )

            # Too many parameters
            parameter_count = len(node.args.args) + len(node.args.kwonlyargs)

            if parameter_count > 5:
                add_finding(
                    "Low",
                    "Too many function parameters",
                    node.lineno,
                    f"This function has {parameter_count} parameters.",
                    "Consider grouping related parameters or simplifying the function."
                )

        # Deep nesting
        if isinstance(node, (ast.If, ast.For, ast.While, ast.With)):
            depth = 0
            parent_nodes = []

            # AST does not store parent references, so nesting is checked
            # separately below.

    # 4. Detect deeply nested blocks
    def check_nesting(body, depth=0):
        for node in body:
            if isinstance(node, (ast.If, ast.For, ast.While, ast.With, ast.Try)):
                current_depth = depth + 1

                if current_depth > 3:
                    add_finding(
                        "Medium",
                        "Deeply nested code",
                        node.lineno,
                        f"Code nesting depth reaches {current_depth} levels.",
                        "Use early returns or smaller functions to reduce nesting."
                    )

                for field in ("body", "orelse", "finalbody"):
                    child = getattr(node, field, None)
                    if isinstance(child, list):
                        check_nesting(child, current_depth)

                if isinstance(node, ast.Try):
                    for handler in node.handlers:
                        check_nesting(handler.body, current_depth)

    check_nesting(tree.body)

    # 5. Detect excessively long lines
    for line_number, line in enumerate(lines, start=1):
        if len(line) > 100:
            add_finding(
                "Low",
                "Long line",
                line_number,
                f"This line contains {len(line)} characters.",
                "Break the line into smaller, readable sections."
            )

    # Remove duplicate findings
    unique_findings = []
    seen = set()

    for finding in findings:
        key = (
            finding["title"],
            finding["line"]
        )

        if key not in seen:
            seen.add(key)
            unique_findings.append(finding)

    findings = unique_findings

    # Calculate an indicative quality score
    penalties = {
        "Critical": 25,
        "High": 15,
        "Medium": 8,
        "Low": 3
    }

    score = max(
        0,
        100 - sum(penalties[item["severity"]] for item in findings)
    )

    if not findings:
        summary = "No issues were detected by the configured review rules."
    else:
        summary = f"The review identified {len(findings)} potential issue(s)."

    return {
        "score": score,
        "summary": summary,
        "findings": findings,
        "total_issues": len(findings)
    }
