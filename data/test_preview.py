from src.code_review import review_code

sample_code = """
password = "admin12345"
result = eval("2 + 3")
"""

result = review_code(sample_code)

print("Quality Score:", result["score"])
print("Summary:", result["summary"])
print("Total Issues:", result["total_issues"])

for finding in result["findings"]:
    print("\nIssue:", finding["title"])
    print("Severity:", finding["severity"])
    print("Line:", finding["line"])
    print("Suggestion:", finding["suggestion"])