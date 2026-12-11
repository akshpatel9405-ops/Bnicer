from comment_rewriter import rewrite_comment

examples = [
    "You never listen to me.",
    "You are stupid.",
    "I disagree with your idea.",
]

for comment in examples:
    rewritten, rules_used = rewrite_comment(comment)

    print("Original :", comment)
    print("Rewritten:", rewritten)
    print("Rules    :", rules_used)
    print("-" * 40)