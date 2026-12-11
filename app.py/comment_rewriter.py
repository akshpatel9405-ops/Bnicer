import re


RULES = [
    (
        r"\byou\s+don't\s+know\s+what\s+you're\s+doing\b",
        "I have concerns about how this was handled",
        "personal_attack_to_concern",
    ),
    (
        r"\byou\s+never\s+listen\s+to\s+me\b",
        "I feel like I'm not being heard",
        "feeling_unheard",
    ),
    (
        r"\byou\s+are\s+so\s+stupid\b|\byou're\s+so\s+stupid\b",
        "I strongly disagree with your approach",
        "insult_to_disagreement",
    ),
    (
        r"\byou\s+are\s+stupid\b|\byou're\s+stupid\b",
        "I disagree with your approach",
        "insult_to_disagreement",
    ),
    (
        r"\byou\s+are\s+useless\b|\byou're\s+useless\b",
        "I don't find this helpful",
        "insult_to_feedback",
    ),
    (
        r"\byou\s+are\s+an?\s+idiot\b|\byou're\s+an?\s+idiot\b",
        "I disagree with what you said",
        "insult_to_disagreement",
    ),
    (
        r"\bshut\s+up\b",
        "Please let me finish",
        "hostile_command_to_request",
    ),
    (
        r"\bgo\s+away\b",
        "Please give me some space",
        "hostile_command_to_boundary",
    ),
    (
        r"\bthis\s+is\s+pathetic\b",
        "I'm disappointed with this",
        "insult_to_feedback",
    ),
    (
        r"\bi\s+hate\s+you\b",
        "I'm very upset with you",
        "hostility_to_feeling",
    ),
    (
        r"\byou\s+are\s+the\s+worst\b|\byou're\s+the\s+worst\b",
        "I'm very unhappy with how this went",
        "insult_to_feedback",
    ),
]


def rewrite_comment(comment):
    if comment is None:
        return "", []

    original = str(comment)
    rewritten = original
    rules_used = []

    for pattern, replacement, rule_name in RULES:
        rewritten, count = re.subn(
            pattern,
            replacement,
            rewritten,
            flags=re.IGNORECASE,
        )

        if count > 0:
            rules_used.append(rule_name)

    rewritten = re.sub(r"\s{2,}", " ", rewritten).strip()
    rewritten = re.sub(r"\s+([,.!?])", r"\1", rewritten)

    return rewritten, rules_used