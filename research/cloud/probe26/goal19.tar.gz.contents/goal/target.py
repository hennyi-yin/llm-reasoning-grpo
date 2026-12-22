"""Deterministic, question-only supervision. Existing prompt and solution are unchanged."""
import re

def goal_line(question):
    q = question.strip()
    if not q:
        raise ValueError("Empty question")
    # Keep the last interrogative sentence verbatim, including its conditions.
    end = q.rfind("?")
    if end >= 0:
        q = q[:end+1]
    parts = re.split(r'(?<!\bsq\.)(?<!\.[A-Z]\.)(?<!\bMr\.)(?<!\bDr\.)(?<!\bMs\.)(?<!\bMrs\.)(?<=[.!?])\s+', q)
    return 'The question asks "' + parts[-1].strip() + '"\n'
