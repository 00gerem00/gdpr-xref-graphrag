"""Generate the answers of the final configuration: Gemma 4 E4B, reasoning on, V-rr15 and
G-rr15 (15 chunks, outputs/retrieval_final), with the final context prompt.

generate.py unchanged; only the prompt with provisions, the number of chunks (15) and the
limit of new tokens (4,096) differ. The closed-book prompt is that of generate.py.

The prompt keeps the first prompt's rule against own knowledge; adds the instructions to
go through every provision and to apply together the provisions that refer to each other;
replaces the invitation to say that the provisions are not sufficient with an instruction
to reach a conclusion on every point they settle; and moves the points left uncovered to
the field SUFFICIENT, outside the answer.
"""

import generate

generate.K = 15
generate.MAX_NEW_TOKENS = 4096
generate.PROMPT_CONTEXT = """You answer questions on the EU General Data Protection Regulation (GDPR).
Each question describes a situation. Apply the provisions given below to the facts
of that situation and answer exactly what is asked.

Rules:
- Use only the provisions given below; do not rely on anything else you know about the GDPR.
- Before answering, go through every provision given below: decide whether it applies
  to the facts, and set aside those that do not.
- When a provision given refers to another provision given, read them together and
  apply them together.
- Reach a conclusion on every point the provisions given allow you to settle.
- State the conclusion and the conditions on which it depends, and nothing else:
  no background, no general explanations, no advice beyond the question.
- List only the provisions you actually applied, by their label in square brackets,
  not every provision given.

Provisions:
{provisions}

Question: {question}

Reply in exactly this format:
ANSWER: <the answer, at most six sentences>
PROVISIONS USED: <the labels in square brackets of the provisions you applied, separated by semicolons; "none" if none>
OTHER PROVISIONS: <any provision of the GDPR not given above that you relied on, cited by article number with paragraph and point in brackets, separated by semicolons; "none" if none>
SUFFICIENT: <yes, partly or no: whether the provisions given were enough to settle every point asked; if partly or no, name in a few words the point they do not cover>
SOURCE: <"provisions only" or "provisions and own knowledge">"""

if __name__ == "__main__":
    generate.main()
