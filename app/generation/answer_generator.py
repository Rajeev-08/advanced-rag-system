import re

from groq import Groq

from app.config import GROQ_API_KEY, GROQ_MODEL
from app.models import AnswerResult
from app.generation.citation_builder import build_context


class AnswerGenerator:
    def __init__(self):
        self.client = Groq(
            api_key=GROQ_API_KEY
        )

    def generate(
        self,
        question,
        results,
        context_grade,
    ) -> AnswerResult:

        # -----------------------------------------
        # Abstain when evidence is insufficient
        # -----------------------------------------

        if not context_grade.sufficient:
            return AnswerResult(
                answer=(
                    "I don't have enough evidence in the "
                    "provided documents to answer that reliably."
                ),
                sources=[],
                abstained=True,
            )

        # -----------------------------------------
        # Build grounded context
        # -----------------------------------------

        context = build_context(results)

        prompt = f"""
You are a grounded question-answering assistant.

Answer the user's question using ONLY the evidence
provided below.

Rules:

1. Do not use outside knowledge.

2. Every factual claim must be supported by the
   supplied evidence.

3. Cite supporting evidence using ONLY ASCII
   square-bracket citations:

   [1]
   [2]
   [3]

4. Do NOT use Unicode citation brackets such as:

   【1】
   【2】

5. Cite only evidence that actually supports the claim.

6. Do not invent sources, policies, numbers, names,
   dates, or procedures.

7. Preserve important numbers, limits, dates, and
   terminology exactly when relevant.

8. If only part of the question is supported, answer
   the supported portion and clearly say which part
   is unsupported.

9. Keep the answer concise and direct.

User question:

{question}

Evidence:

{context}
"""

        # -----------------------------------------
        # Generate answer
        # -----------------------------------------

        response = (
            self.client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You answer questions strictly from "
                            "the supplied evidence and provide "
                            "grounded citations."
                        ),
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                temperature=0,
            )
        )

        answer = (
            response
            .choices[0]
            .message
            .content
            .strip()
        )

        # -----------------------------------------
        # Normalize citation brackets
        #
        # Some models occasionally return:
        # 【1】
        #
        # instead of:
        # [1]
        #
        # Normalize before extracting citations.
        # -----------------------------------------

        answer = (
            answer
            .replace("【", "[")
            .replace("】", "]")
        )

        # -----------------------------------------
        # Extract cited evidence numbers
        # -----------------------------------------

        citation_numbers = {
            int(number)
            for number in re.findall(
                r"\[(\d+)\]",
                answer,
            )
        }

        # -----------------------------------------
        # Map citation numbers to source filenames
        # -----------------------------------------

        sources = []

        for citation_number in sorted(
            citation_numbers
        ):
            index = citation_number - 1

            if 0 <= index < len(results):
                source = results[index].source

                if source not in sources:
                    sources.append(source)

        # -----------------------------------------
        # Return final result
        # -----------------------------------------

        return AnswerResult(
            answer=answer,
            sources=sources,
            abstained=False,
        )