import json

from groq import Groq

from app.config import (
    GROQ_API_KEY,
    GROQ_MODEL,
)
from app.models import QueryTransformation


class QueryTransformer:
    def __init__(self):
        self.client = Groq(
            api_key=GROQ_API_KEY
        )

    def transform(
        self,
        query: str,
        conversation_history: list | None = None
    ) -> QueryTransformation:

        history_text = ""

        if conversation_history:
            history_text = (
                "\nConversation history:\n"
            )

            for turn in conversation_history[-3:]:
                history_text += (
                    f"User: {turn['question']}\n"
                    f"Assistant: {turn['answer']}\n"
                )

        prompt = f"""
You are a query transformation component
inside a Retrieval-Augmented Generation system.

Your job is to improve the user's question
for document retrieval.

Tasks:

1. Rewrite the user's question into a clear,
standalone retrieval query.

2. If the question contains multiple distinct
information needs, decompose it into complete,
standalone retrieval questions.

3. Each sub-query must contain enough context
to be searched independently.

4. Avoid fragments such as:
"Starter tier limits"

Prefer:
"What are the API rate limits for the Starter tier?"

5. Preserve exact names, numbers, product names,
technical terminology, and constraints.

6. Use conversation history only when necessary
to resolve references such as:
"it", "those limits", "that policy", etc.

7. Do NOT answer the user's question.

Return JSON in exactly this structure:

{{
    "rewritten_query": "string",
    "sub_queries": []
}}

If decomposition is unnecessary,
return an empty sub_queries list.

{history_text}

User question:
{query}
"""

        response = self.client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Return only valid JSON."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=0,
            response_format={
                "type": "json_object"
            },
        )

        text = (
            response
            .choices[0]
            .message
            .content
        )

        data = json.loads(text)

        return QueryTransformation(
            rewritten_query=data[
                "rewritten_query"
            ],
            sub_queries=data.get(
                "sub_queries",
                []
            ),
        )