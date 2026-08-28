
def build_context(results):
    parts = []

    for index, result in enumerate(results, start=1):
        parts.append(
            f"""
[{index}]
Source: {result.source}
Chunk: {result.chunk_id}

{result.text}
"""
        )

    return "\n".join(parts)