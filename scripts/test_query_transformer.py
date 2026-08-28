from app.retrieval.query_transformer import QueryTransformer


def main():
    transformer = QueryTransformer()

    while True:
        query = input("\nQuery: ").strip()

        if query.lower() in {
            "exit",
            "quit"
        }:
            break

        result = transformer.transform(query)

        print("\nRewritten:")
        print(result.rewritten_query)

        print("\nSub-queries:")

        if result.sub_queries:
            for i, item in enumerate(
                result.sub_queries,
                start=1
            ):
                print(
                    f"{i}. {item}"
                )
        else:
            print("None")


if __name__ == "__main__":
    main()