from groq import Groq

from app.config import GROQ_API_KEY


def main():
    client = Groq(
        api_key=GROQ_API_KEY
    )

    models = client.models.list()

    print("\nAvailable Groq models:\n")

    for model in models.data:
        print(model.id)


if __name__ == "__main__":
    main()