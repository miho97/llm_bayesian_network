import os
from openai import OpenAI
from dotenv import load_dotenv

def connect():
    load_dotenv()
    client = OpenAI(
    api_key=os.getenv("AZURE_OPENAI_KEY"),
    base_url=f"{os.getenv('AZURE_OPENAI_ENDPOINT')}/openai/v1/",
    default_query={"api-version": os.getenv("AZURE_OPENAI_API_VERSION")},
    )
    print("Client initialized.")

    return client