import os
from dotenv import load_dotenv

load_dotenv()

VECTOR_DB_PATH = "./vectorstore"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

MODEL_NAME = "llama-3.3-70b-versatile"   # free Groq model
MODEL_NAME = "llama3-groq-70b-8192-tool-use-preview"   # free Groq model, optimised for tool use
MODEL_NAME = "meta-llama/llama-4-scout-17b-16e-instruct"   # free Groq model, latest Llama 4

MAX_TOKENS = 2000
TEMPERATURE = 0