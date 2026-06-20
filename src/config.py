import os
from dotenv import load_dotenv

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load environment variables from .env
dotenv_path = os.path.join(BASE_DIR, '.env')
if os.path.exists(dotenv_path):
    load_dotenv(dotenv_path)

# API Configurations
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Prompts Directory
PROMPTS_DIR = os.path.join(BASE_DIR, 'prompts')

def read_prompt(filename: str) -> str:
    """Helper function to read prompt files from the prompts folder."""
    path = os.path.join(PROMPTS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Prompt file not found at: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        return f.read().strip()

def get_pr1() -> str:
    return read_prompt("PR1 Criterios de Inclusao e Exclusao.txt")

def get_pr2() -> str:
    return read_prompt("PR2 Analise do corpus.txt")

def get_pr3() -> str:
    return read_prompt("PR3 Analise do corpus.txt")

def get_pr4() -> str:
    return read_prompt("PR4 Revisao.txt")

if __name__ == "__main__":
    # Quick debug
    print("Project BASE_DIR:", BASE_DIR)
    print("GEMINI_MODEL:", GEMINI_MODEL)
    print("Has GEMINI_API_KEY:", bool(GEMINI_API_KEY))
    try:
        print("PR1 Length:", len(get_pr1()))
        print("PR2 Length:", len(get_pr2()))
    except Exception as e:
        print("Error loading prompts:", e)
