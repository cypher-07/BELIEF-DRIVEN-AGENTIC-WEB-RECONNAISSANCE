"""
Configuration for the recon and scanning system
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application configuration"""

    # OpenAI API Configuration
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
    OPENAI_TEMPERATURE = float(os.getenv("OPENAI_TEMPERATURE", "0.7"))

    # Ollama (local) Configuration
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "ministral-3:3b")
    OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.3"))

    # LLM Settings
    MAX_TOKENS = int(os.getenv("MAX_TOKENS", "2000"))

    # Execution Settings
    MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "10"))
    TOOL_TIMEOUT = int(os.getenv("TOOL_TIMEOUT", "300"))  # seconds

    # Debug Settings
    DEBUG = os.getenv("DEBUG", "False").lower() == "true"
    VERBOSE = os.getenv("VERBOSE", "True").lower() == "true"

    # Agent to backend routing
    # Agents listed here use Ollama; all others fall back to OpenAI.
    LOCAL_AGENTS  = {"parser"}
    OPENAI_AGENTS = {"planner", "evaluator", "reporter", "tool_executor"}

    @classmethod
    def validate(cls):
        if not cls.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY not found. Please set it in your .env file or environment."
            )
        print("✓ Configuration validated")
        if cls.VERBOSE:
            print(f"  OpenAI model : {cls.OPENAI_MODEL}")
            print(f"  Ollama model : {cls.OLLAMA_MODEL} @ {cls.OLLAMA_BASE_URL}")
            print(f"  Local agents : {', '.join(sorted(cls.LOCAL_AGENTS))}")
            print(f"  OpenAI agents: {', '.join(sorted(cls.OPENAI_AGENTS))}")
            print(f"  Dorking      : DuckDuckGo (pip install ddgs)")

        if cls.LOCAL_AGENTS:
            cls._validate_ollama()

    @classmethod
    def _validate_ollama(cls):
        import urllib.request, json
        tags_url = f"{cls.OLLAMA_BASE_URL}/api/tags"
        try:
            with urllib.request.urlopen(tags_url, timeout=3) as resp:
                data = json.loads(resp.read())
        except Exception as e:
            print(f"\n  Ollama unreachable at {cls.OLLAMA_BASE_URL}: {e}")
            print("   Start with: ollama serve")
            print("   Local agents will fall back to OpenAI.\n")
            return

        available = [m["name"] for m in data.get("models", [])]
        model_pulled = any(
            m == cls.OLLAMA_MODEL or m.startswith(cls.OLLAMA_MODEL + ":")
            for m in available
        )
        if not model_pulled:
            print(f"\n  Ollama model '{cls.OLLAMA_MODEL}' not pulled.")
            print(f"   Available: {', '.join(available) or 'none'}")
            print(f"   Run: ollama pull {cls.OLLAMA_MODEL}\n")
        else:
            print(f"✓ Ollama model '{cls.OLLAMA_MODEL}' is ready")