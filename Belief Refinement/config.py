"""
Configuration for the recon and scanning system
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Config:
    """Application configuration"""
    
    # OpenAI API Configuration
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4")  # or gpt-4-turbo, gpt-3.5-turbo
    OPENAI_TEMPERATURE = float(os.getenv("OPENAI_TEMPERATURE", "0.7"))
    
    # LLM Settings
    MAX_TOKENS = int(os.getenv("MAX_TOKENS", "2000"))
    
    # Execution Settings
    MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "10"))
    TOOL_TIMEOUT = int(os.getenv("TOOL_TIMEOUT", "300"))  # seconds

    # Policy Settings
    # Options: "sequential" | "llm_driven" | "belief_driven"
    POLICY = os.getenv("POLICY", "sequential")
    
    # Debug Settings
    DEBUG = os.getenv("DEBUG", "False").lower() == "true"
    VERBOSE = os.getenv("VERBOSE", "True").lower() == "true"
    
    @classmethod
    def validate(cls):
        """Validate that required configuration is present"""
        if not cls.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY not found! Please set it in your .env file or environment."
            )
        
        print("âœ“ Configuration validated")
        if cls.VERBOSE:
            print(f"  Model: {cls.OPENAI_MODEL}")
            print(f"  Temperature: {cls.OPENAI_TEMPERATURE}")