import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    SERPAPI_API_KEY: str = os.getenv("SERPAPI_API_KEY")
    # Add this line
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY")

settings = Settings()

# Update the check to look for both keys
if settings.SERPAPI_API_KEY is None:
    raise ValueError("SERPAPI_API_KEY not found in .env file.")
if settings.GOOGLE_API_KEY is None:
    raise ValueError("GOOGLE_API_KEY not found in .env file.")