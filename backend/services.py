# backend/services.py

from serpapi import GoogleSearch
from .config import settings

def search_the_web(query: str):
    """
    Performs a web search using the SerpAPI.
    """
    print(f"Performing web search for: '{query}'")
    
    params = {
        "engine": "google",
        "q": query,
        "api_key": settings.SERPAPI_API_KEY,
    }

    try:
        search = GoogleSearch(params)
        results = search.get_dict()
        organic_results = results.get("organic_results", [])
        print(f"Found {len(organic_results)} results.")
        return organic_results

    except Exception as e:
        print(f"An error occurred with SerpAPI: {e}")
        return []
def search_for_images(query: str, num_images: int = 6):
    """
    Performs an image search using SerpAPI.
    
    Args:
        query (str): The search query.
        num_images (int): The number of images to return.
        
    Returns:
        list: A list of image result dictionaries.
    """
    print(f"Performing image search for: '{query}'")
    
    params = {
        "engine": "google_images",
        "q": query,
        "api_key": settings.SERPAPI_API_KEY,
    }

    try:
        search = GoogleSearch(params)
        results = search.get_dict()
        # We are interested in the 'images_results'
        image_results = results.get("images_results", [])
        
        print(f"Found {len(image_results)} image results.")
        # Return only the number of images we need
        return image_results[:num_images]

    except Exception as e:
        print(f"An error occurred with SerpAPI image search: {e}")
        return []