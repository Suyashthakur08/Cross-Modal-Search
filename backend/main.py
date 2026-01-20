# backend/main.py

from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import requests
from PIL import Image
from io import BytesIO

from .services import search_the_web, search_for_images 
from .models import (
    embedding_model, 
    generative_model, 
    refinement_model, 
    image_embedding_model,
    audio_transcription_model,
    image_captioning_model,
    verification_model
)
from .vector_store import vector_store
from .verification_service import verify_answer

CACHE_THRESHOLD = 0.6 
CONTEXT_SIZE = 5
NUM_IMAGES = 6

class UserRequest(BaseModel): query: str
app = FastAPI(title="Cross-Modal Intelligence API", version="0.1.0")

@app.get("/")
def read_root(): return {"status": "API is running"}

@app.post("/api/audio_query")
async def audio_query(audio_file: UploadFile = File(...)):
    print(f"\n--- New Audio Query Received: {audio_file.filename} ---")
    audio_bytes = await audio_file.read()
    transcribed_text = audio_transcription_model.transcribe(audio_bytes)
    if not transcribed_text:
        return {"error": "Could not transcribe the audio."}
    print(f"--- Passing transcribed text ('{transcribed_text}') to intelligent query pipeline ---")
    text_request = UserRequest(query=transcribed_text)
    return intelligent_query(text_request)

@app.post("/api/image_query")
async def image_query(image_file: UploadFile = File(...)):
    print(f"\n--- New Image Query Received: {image_file.filename} ---")
    image_bytes = await image_file.read()
    try:
        query_image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        return {"error": f"Could not process image file: {e}"}
    caption = image_captioning_model.generate_caption(query_image)
    if not caption:
        return {"error": "Could not generate a caption for the image."}
    print(f"--- Passing generated caption ('{caption}') to intelligent query pipeline ---")
    text_request = UserRequest(query=caption)
    response_data = intelligent_query(text_request)
    response_data["generated_caption"] = caption
    return response_data

@app.post("/api/intelligent_query")
def intelligent_query(request: UserRequest):
    print(f"\n--- New Intelligent Query: '{request.query}' ---")
    refined_query = refinement_model.refine_query(request.query)
    print(f"Refined query: '{refined_query}'")
    
    text_query_embedding = embedding_model.encode([refined_query], task="RETRIEVAL_QUERY")[0]
    source_snippets, text_source = [], "web"
    cached_text, distances = vector_store.search(query_embedding=text_query_embedding, k=CONTEXT_SIZE, modality="text")
    if cached_text and distances.size > 0 and distances[0] < CACHE_THRESHOLD:
        print("Text search: Cache hit!")
        text_source = "cache"
        source_snippets = cached_text
    else:
        print("Text search: Cache miss.")
        live_results = search_the_web(refined_query)
        snippets = [r.get('snippet', '') for r in live_results if r.get('snippet')]
        if snippets:
            embeddings = embedding_model.encode(snippets, task="RETRIEVAL_DOCUMENT")
            vector_store.add(embeddings, snippets, modality="text")
            source_snippets = snippets[:CONTEXT_SIZE]
    synthesized_answer = generative_model.synthesize_answer(query=request.query, context_snippets=source_snippets) if source_snippets else "Sorry, I couldn't find any relevant text information."

    print("\n--- Starting Image Pipeline ---")
    text_for_image_embedding = image_embedding_model.model.get_text_features(
        **image_embedding_model.processor(text=[refined_query], return_tensors="pt", padding=True, truncation=True).to(image_embedding_model.device)
    ).cpu().tolist()[0]
    cached_images, img_distances = vector_store.search(query_embedding=text_for_image_embedding, k=NUM_IMAGES, modality="image")
    image_urls, image_source = [], "web"
    if cached_images and img_distances.size > 0 and img_distances[0] < (CACHE_THRESHOLD + 0.1):
        print("Image cache hit!")
        image_source = "cache"
        image_urls = cached_images
    else:
        print("Image cache miss.")
        live_image_results = search_for_images(refined_query, num_images=NUM_IMAGES)
        urls_to_process = [img.get("original") for img in live_image_results if img.get("original")]
        if urls_to_process:
            images_to_embed, valid_urls = [], []
            for url in urls_to_process:
                try:
                    response = requests.get(url, stream=True, timeout=5); response.raise_for_status()
                    img = Image.open(BytesIO(response.content)).convert("RGB")
                    images_to_embed.append(img); valid_urls.append(url)
                except Exception: pass
            if images_to_embed:
                # --- THIS IS THE CRITICAL FIX ---
                image_embeddings = image_embedding_model.encode(images_to_embed)
                vector_store.add(image_embeddings, valid_urls, modality="image")
                image_urls = valid_urls
    
    verified_claims = verify_answer(synthesized_answer, source_snippets)
    
    return {
        "query": request.query,
        "text_source": text_source,
        "image_source": image_source,
        "answer": synthesized_answer,
        "verified_claims": verified_claims,
        "sources": source_snippets,
        "images": image_urls,
    }