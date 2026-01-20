# backend/models.py

import google.generativeai as genai
from .config import settings
import json
from transformers import CLIPModel, CLIPProcessor
from PIL import Image  # <-- ENSURE THIS IMPORT IS PRESENT
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import librosa
import torch
from io import BytesIO
from transformers import AutoModelForCTC, AutoProcessor # Use Auto classes for more flexibility
import soundfile as sf
from transformers import BlipProcessor, BlipForConditionalGeneration

# Configure Gemini API
try:
    genai.configure(api_key=settings.GOOGLE_API_KEY)
    print("✅ Google Gemini API configured successfully for AI models.")
except Exception as e:
    print(f"⚠️ Error configuring Gemini API: {e}")

# Text Embedding Model
class EmbeddingModel:
    def __init__(self, model_name="models/text-embedding-004"):
        self.model_name = model_name
    def encode(self, texts, task="RETRIEVAL_DOCUMENT"):
        try:
            result = genai.embed_content(model=self.model_name, content=texts, task_type=task)
            return result['embedding']
        except Exception as e:
            print(f"An error occurred with the Gemini Embedding API: {e}")
            return [[] for _ in texts]

# Prompt Refinement Model
class RefinementModel:
    def __init__(self, model_name="gemini-2.5-flash"):
        self.model = genai.GenerativeModel(model_name)
    def refine_query(self, query: str):
        prompt_template = """
        You are a concise query-refinement assistant. Your task is to receive a user's raw input and produce a clear, high-recall search query in a JSON format.
        Preserve the user's core intent but expand it with helpful synonyms or clarifying terms. Do not answer the question, only refine the query.
        USER INPUT: "{query}"
        OUTPUT JSON:
        """
        prompt = prompt_template.format(query=query)
        try:
            generation_config = genai.types.GenerationConfig(response_mime_type="application/json")
            response = self.model.generate_content(prompt, generation_config=generation_config)
            refined_data = json.loads(response.text)
            return refined_data.get("query", query)
        except Exception as e:
            print(f"An error occurred during query refinement: {e}")
            return query

# Image Embedding Model
class ImageEmbeddingModel:
    def __init__(self, model_id="openai/clip-vit-large-patch14"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"ImageEmbeddingModel is using device: {self.device}")
        self.model = CLIPModel.from_pretrained(model_id).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_id)
    def encode(self, images: list[Image.Image]):
        try:
            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
            return image_features.cpu().tolist()
        except Exception as e:
            print(f"An error occurred during image embedding: {e}")
            return [[] for _ in images]

# Generative Model
class GenerativeModel:
    def __init__(self, model_name="gemini-2.5-flash"):
        self.model = genai.GenerativeModel(model_name)
    def synthesize_answer(self, query: str, context_snippets: list):
        prompt_template = """
        You are a highly intelligent synthesis assistant. Your task is to answer the user's query based ONLY on the provided source snippets.
        Combine the information from the snippets into a single, coherent, and well-written paragraph.
        Do not use "..." to indicate truncated text. Write a full and complete answer. Do not add any information that is not present in the snippets.
        USER QUERY: "{query}"
        SOURCE SNIPPETS:
        {snippets}
        FINAL ANSWER:
        """
        formatted_snippets = "\n".join(f"- {s}" for s in context_snippets)
        prompt = prompt_template.format(query=query, snippets=formatted_snippets)
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            print(f"An error occurred with the Gemini Generative API: {e}")
            return "Error: Could not synthesize an answer."
class AudioTranscriptionModel:
    def __init__(self, model_id="facebook/wav2vec2-conformer-rel-pos-large-960h-ft"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"AudioTranscriptionModel is using device: {self.device}")
        
        # Use Auto* classes for better compatibility
        self.model = AutoModelForCTC.from_pretrained(model_id).to(self.device)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.target_sr = self.processor.feature_extractor.sampling_rate # Usually 16000

    def transcribe(self, audio_bytes: bytes) -> str:
        """
        Takes the raw bytes of an audio file and returns the transcribed text.
        """
        try:
            # --- THIS IS THE ROBUST METHOD ---
            # Use soundfile to read the audio data directly from bytes
            audio_array, sampling_rate = sf.read(BytesIO(audio_bytes))

            # If the audio is stereo, convert it to mono
            if len(audio_array.shape) > 1:
                audio_array = audio_array.mean(axis=1)

            # Resample the audio if its sample rate is different from the model's target
            if sampling_rate != self.target_sr:
                audio_array = librosa.resample(y=audio_array, orig_sr=sampling_rate, target_sr=self.target_sr)
            
            # Process the audio array
            inputs = self.processor(audio_array, sampling_rate=self.target_sr, return_tensors="pt", padding=True)
            
            with torch.no_grad():
                logits = self.model(inputs.input_values.to(self.device)).logits
            
            predicted_ids = torch.argmax(logits, dim=-1)
            transcription = self.processor.batch_decode(predicted_ids)[0]
            
            print(f"Transcription successful: '{transcription}'")
            return transcription.lower()
            
        except Exception as e:
            print(f"An error occurred during audio transcription: {e}")
            return ""
class ImageCaptioningModel:
    def __init__(self, model_id="Salesforce/blip-image-captioning-large"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"ImageCaptioningModel is using device: {self.device}")
        
        self.processor = BlipProcessor.from_pretrained(model_id)
        self.model = BlipForConditionalGeneration.from_pretrained(model_id).to(self.device)

    def generate_caption(self, image: Image.Image) -> str:
        """Generates a text caption for a given PIL Image."""
        try:
            inputs = self.processor(image, return_tensors="pt").to(self.device)
            out = self.model.generate(**inputs, max_new_tokens=50)
            caption = self.processor.decode(out[0], skip_special_tokens=True)
            print(f"Generated caption: '{caption}'")
            return caption
        except Exception as e:
            print(f"An error occurred during image captioning: {e}")
            return ""

# --- NEW: The Verification Model ---
class VerificationModel:
    def __init__(self, model_name="gemini-2.5-flash"):
        self.model = genai.GenerativeModel(model_name)

    def split_into_claims(self, answer: str) -> list[str]:
        """Splits a synthesized answer into a list of individual claims."""
        prompt = f"""
        You are a claim extraction expert. Your task is to receive a paragraph and split it into a list of simple, individual factual claims.
        Return the result as a JSON object with a single key "claims" which contains a list of strings.

        PARAGRAPH:
        "{answer}"

        JSON OUTPUT:
        """
        try:
            generation_config = genai.types.GenerationConfig(response_mime_type="application/json")
            response = self.model.generate_content(prompt, generation_config=generation_config)
            result = json.loads(response.text)
            return result.get("claims", [])
        except Exception as e:
            print(f"An error occurred during claim splitting: {e}")
            # Fallback to splitting by sentence
            return [sentence.strip() for sentence in answer.split('.') if sentence.strip()]

    def verify_claim(self, claim: str, context_snippet: str) -> str:
        """
        Verifies a single claim against a single source snippet.
        Returns 'supported', 'contradicted', or 'neutral'.
        """
        prompt = f"""
        You are a fact-checking expert. Your task is to determine if the provided SOURCE SNIPPET supports or contradicts the CLAIM.
        You must only respond with one of three words: "supported", "contradicted", or "neutral".

        CLAIM: "{claim}"
        SOURCE SNIPPET: "{context_snippet}"

        JUDGEMENT:
        """
        try:
            response = self.model.generate_content(prompt)
            # Clean up the response to be one of the three keywords
            judgement = response.text.strip().lower()
            if "supported" in judgement: return "supported"
            if "contradicted" in judgement: return "contradicted"
            return "neutral"
        except Exception as e:
            print(f"An error occurred during claim verification: {e}")
            return "neutral"

# --- Add the new instance at the end ---
# ... (keep existing instances)
verification_model = VerificationModel() 
embedding_model = EmbeddingModel()
refinement_model = RefinementModel()
image_embedding_model = ImageEmbeddingModel()
generative_model = GenerativeModel()
audio_transcription_model = AudioTranscriptionModel()
image_captioning_model = ImageCaptioningModel()