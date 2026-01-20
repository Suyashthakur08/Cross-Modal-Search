# 🧠 Cross-Modal Intelligence: A Web-First Multimodal Search Engine

This project is a complete, end-to-end multimodal search engine built as a major college project. It goes beyond simple search by accepting queries in **text, audio, and image** formats, and returns a single, coherent, **fact-checked answer** synthesized from live web content and relevant images.

The architecture is inspired by modern answer engines like Perplexity, focusing on a cost-aware, multi-stage pipeline that prioritizes cached information before escalating to live web searches and expensive LLM calls.

## ✨ Core Features

- **Tri-Modal Input:**
  - **✍️ Text Search:** Standard text-based querying.
  - **🎤 Audio Search:** Upload a `.wav` or `.mp3` file to ask a question with your voice.
  - **🖼️ Image Search:** Upload an image to find related text and visually similar images.
- **Multi-Stage LLM Orchestration:**
  - **Prompt Refinement:** A fast, cheap LLM (`gemini-pro`) refines and expands user queries for better search recall.
  - **Answer Synthesis:** A powerful generative LLM (`gemini-pro`) reads multiple source snippets and writes a single, complete answer.
- **Intelligent Caching & Retrieval:**
  - Implements a **Retrieval Decision Layer** that checks a local vector database (FAISS) first.
  - If a high-quality match is found in the cache, it returns the result instantly ("short-circuits").
  - If no good match is found, it automatically escalates to live web search using the SerpAPI.
- **Multimodal Indexing:**
  - Automatically indexes text snippets and images from web searches into a modality-aware vector store. The system learns and gets faster with every new query.
- **Trust & Verification:**
  - Includes a **Verification Module** that fact-checks the synthesized answer against the original source snippets.
  - The final answer is displayed with confidence markers (✅ Supported, ⚠️ Neutral), with evidence available to the user.
- **Web-Based UI:** A clean, multi-tab user interface built with Streamlit.

## 🛠️ Tech Stack & Architecture

- **Backend:** FastAPI
- **Frontend:** Streamlit
- **AI Models:**
  - **Generative:** Google Gemini Pro
  - **Text Embeddings:** Google `text-embedding-004`
  - **Image Embeddings:** OpenAI CLIP (`openai/clip-vit-large-patch14`)
  - **Audio Transcription:** Facebook Wav2Vec2 Conformer (`...-large-960h-ft`)
  - **Image Captioning:** Salesforce BLIP (`...-image-captioning-large`)
- **Vector Database:** FAISS (CPU)
- **Web Search:** SerpAPI (Google Search & Google Images)
- **Core Libraries:** PyTorch, Transformers, Pillow, Librosa

## 🚀 How to Run This Project

### Prerequisites

- Python 3.9+
- An API key from [Google AI Studio](https://aistudio.google.com/app/apikey)
- An API key from [SerpApi](https://serpapi.com/)

### Setup Instructions

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-url>
    cd cross-modal-search
    ```

2.  **Create and activate a Python virtual environment:**
    ```bash
    # For Windows
    python -m venv venv
    .\venv\Scripts\activate

    # For macOS/Linux
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install the required libraries:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Set up your API keys:**
    - Create a file named `.env` in the root of the project.
    - Add your API keys to it in the following format:
      ```
      GOOGLE_API_KEY="your_google_ai_key_here"
      SERPAPI_API_KEY="your_serpapi_key_here"
      ```

### Running the Application

You need to run the backend and frontend servers in two separate terminals.

1.  **Terminal 1: Start the Backend Server**
    ```bash
    uvicorn backend.main:app --reload
    ```
    The API will be available at `http://127.0.0.1:8000`.

2.  **Terminal 2: Start the Frontend Server**
    ```bash
    streamlit run frontend/app.py
    ```
    The user interface will be available at `http://localhost:8501`.

---