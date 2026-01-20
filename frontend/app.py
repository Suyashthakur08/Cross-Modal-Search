# frontend/app.py

import streamlit as st
import requests

# --- Configuration ---
TEXT_QUERY_URL = "http://127.0.0.1:8000/api/intelligent_query"
AUDIO_QUERY_URL = "http://127.0.0.1:8000/api/audio_query"
IMAGE_QUERY_URL = "http://127.0.0.1:8000/api/image_query"

# --- Page Configuration ---
st.set_page_config(page_title="Cross-Modal Intelligence", page_icon="🧠", layout="wide")

st.title("🧠 Cross-Modal Intelligence Search")
st.write("Search with text, audio, or an image to get a synthesized, fact-checked answer.")

# --- Reusable function to display results ---
def display_results(results_data):
    # --- NEW: VERIFIED ANSWER DISPLAY ---
    st.subheader("Verified Answer")
    text_source = results_data.get('text_source', results_data.get('source', 'N/A'))
    text_emoji = "⚡️" if text_source == 'cache' else "🌐"
    st.markdown(f"*{text_source.capitalize()} Source {text_emoji}*")
    
    verified_claims = results_data.get("verified_claims")

    if verified_claims:
        # Use a container for a nicer look
        with st.container(border=True):
            for claim in verified_claims:
                status = claim.get("status")
                icon = "✅" if status == "supported" else "⚠️" if status == "neutral" else "❌"
                
                # Display the claim with its status icon
                st.markdown(f"{icon} {claim.get('claim')}")

                # Show the evidence in an expander for supported claims
                if status == "supported":
                    with st.expander("Show Evidence"):
                        st.info(f"Source Snippet: *{claim.get('evidence')}*")
    else:
        # Fallback for when verification doesn't run
        st.markdown(f"> {results_data.get('answer', 'No answer could be synthesized.')}")


    # --- Display Image Grid (Unchanged) ---
    if results_data.get("images"):
        st.subheader("Relevant Images")
        image_source = results_data.get('image_source', 'N/A')
        image_emoji = "⚡️" if image_source == 'cache' else "🌐"
        st.markdown(f"*{image_source.capitalize()} Source {image_emoji}*")
        
        cols = st.columns(3)
        images = results_data["images"]
        for i, img_url in enumerate(images):
            if i < 6:
                cols[i % 3].image(img_url, use_column_width=True)

    # --- Display All Text Sources (Unchanged) ---
    with st.expander("View All Text Sources Used for Synthesis"):
        if results_data.get("sources"):
            for i, source in enumerate(results_data["sources"]):
                st.info(f"**Source {i+1}:** {source}")
        else:
            st.warning("No source snippets were found.")

# --- TABS (Unchanged) ---
text_tab, audio_tab, image_tab = st.tabs(["✍️ Text Search", "🎤 Audio Search", "🖼️ Image Search"])

with text_tab:
    # ... (text search logic is unchanged)
    with st.form("text_search_form"):
        query = st.text_input("Enter your query", placeholder="e.g., Famous landmarks in Paris", label_visibility="collapsed")
        submitted = st.form_submit_button("Search")
    if submitted and query:
        st.write(f"You searched for: **{query}**")
        with st.spinner("Searching, retrieving, synthesizing, and verifying..."):
            try:
                payload = {"query": query}
                response = requests.post(TEXT_QUERY_URL, json=payload)
                if response.status_code == 200:
                    display_results(response.json())
                else:
                    st.error(f"Error from backend: {response.status_code} - {response.text}")
            except requests.exceptions.RequestException as e:
                st.error(f"Could not connect to the backend: {e}")

with audio_tab:
    # ... (audio search logic is unchanged)
    uploaded_file_audio = st.file_uploader("Upload an audio file (.wav, .mp3)", type=["wav", "mp3"], key="audio_uploader")
    if uploaded_file_audio is not None:
        st.audio(uploaded_file_audio, format='audio/wav')
        if st.button("Search with this audio"):
            with st.spinner("Transcribing, searching, and verifying..."):
                try:
                    files = {'audio_file': (uploaded_file_audio.name, uploaded_file_audio.getvalue(), uploaded_file_audio.type)}
                    response = requests.post(AUDIO_QUERY_URL, files=files)
                    if response.status_code == 200:
                        results_data = response.json()
                        st.info(f"Transcribed Text: **{results_data.get('query')}**")
                        display_results(results_data)
                    else:
                        st.error(f"Error from backend: {response.status_code} - {response.text}")
                except requests.exceptions.RequestException as e:
                    st.error(f"Could not connect to the backend: {e}")

with image_tab:
    # ... (image search logic is unchanged)
    uploaded_file_image = st.file_uploader("Upload an image file (.png, .jpg, .jpeg)", type=["png", "jpg", "jpeg"], key="image_uploader")
    if uploaded_file_image is not None:
        st.image(uploaded_file_image, caption='Uploaded Image', width=300)
        if st.button("Search with this image"):
            with st.spinner("Generating caption, searching, and verifying..."):
                try:
                    files = {'image_file': (uploaded_file_image.name, uploaded_file_image.getvalue(), uploaded_file_image.type)}
                    response = requests.post(IMAGE_QUERY_URL, files=files)
                    if response.status_code == 200:
                        results_data = response.json()
                        st.info(f"Generated Caption: **{results_data.get('generated_caption')}**")
                        display_results(results_data)
                    else:
                        st.error(f"Error from backend: {response.status_code} - {response.text}")
                except requests.exceptions.RequestException as e:
                    st.error(f"Could not connect to the backend: {e}")