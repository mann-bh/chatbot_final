import json
from sentence_transformers import SentenceTransformer
import chromadb
import os
import numpy as np
import requests
import streamlit as st

# Setup ChromaDB
CHROMA_DB_PATH = "chroma_db"
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

# Load JSON data
with open("chunk_gatewayv2.json", 'r', encoding='utf-8') as file:
    gateway = json.load(file)
with open("chunk_jmeter.json", 'r', encoding='utf-8') as file:
    jmeter = json.load(file)

all_chunks = gateway + jmeter
all_chunk_texts = [chunk["chunk_content"] for chunk in all_chunks]

# Load / Generate Embeddings
EMBED_CACHE_PATH = "chunk_embeddings.npy"
model = SentenceTransformer("multi-qa-MiniLM-L6-cos-v1")

if os.path.exists(EMBED_CACHE_PATH):
    embeddings = np.load(EMBED_CACHE_PATH)
     # print(f"Loaded cached embeddings from {EMBED_CACHE_PATH}")
else:
    embeddings = model.encode(all_chunk_texts, batch_size=32, convert_to_numpy=True, show_progress_bar=True)
    np.save(EMBED_CACHE_PATH, embeddings)
     # print(f"Generated and cached {len(embeddings)} embeddings to {EMBED_CACHE_PATH}")
    # print(f"Each vector has {embeddings[0].shape[0]} dimensions")


# Create / Get ChromaDB Collection
# Efficient vector store usage
collection_name = "doc_collection"

if collection_name in [c.name for c in chroma_client.list_collections()]:
    collection = chroma_client.get_collection(collection_name)
     # print(f"Using existing collection: {collection_name}")
else:
    collection = chroma_client.create_collection(name=collection_name)
    collection.add(
        documents=all_chunk_texts,
        ids=[f"chunk_{i}" for i in range(len(all_chunks))],
        embeddings=embeddings.tolist()
    )
    # print(f"Created and populated new collection: {collection_name}")

# Streamlit App
st.title("Chatbot")
st.header("Welcome to the chatbot application!")
st.write("This is a simple chatbot interface for answering query regarding jmeter and Azure gateway v2.")

# Store chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# User input
user_question = st.text_input("Enter your question:")

# Summarization function
def summarize(text, question):
    prompt = (
        "Answer the following question using the provided context. "
        "For each fact, mention the source URL in your answer."
        f"\n\nContext:\n{text}\n\nQuestion: {question}\nAnswer:"
    )
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2:3b",
            "prompt": prompt,
            "stream": False
        }
    )
    result = response.json()
    return result.get("response", "").strip()

# If user submits question
if user_question:
    query_embeddings = model.encode([user_question], batch_size=8, convert_to_numpy=True)
    results = collection.query(
        query_embeddings=query_embeddings[0],
        n_results=4
    )

    # Prepare top chunks
    top_chunk_indices = results["ids"][0]
    id_to_chunk = {f"chunk_{i}": chunk for i, chunk in enumerate(all_chunks)}

    answer_with_sources = []
    total_length = 0
    max_context_length = 1024

    for idx, chunk_id in enumerate(top_chunk_indices):
        chunk = id_to_chunk.get(chunk_id)
        if chunk:
            content = chunk["chunk_content"]
            url = chunk.get("url", "[no url]")
            entry = f"[{idx+1}] {content}\nSource: {url}\n"
            if total_length + len(entry) <= max_context_length:
                answer_with_sources.append(entry)
                total_length += len(entry)
            else:
                break

    concatenated_answer = "\n".join(answer_with_sources)

    # Get final answer
    final_answer = summarize(concatenated_answer, user_question)

    # Save to history
    st.session_state.chat_history.append({"question": user_question, "answer": final_answer})

# Display chat history
if st.session_state.chat_history:
    st.subheader("Chat History")
    for chat in reversed(st.session_state.chat_history):
        st.markdown(f"**You:** {chat['question']}")
        st.markdown(f"**Bot:** {chat['answer']}")
