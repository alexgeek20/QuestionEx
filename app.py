# app.py
# =======================
# FAST PubMed QA Retrieval + FLAN-T5 (Streamlit version)
# =======================

import streamlit as st
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import faiss
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

st.set_page_config(
    page_title="PubMed QA + FLAN-T5",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📖 PubMed QA Retrieval + FLAN-T5")

@st.cache_data(show_spinner=True)
def load_dataset_and_contexts():
    dataset = load_dataset("pubmed_qa", "pqa_labeled", split="train[:300]")
    abstracts = []
    for item in dataset:
        ctx = item["context"]
        if isinstance(ctx, dict) and "contexts" in ctx:
            abstracts.extend(ctx["contexts"])
        else:
            abstracts.append(ctx)
    return abstracts, dataset

@st.cache_resource(show_spinner=True)
def build_embedding_index(abstracts):
    # Chunk abstracts
    def chunk_text(text, max_words=120):
        words = text.split()
        return [" ".join(words[i:i+max_words]) for i in range(0, len(words), max_words)]
    
    chunked = []
    for abs_text in abstracts:
        chunked.extend(chunk_text(abs_text, max_words=120))
    
    # Embeddings
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_model = SentenceTransformer("sentence-transformers/allenai-specter", device=device)
    embeddings = embed_model.encode(chunked, convert_to_tensor=True, batch_size=32, show_progress_bar=True)
    
    # FAISS index
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings.cpu().numpy())
    
    return chunked, embed_model, index, device

@st.cache_resource(show_spinner=True)
def load_flan_model():
    model_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, device

# Load data and models
with st.spinner("Loading dataset and preparing contexts..."):
    abstracts, dataset = load_dataset_and_contexts()
with st.spinner("Building embeddings and FAISS index..."):
    chunked_abstracts, embed_model, index, embed_device = build_embedding_index(abstracts)
with st.spinner("Loading FLAN-T5 model..."):
    tokenizer, model, model_device = load_flan_model()

# QA Function
def answer_question(question, top_k=3, max_tokens=180):
    # Retrieve
    question_emb = embed_model.encode([question], convert_to_tensor=True)
    D, I = index.search(question_emb.cpu().numpy(), top_k)
    retrieved_contexts = " ".join([chunked_abstracts[i] for i in I[0]])
    
    # Prompt
    input_text = (
        f"You are a helpful biomedical research assistant.\n"
        f"Answer the question using only the provided context in full sentences.\n"
        f"Question: {question}\n"
        f"Context: {retrieved_contexts}\n"
        f"Answer:"
    )
    
    inputs = tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True).to(model_device)
    outputs = model.generate(inputs, max_new_tokens=max_tokens, num_beams=5, early_stopping=True)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    evidence_chunks = [chunked_abstracts[i] for i in I[0]]
    
    return answer, evidence_chunks

# Streamlit input
user_question = st.text_input("Enter your biomedical question:")

if user_question:
    with st.spinner("Generating answer..."):
        answer, evidence = answer_question(user_question)
    
    st.subheader("✅ Generated Answer")
    st.write(answer)
    
    st.subheader("📄 Retrieved Evidence Chunks")
    for idx, chunk in enumerate(evidence):
        st.markdown(f"**{idx+1}.** {chunk[:500]}{'...' if len(chunk) > 500 else ''}")
