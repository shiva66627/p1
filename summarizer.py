# summarizer.py
# -----------------------------------------
# Legal & Financial Document Summarizer (Backend)
# NLP + AI-based Extractive & Abstractive Summarization
# -----------------------------------------

import nltk
from nltk.tokenize import sent_tokenize
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline
from rouge_score import rouge_scorer
import torch
import pandas as pd
import numpy as np
import re
import os

print("\n📘 Legal & Financial Document Summarizer - Backend Running...\n")

# -----------------------------------------
# 1️⃣ SETUP
# -----------------------------------------
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# Input file path
file_path = "legal_doc.txt"

if not os.path.exists(file_path):
    print(f"❌ File '{file_path}' not found! Please create it in this folder and add a legal or financial document text.")
    exit()

# Read text
with open(file_path, "r", encoding="utf-8") as f:
    text = f.read().strip()

if not text:
    print("❌ 'legal_doc.txt' is empty! Please add text and try again.")
    exit()

# Clean function
def clean_text(txt):
    txt = re.sub(r'[^\x00-\x7F]+', ' ', txt)
    txt = txt.replace("’", "'").replace("“", '"').replace("”", '"')
    return txt

text = clean_text(text)

# -----------------------------------------
# 2️⃣ SENTENCE TOKENIZATION
# -----------------------------------------
sentences = sent_tokenize(text)
print(f"📄 Total sentences found: {len(sentences)}")

if len(sentences) < 2:
    print("❌ Not enough sentences to summarize. Please use a larger document.")
    exit()

# -----------------------------------------
# 3️⃣ EXTRACTIVE SUMMARIZATION (Sentence-BERT)
# -----------------------------------------
print("\n🧠 Performing Extractive Summarization using Sentence-BERT...")
model = SentenceTransformer('all-MiniLM-L6-v2')

embeddings = model.encode(sentences, convert_to_tensor=True)
central_vector = torch.mean(embeddings, dim=0)
similarities = util.cos_sim(embeddings, central_vector)

ranked_indices = similarities.squeeze().argsort(descending=True)
ranked_sentences = [sentences[i] for i in ranked_indices]

# Select top N sentences
top_n = 5 if len(sentences) > 5 else len(sentences)
extractive_summary = " ".join(ranked_sentences[:top_n])

print("\n🔹 EXTRACTIVE SUMMARY (Ranked Sentences):\n")
for i, s in enumerate(ranked_sentences[:top_n], 1):
    print(f"{i}. {s.strip()}")

# -----------------------------------------
# 4️⃣ ABSTRACTIVE SUMMARIZATION (BART)
# -----------------------------------------
print("\n🤖 Generating Abstractive Summary using BART...")
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

ai_summary = summarizer(text[:2500], max_length=180, min_length=60, do_sample=False)[0]['summary_text']

print("\n🔸 ABSTRACTIVE (AI) SUMMARY:\n")
for i, s in enumerate(ai_summary.split('. '), 1):
    print(f"{i}. {s.strip()}")

# -----------------------------------------
# 5️⃣ EVALUATION (ROUGE + CONFUSION + CORRELATION)
# -----------------------------------------
print("\n📊 Evaluating summaries...")

# ROUGE
scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
scores = scorer.score(extractive_summary, ai_summary)
rouge1 = scores['rouge1'].fmeasure
rougeL = scores['rougeL'].fmeasure

# Confusion Matrix
extractive_tokens = set(extractive_summary.lower().split())
abstractive_tokens = set(ai_summary.lower().split())

tp = len(extractive_tokens & abstractive_tokens)
fp = len(abstractive_tokens - extractive_tokens)
fn = len(extractive_tokens - abstractive_tokens)
tn = max(len(extractive_tokens | abstractive_tokens) - (tp + fp + fn), 0)

conf_matrix = np.array([[tp, fp], [fn, tn]])
corr_df = pd.DataFrame({
    'ROUGE-1': [rouge1],
    'ROUGE-L': [rougeL],
    'Extractive_Words': [len(extractive_summary.split())],
    'Abstractive_Words': [len(ai_summary.split())]
})
correlation = corr_df.corr()

# -----------------------------------------
# 6️⃣ SAVE OUTPUTS
# -----------------------------------------
output_path = "output_summary.txt"
with open(output_path, "w", encoding="utf-8") as out:
    out.write("===== LEGAL & FINANCIAL DOCUMENT SUMMARY REPORT =====\n\n")
    out.write("🔹 EXTRACTIVE SUMMARY:\n")
    out.write(extractive_summary + "\n\n")
    out.write("🔸 ABSTRACTIVE SUMMARY:\n")
    out.write(ai_summary + "\n\n")
    out.write("===== EVALUATION METRICS =====\n")
    out.write(f"ROUGE-1: {rouge1:.3f}\n")
    out.write(f"ROUGE-L: {rougeL:.3f}\n")
    out.write(f"True Positive: {tp}, False Positive: {fp}, False Negative: {fn}, True Negative: {tn}\n\n")
    out.write("Correlation Matrix:\n")
    out.write(str(correlation))

print(f"\n📁 Results saved successfully in: {output_path}")
print("\n🎯 Backend summarization complete! Ready for Streamlit demo.\n")
