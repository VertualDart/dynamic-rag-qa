# 🧠 problem statement 19 Context-Aware Document QA Assistant with Dynamic RAG

## 📋 Overview
A smart document question-answering system that adapts its retrieval strategy based on query complexity and provides strictly grounded answers with source citations.

## ✨ Features
- **🔍 Dynamic Retrieval**: Adapts number of documents retrieved based on query ambiguity, confidence scores, and coverage needs
- **🎯 Strict Grounding**: Only uses information from retrieved documents, refuses to hallucinate
- **📑 Source Citation**: Every answer includes exact document names and snippets used
- **⚡ Explainable**: Clear transparency about why certain documents were retrieved
- **📚 Multi-Document Support**: Handles variable number of input documents

## 🏗️ Architecture