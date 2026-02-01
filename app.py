import streamlit as st
import openai
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document


import PyPDF2

import io
import numpy as np
from typing import List, Tuple, Dict
import json

# Page configuration
st.set_page_config(
    page_title="Dynamic RAG Document QA",
    page_icon="🔍",
    layout="wide"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stAlert {
        margin-top: 1rem;
    }
    .source-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .confidence-high {
        color: #28a745;
        font-weight: bold;
    }
    .confidence-medium {
        color: #ffc107;
        font-weight: bold;
    }
    .confidence-low {
        color: #dc3545;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

class DynamicRAGSystem:
    """
    Advanced RAG system with dynamic retrieval based on query characteristics
    """
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        openai.api_key = api_key
        self.embeddings = OpenAIEmbeddings(openai_api_key=api_key)
        self.vectorstore = None
        self.documents = []
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
    def extract_text_from_pdf(self, pdf_file) -> Tuple[str, str]:
        """Extract text from uploaded PDF file"""
        try:
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(pdf_file.read()))
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text, pdf_file.name
        except Exception as e:
            st.error(f"Error reading PDF {pdf_file.name}: {str(e)}")
            return "", pdf_file.name
    
    def process_documents(self, uploaded_files):
        """Process uploaded documents and create vector store"""
        all_documents = []
        
        for file in uploaded_files:
            if file.type == "application/pdf":
                text, filename = self.extract_text_from_pdf(file)
                if text:
                    # Split text into chunks
                    chunks = self.text_splitter.split_text(text)
                    # Create Document objects with metadata
                    for i, chunk in enumerate(chunks):
                        doc = Document(
                            page_content=chunk,
                            metadata={
                                "source": filename,
                                "chunk_id": i,
                                "total_chunks": len(chunks)
                            }
                        )
                        all_documents.append(doc)
            elif file.type == "text/plain":
                text = file.read().decode("utf-8")
                chunks = self.text_splitter.split_text(text)
                for i, chunk in enumerate(chunks):
                    doc = Document(
                        page_content=chunk,
                        metadata={
                            "source": file.name,
                            "chunk_id": i,
                            "total_chunks": len(chunks)
                        }
                    )
                    all_documents.append(doc)
        
        if all_documents:
            self.documents = all_documents
            self.vectorstore = FAISS.from_documents(all_documents, self.embeddings)
            return len(all_documents)
        return 0
    
    def calculate_query_complexity(self, query: str) -> Dict:
        """Analyze query to determine retrieval strategy"""
        # Query characteristics
        word_count = len(query.split())
        has_multiple_questions = '?' in query and query.count('?') > 1
        has_conjunctions = any(word in query.lower() for word in ['and', 'or', 'also', 'additionally'])
        is_comparison = any(word in query.lower() for word in ['compare', 'difference', 'versus', 'vs', 'between'])
        is_specific = any(word in query.lower() for word in ['specific', 'exactly', 'precise', 'particular'])
        
        # Calculate complexity score
        complexity_score = 0
        if word_count > 15:
            complexity_score += 2
        if has_multiple_questions:
            complexity_score += 3
        if has_conjunctions:
            complexity_score += 2
        if is_comparison:
            complexity_score += 3
        if is_specific:
            complexity_score += 1
        
        return {
            'score': complexity_score,
            'word_count': word_count,
            'is_complex': complexity_score >= 5,
            'is_comparison': is_comparison,
            'is_specific': is_specific,
            'suggested_k': min(10, max(3, 3 + complexity_score))
        }
    
    def dynamic_retrieval(self, query: str, min_score: float = 0.5) -> Tuple[List[Document], Dict]:
        """
        Dynamic retrieval with adaptive top-K based on query and score distribution
        """
        if not self.vectorstore:
            return [], {}
        
        # Analyze query complexity
        query_analysis = self.calculate_query_complexity(query)
        
        # Initial retrieval with generous K
        initial_k = min(20, len(self.documents))
        docs_with_scores = self.vectorstore.similarity_search_with_score(query, k=initial_k)
        
        if not docs_with_scores:
            return [], query_analysis
        
        # Convert FAISS distance to similarity (lower distance = higher similarity)
        # Normalize scores to 0-1 range
        distances = [score for _, score in docs_with_scores]
        max_dist = max(distances) if distances else 1
        min_dist = min(distances) if distances else 0
        
        scored_docs = []
        for doc, dist in docs_with_scores:
            # Convert distance to similarity score (0-1, higher is better)
            similarity = 1 - (dist - min_dist) / (max_dist - min_dist + 1e-10)
            scored_docs.append((doc, similarity))
        
        # Dynamic filtering based on score threshold and gap analysis
        filtered_docs = []
        scores = [score for _, score in scored_docs]
        
        # Strategy 1: Absolute threshold
        threshold = min_score
        above_threshold = [(doc, score) for doc, score in scored_docs if score >= threshold]
        
        # Strategy 2: Relative gap detection (find natural clusters)
        if len(scores) > 1:
            score_gaps = [scores[i] - scores[i+1] for i in range(len(scores)-1)]
            if score_gaps:
                avg_gap = np.mean(score_gaps)
                large_gap_idx = None
                for i, gap in enumerate(score_gaps):
                    if gap > avg_gap * 2 and i < query_analysis['suggested_k']:
                        large_gap_idx = i + 1
                        break
                
                if large_gap_idx:
                    gap_filtered = scored_docs[:large_gap_idx]
                    if len(gap_filtered) >= 2:
                        above_threshold = gap_filtered
        
        # Strategy 3: Ensure minimum coverage for complex queries
        min_docs = 3 if query_analysis['is_complex'] else 2
        if len(above_threshold) < min_docs and len(scored_docs) >= min_docs:
            above_threshold = scored_docs[:min_docs]
        
        # Strategy 4: Cap maximum for focused queries
        max_docs = query_analysis['suggested_k']
        filtered_docs = above_threshold[:max_docs]
        
        # Extract just the documents
        final_docs = [doc for doc, _ in filtered_docs]
        final_scores = [score for _, score in filtered_docs]
        
        # Add retrieval metadata
        query_analysis.update({
            'total_candidates': len(docs_with_scores),
            'retrieved_count': len(final_docs),
            'avg_similarity': np.mean(final_scores) if final_scores else 0,
            'max_similarity': max(final_scores) if final_scores else 0,
            'min_similarity': min(final_scores) if final_scores else 0,
            'scores': final_scores
        })
        
        return final_docs, query_analysis
    
    def generate_answer(self, query: str, retrieved_docs: List[Document], retrieval_info: Dict) -> Dict:
        """Generate grounded answer with citations"""
        
        if not retrieved_docs:
            return {
                'answer': "I couldn't find relevant information in the provided documents to answer your question.",
                'sources': [],
                'confidence': 'none',
                'retrieval_info': retrieval_info
            }
        
        # Prepare context with source tracking
        context_parts = []
        source_map = {}
        for i, doc in enumerate(retrieved_docs):
            source_id = f"[Source {i+1}]"
            source_map[source_id] = {
                'document': doc.metadata.get('source', 'Unknown'),
                'chunk_id': doc.metadata.get('chunk_id', 0),
                'content': doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
            }
            context_parts.append(f"{source_id} (from {doc.metadata.get('source', 'Unknown')}):\n{doc.page_content}\n")
        
        context = "\n".join(context_parts)
        
        # Create grounding-focused prompt
        prompt = f"""You are a precise document QA assistant. Your task is to answer questions based ONLY on the provided document excerpts.

CRITICAL RULES:
1. ONLY use information explicitly stated in the provided sources
2. Cite sources using [Source N] format for every claim
3. If information is not in the sources, clearly state "This information is not available in the provided documents"
4. Do not make assumptions or add external knowledge
5. If sources conflict, mention both perspectives
6. Be specific about which source supports each part of your answer

Context from retrieved documents:
{context}

Question: {query}

Provide a well-structured answer that:
- Directly addresses the question
- Cites specific sources for each claim using [Source N]
- Clearly indicates if complete information is not available
- Maintains factual accuracy

Answer:"""

        # Generate response using OpenAI
        try:
            client = openai.OpenAI(api_key=self.api_key)
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based strictly on provided documents. Always cite your sources."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=800
            )
            
            answer = response.choices[0].message.content
            
            # Determine confidence based on retrieval quality
            avg_similarity = retrieval_info.get('avg_similarity', 0)
            if avg_similarity > 0.7:
                confidence = 'high'
            elif avg_similarity > 0.5:
                confidence = 'medium'
            else:
                confidence = 'low'
            
            # Extract used sources from answer
            used_sources = []
            for source_id, source_info in source_map.items():
                if source_id in answer:
                    used_sources.append({
                        'id': source_id,
                        'document': source_info['document'],
                        'snippet': source_info['content']
                    })
            
            return {
                'answer': answer,
                'sources': used_sources,
                'confidence': confidence,
                'retrieval_info': retrieval_info,
                'all_sources': source_map
            }
            
        except Exception as e:
            return {
                'answer': f"Error generating answer: {str(e)}",
                'sources': [],
                'confidence': 'error',
                'retrieval_info': retrieval_info
            }

# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None
if 'documents_processed' not in st.session_state:
    st.session_state.documents_processed = False
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Main UI
st.title("🔍 Dynamic RAG Document QA System")
st.markdown("### Context-Aware Retrieval with Grounded Answers")

# Sidebar for configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    api_key = st.text_input("OpenAI API Key", type="password", help="Enter your OpenAI API key")
    
    if api_key:
        if st.session_state.rag_system is None:
            st.session_state.rag_system = DynamicRAGSystem(api_key)
            st.success("✅ System initialized!")
    
    st.divider()
    
    st.header("📄 Document Upload")
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=['pdf', 'txt'],
        accept_multiple_files=True,
        help="Upload one or more documents to query"
    )
    
    if uploaded_files and st.button("Process Documents", type="primary"):
        if st.session_state.rag_system:
            with st.spinner("Processing documents..."):
                num_chunks = st.session_state.rag_system.process_documents(uploaded_files)
                if num_chunks > 0:
                    st.session_state.documents_processed = True
                    st.success(f"✅ Processed {len(uploaded_files)} documents into {num_chunks} chunks!")
                else:
                    st.error("Failed to process documents")
        else:
            st.error("Please enter API key first")
    
    st.divider()
    
    st.header("📊 System Info")
    if st.session_state.documents_processed:
        st.metric("Documents Loaded", len(uploaded_files) if uploaded_files else 0)
        st.metric("Total Chunks", len(st.session_state.rag_system.documents))
    
    st.divider()
    
    st.markdown("### 🎯 Features")
    st.markdown("""
    - ✨ Dynamic top-K retrieval
    - 🎯 Query complexity analysis
    - 📚 Source citation tracking
    - 🔍 Confidence scoring
    - ⚡ Adaptive thresholds
    - 🚫 Hallucination prevention
    """)

# Main content area
if not api_key:
    st.info("👈 Please enter your OpenAI API key in the sidebar to get started")
elif not st.session_state.documents_processed:
    st.info("👈 Please upload and process documents in the sidebar")
else:
    # Query interface
    st.header("💬 Ask Questions")
    
    query = st.text_input(
        "Enter your question:",
        placeholder="e.g., What are the main findings discussed in the documents?",
        help="Ask any question about your uploaded documents"
    )
    
    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        ask_button = st.button("🔍 Ask", type="primary")
    with col2:
        if st.button("🗑️ Clear History"):
            st.session_state.chat_history = []
            st.rerun()
    
    if ask_button and query:
        with st.spinner("Searching documents and generating answer..."):
            # Dynamic retrieval
            retrieved_docs, retrieval_info = st.session_state.rag_system.dynamic_retrieval(query)
            
            # Generate answer
            result = st.session_state.rag_system.generate_answer(query, retrieved_docs, retrieval_info)
            
            # Add to history
            st.session_state.chat_history.append({
                'query': query,
                'result': result
            })
    
    # Display chat history
    if st.session_state.chat_history:
        st.divider()
        
        for i, chat in enumerate(reversed(st.session_state.chat_history)):
            with st.container():
                st.markdown(f"**Question:** {chat['query']}")
                
                # Display answer
                st.markdown("**Answer:**")
                st.write(chat['result']['answer'])
                
                # Display metadata in expandable section
                with st.expander("📊 View Retrieval Details & Sources"):
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Documents Retrieved", chat['result']['retrieval_info'].get('retrieved_count', 0))
                    with col2:
                        confidence = chat['result']['confidence']
                        conf_class = f"confidence-{confidence}" if confidence != 'error' else "confidence-low"
                        st.markdown(f"Confidence: <span class='{conf_class}'>{confidence.upper()}</span>", unsafe_allow_html=True)
                    with col3:
                        avg_sim = chat['result']['retrieval_info'].get('avg_similarity', 0)
                        st.metric("Avg. Similarity", f"{avg_sim:.2f}")
                    
                    # Query analysis
                    st.markdown("**Query Analysis:**")
                    info = chat['result']['retrieval_info']
                    st.json({
                        'Complexity Score': info.get('score', 0),
                        'Word Count': info.get('word_count', 0),
                        'Is Complex': info.get('is_complex', False),
                        'Suggested K': info.get('suggested_k', 0),
                        'Retrieved Count': info.get('retrieved_count', 0)
                    })
                    
                    # Sources used
                    if chat['result']['sources']:
                        st.markdown("**Sources Used:**")
                        for source in chat['result']['sources']:
                            st.markdown(f"""
                            <div class='source-box'>
                            <strong>{source['id']}</strong> - {source['document']}<br>
                            <em>{source['snippet']}</em>
                            </div>
                            """, unsafe_allow_html=True)
                
                st.divider()

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>🏆 Dynamic RAG System with Adaptive Retrieval & Grounded Answers</p>
    <p>Built with Streamlit, LangChain, OpenAI & FAISS</p>
</div>
""", unsafe_allow_html=True)