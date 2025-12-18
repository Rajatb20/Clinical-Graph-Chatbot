import os
import asyncio
import streamlit as st
from dotenv import load_dotenv
from rag import GraphRAG
import pandas as pd
import nest_asyncio

# Apply nest_asyncio to allow nested event loops
nest_asyncio.apply()

# Page configuration
st.set_page_config(
    page_title="Clinical Graph Chatbot",
    page_icon="🏥",
    layout="wide"
)

# Load environment variables
load_dotenv()

# Initialize session state for event loop
if 'event_loop' not in st.session_state:
    st.session_state.event_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(st.session_state.event_loop)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
    }
    .success-message {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        color: #155724;
        margin: 1rem 0;
    }
    .source-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f8f9fa;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("⚙️ Settings")
    sample_size = st.slider("Sample Size", 100, 5000, 1000, 100)
    st.divider()
    st.markdown("### Environment Status")
    
    # Verify required environment variables
    required_vars = ["GOOGLE_API_KEY", "NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD", "NEO4J_DATABASE"]
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        st.error(f"Missing variables: {', '.join(missing_vars)}")
    else:
        st.success("All environment variables are set")

# Main content
st.title("🏥 Clinical Graph Chatbot")
st.markdown("### An AI-powered interface for querying clinical data using GraphRAG")

# Initialize session state
if 'graph_rag' not in st.session_state:
    st.session_state.graph_rag = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Data path
DATA_PATH = "./data"

# Initialize GraphRAG
col1, col2 = st.columns([2, 1])
with col1:
    if st.session_state.graph_rag is None:
        if st.button("🚀 Initialize GraphRAG"):
            with st.spinner("Initializing GraphRAG..."):
                try:
                    st.session_state.graph_rag = GraphRAG(data_path=DATA_PATH, sample_size=sample_size)
                    st.success("GraphRAG initialized successfully!")
                except Exception as e:
                    st.error(f"Error initializing GraphRAG: {str(e)}")

with col2:
    if st.session_state.graph_rag is not None:
        if st.button("🔄 Run Pipeline"):
            with st.spinner("Running GraphRAG pipeline..."):
                try:
                    st.session_state.graph_rag.run_pipeline()
                    st.success("Pipeline completed successfully!")
                except Exception as e:
                    st.error(f"Error running pipeline: {str(e)}")

# Query interface
if st.session_state.graph_rag is not None:
    st.markdown("### 💬 Query Interface")
    
    # Chat interface
    for i, (query, response) in enumerate(st.session_state.chat_history):
        with st.chat_message("user"):
            st.write(query)
        with st.chat_message("assistant"):
            # Handle the response based on its type
            if isinstance(response, dict):
                # Display the main response
                st.write(response.get("response", "No response available"))
                
                # Display source nodes in an expander if available
                source_nodes = response.get("source_nodes", [])
                if source_nodes:
                    with st.expander(f"📚 Sources ({len(source_nodes)} nodes)"):
                        for node in source_nodes:
                            if isinstance(node, dict):
                                # Create a clean display of the node information
                                st.markdown("---")
                                for key, value in node.items():
                                    if key not in ['node_type', 'id_'] and value:
                                        st.markdown(f"**{key.replace('_', ' ').title()}:** {value}")
                
                # Display relationships if available
                if "relationships" in response and response["relationships"]:
                    with st.expander("🔗 Related Information"):
                        for rel in response["relationships"]:
                            st.write(rel)
            else:
                st.write(response)
    
    # Query input
    query = st.text_area("Enter your medical query:", height=100, 
                        placeholder="Example: What are the common diagnoses for patients over 60?")
    
    async def process_query(query_text):
        """Process a query asynchronously"""
        try:
            result = await st.session_state.graph_rag.query(query_text)
            return result
        except Exception as e:
            return {
                "query": query_text,
                "response": f"Error processing query: {str(e)}",
                "source_nodes": [],
                "relationships": []
            }
    
    if st.button("🔍 Submit Query"):
        if query:
            with st.spinner("Processing your query..."):
                try:
                    # Run query using the persistent event loop
                    result = st.session_state.event_loop.run_until_complete(process_query(query))
                    st.session_state.chat_history.append((query, result))
                    
                    # Display latest result
                    with st.chat_message("user"):
                        st.write(query)
                    with st.chat_message("assistant"):
                        if isinstance(result, dict):
                            st.write(result.get("response", "No response available"))
                            source_nodes = result.get("source_nodes", [])
                            if source_nodes:
                                with st.expander(f"📚 Sources ({len(source_nodes)} nodes)"):
                                    for node in source_nodes:
                                        if isinstance(node, dict):
                                            st.markdown("---")
                                            for key, value in node.items():
                                                if key not in ['node_type', 'id_'] and value:
                                                    st.markdown(f"**{key.replace('_', ' ').title()}:** {value}")
                        else:
                            st.write(result)
                                
                except Exception as e:
                    st.error(f"Error processing query: {str(e)}")
        else:
            st.warning("Please enter a query first.")

# Footer
st.divider()
st.markdown("### 📋 About")
st.write("""
This clinical graph chatbot uses GraphRAG technology to provide intelligent responses 
to medical queries by analyzing patient data, diagnoses, and medical records. 
The system maintains context and provides source information for transparency.
""")