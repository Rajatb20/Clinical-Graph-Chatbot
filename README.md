# Clinical Graph RAG Chatbot

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![Neo4j](https://img.shields.io/badge/Neo4j-5.0+-green.svg)](https://neo4j.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A knowledge graph-based Retrieval-Augmented Generation (RAG) application for querying clinical data using Google Gemini and Neo4j.

## ✨ Features

- **Knowledge Graph RAG**: Combines vector embeddings with graph relationships for context-aware responses
- **Hybrid Search**: Vector similarity + full-text search for accurate results
- **Agentic Query Processing**: Function-calling agents route queries to optimal tools
- **Interactive UI**: Streamlit-based interface for easy interaction
- **Neo4j Integration**: Visualize and query the knowledge graph directly

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- Neo4j database (5.0+)
- Google API key for Gemini

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/clinical-graph-chatbot.git
   cd clinical-graph-chatbot
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env with your credentials
   ```

5. **Run the application**
   ```bash
   streamlit run streamlit_ui.py
   ```

6. **Open browser** at http://localhost:8501

### Docker Deployment

```bash
# Copy environment file
cp .env.example .env
# Edit .env with your credentials

# Start the full stack (app + Neo4j)
docker-compose up -d

# Access the application
# Streamlit UI: http://localhost:8501
# Neo4j Browser: http://localhost:7474
```

## 📁 Project Structure

```
clinical-graph-chatbot/
├── main.py              # CLI entry point
├── rag.py               # Core GraphRAG implementation
├── streamlit_ui.py      # Streamlit web interface
├── requirements.txt     # Python dependencies
├── Dockerfile           # Container configuration
├── docker-compose.yml   # Full stack deployment
├── .env.example         # Environment template
└── data/                # Clinical data directory (not tracked)
```

## ⚙️ Configuration

Create a `.env` file with the following variables:

| Variable | Description | Example |
|----------|-------------|---------|
| `GOOGLE_API_KEY` | Google Gemini API key | `your_api_key` |
| `NEO4J_URI` | Neo4j connection URI | `bolt://localhost:7687` |
| `NEO4J_USER` | Neo4j username | `neo4j` |
| `NEO4J_PASSWORD` | Neo4j password | `your_password` |
| `NEO4J_DATABASE` | Neo4j database name | `neo4j` |

## 📊 Data Format

The application expects a `final_data.csv` file in the `data/` directory with columns including:
- `subject_id`, `gender`, `anchor_age` - Patient demographics
- `hadm_id`, `admission_type` - Admission info
- `icd_code`, `long_title` - Diagnosis codes
- `medication`, `ingredients/components`, `benefits`, `side-effects` - Medication data

## 💡 Example Queries

- "What medications are commonly prescribed for pneumonia?"
- "Find patients who received both antibiotics and steroids"
- "What are the side effects of Vancomycin?"
- "Which medications are frequently prescribed together for heart failure?"

## 🔧 Development

```bash
# Run CLI mode
python main.py

# Run Streamlit in development mode
streamlit run streamlit_ui.py --server.runOnSave true
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [MIMIC-IV](https://mimic.mit.edu/) - Clinical database
- [LlamaIndex](https://www.llamaindex.ai/) - RAG framework
- [Neo4j](https://neo4j.com/) - Graph database
- [Google Gemini](https://ai.google.dev/) - LLM provider
