import os
import asyncio
from dotenv import load_dotenv
from rag import GraphRAG

# Load environment variables
load_dotenv()

# Verify required environment variables
required_vars = ["GOOGLE_API_KEY", "NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD", "NEO4J_DATABASE"]
missing_vars = [var for var in required_vars if not os.getenv(var)]

if missing_vars:
    print(f"Error: Missing required environment variables: {', '.join(missing_vars)}")
    print("Please set these in your .env file")
    exit(1)

# Specify the path to your CSV data files
DATA_PATH = "./data"  # Change this to your actual data directory

async def main():
    # Create GraphRAG instance
    print("Initializing GraphRAG...")
    graph_rag = GraphRAG(data_path=DATA_PATH, sample_size=1000)
    
    # Run the full pipeline (load data, create nodes, build indices, etc.)
    print("Running GraphRAG pipeline...")
    graph_rag.run_pipeline()
    
    # Interactive query loop
    print("\n=== GraphRAG Query Interface ===")
    print("Type 'exit' to quit")
    
    while True:
        query = input("\nEnter your query: ")
        if query.lower() in ["exit", "quit", "q"]:
            break
            
        print("Processing query...")
        result = await graph_rag.query(query)
        
        print("\n--- Response ---")
        print(result["response"])
        print(f"\n(Found {len(result['source_nodes'])} source nodes)")

if __name__ == "__main__":
    asyncio.run(main())