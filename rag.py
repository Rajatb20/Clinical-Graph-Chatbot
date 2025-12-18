import os
import pandas as pd
import logging
import dotenv
import nest_asyncio
from typing import List, Dict, Any, Optional

dotenv.load_dotenv()

# LlamaIndex
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.schema import TextNode, NodeWithScore
from llama_index.core.graph_stores import SimpleGraphStore
from llama_index.core.tools import QueryEngineTool, FunctionTool
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.postprocessor import SimilarityPostprocessor

# Neo4j integration
from llama_index.graph_stores.neo4j import Neo4jGraphStore
from llama_index.vector_stores.neo4jvector import Neo4jVectorStore

# Google Gemini
from llama_index.llms.gemini import Gemini
from llama_index.embeddings.gemini import GeminiEmbedding

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Apply nest_asyncio to allow nested event loops (needed for async operations)
nest_asyncio.apply()

# Tool descriptions for better agent routing
TOOL_DESCRIPTIONS = {
    'patient': """Search patient demographics and records. Use for questions about:
        - Patient age, gender, race distributions
        - Patient populations and cohorts
        - Mortality information (date of death)
        - Finding specific patients by ID""",
    'admission': """Search hospital admission records. Use for questions about:
        - Admission types (emergency, elective, urgent)
        - Admission locations and discharge locations
        - Insurance and language information
        - Hospital stay patterns""",
    'diagnosis': """Search diagnosis and ICD codes. Use for questions about:
        - Specific diseases or conditions (by name or ICD code)
        - Diagnoses for specific admissions
        - Disease prevalence and patterns
        - Common diagnoses in the dataset""",
    'medication': """Search medication prescriptions. Use for questions about:
        - Specific drug names and prescriptions
        - Medications prescribed for conditions
        - Drug frequencies and patterns
        - Finding which patients received specific drugs""",
    'component': """Search medication ingredients and components. Use for questions about:
        - Active ingredients in medications
        - Drug compositions
        - Chemical components""",
    'benefit': """Search medication benefits and therapeutic effects. Use for questions about:
        - What conditions a medication treats
        - Therapeutic benefits of drugs
        - Expected outcomes from medications""",
    'side_effect': """Search medication side effects and adverse reactions. Use for questions about:
        - Known side effects of medications
        - Adverse reactions to drugs
        - Safety information about medications""",
    'main': """Comprehensive search across all clinical data. Use for:
        - Complex queries spanning multiple entity types
        - General questions about the clinical database
        - When unsure which specific tool to use""",
    'knowledge_graph': """Advanced graph-based search with relationship traversal. Use for:
        - Finding connections between patients, diagnoses, and medications
        - Multi-hop queries (e.g., 'What medications do patients with X also take?')
        - Understanding treatment patterns and drug-disease relationships"""
}

class GraphRAG:
    def __init__(self, data_path, sample_size=1000):
        """
        Initialize the GraphRAG application.
        
        Args:
            data_path: Path to the directory containing CSV files
            sample_size: Number of rows to sample from each table
        """
        self.data_path = data_path
        self.sample_size = sample_size
        
        # Load environment variables
        self.google_api_key = os.getenv("GOOGLE_API_KEY")
        if not self.google_api_key:
            raise ValueError("Please set the GOOGLE_API_KEY environment variable")
            
        self.neo4j_uri = os.getenv("NEO4J_URI")
        self.neo4j_user = os.getenv("NEO4J_USER")
        self.neo4j_password = os.getenv("NEO4J_PASSWORD")
        self.neo4j_database = os.getenv("NEO4J_DATABASE")
        
        if not all([self.neo4j_uri, self.neo4j_user, self.neo4j_password, self.neo4j_database]):
            raise ValueError("Please set all required Neo4j environment variables")
        
        # Initialize LLM
        self.llm = Gemini(api_key=self.google_api_key)
        
        # Initialize embedding model
        self.embed_model = GeminiEmbedding(model_name="models/embedding-001", api_key=self.google_api_key)
        
        # Update global settings
        Settings.llm = self.llm
        Settings.embed_model = self.embed_model
        Settings.chunk_size = 512
        Settings.chunk_overlap = 50
        
        # Initialize graph and vector stores
        self.graph_store = Neo4jGraphStore(
            username=self.neo4j_user,
            password=self.neo4j_password,
            url=self.neo4j_uri,
            database=self.neo4j_database
        )
        
        self.vector_store = Neo4jVectorStore(
            username=self.neo4j_user,
            password=self.neo4j_password,
            url=self.neo4j_uri,
            database=self.neo4j_database,
            index_name="graphrag_vectorstore",
            embedding_dimension=384,  # Dimension for Gemini embedding-001 model
            hybrid_search=True  # Enable hybrid search for better results
        )
        
        # Storage for data and nodes
        self.dataframes = {}
        self.nodes = {}
        self.indices = {}
        
        # Knowledge graph
        self.kg = SimpleGraphStore()
        
        # Tools and agent
        self.tools = []
        self.agent = None
    
    def ensure_neo4j_indices(self):
        """Create Neo4j indices/constraints if they don't already exist."""
        try:
            with self.graph_store._driver.session(database=self.neo4j_database) as session:
                # Get existing indices
                existing_indices = set()
                for record in session.run("SHOW INDEXES"):
                    if 'labelsOrTypes' in record and record['labelsOrTypes']:
                        for label in record['labelsOrTypes']:
                            existing_indices.add((label, tuple(record['properties'])))
                
                # Define required indices based on your entity types
                required = [
                    ("Patient", ("subject_id",)),
                    ("Diagnosis", ("hadm_id",)),
                    ("Medication", ("medication",)),
                    ("Benefit", ("benefit",)),
                    ("SideEffect", ("side_effect",))  # Changed from Side-effects to SideEffect
                ]
                
                for label, props in required:
                    if (label, props) not in existing_indices:
                        prop_str = ', '.join(f'n.{p}' for p in props)
                        session.run(f"CREATE INDEX IF NOT EXISTS FOR (n:{label}) ON ({prop_str})")
                        logger.info(f"Created index for {label} on {props}")

                # Create vector index for embeddings using the new syntax
                session.run("""
                    CREATE VECTOR INDEX graphrag_vector_index IF NOT EXISTS
                    FOR (n:Entity)
                    ON (n.embedding)
                    OPTIONS {
                        indexConfig: {
                            `vector.dimensions`: 384,
                            `vector.similarity_function`: 'cosine'
                        }
                    }
                """)
                logger.info("Created or verified vector index for embeddings")
                        
        except Exception as e:
            logger.error(f"Error ensuring Neo4j indices: {e}")
            raise
    
    def load_data(self):
        """Load and sample data from CSV files."""
        dataframes = {}
        
        # Get all CSV files in the data path
        csv_files = [f for f in os.listdir(self.data_path) if f == "final_data.csv"]
        
        for file_name in csv_files:
            table_name = file_name.replace('.csv', '')
            file_path = os.path.join(self.data_path, file_name)
            logger.info(f"Loading {table_name} from {file_path}")
            
            try:
                df = pd.read_csv(file_path)
                
                if len(df) > self.sample_size:
                    df = df.sample(self.sample_size, random_state=42)
                    
                dataframes[table_name] = df
                logger.info(f"Loaded {len(df)} rows from {table_name}")
                
            except Exception as e:
                logger.error(f"Error loading {table_name}: {str(e)}")
                
        self.dataframes = dataframes
        return dataframes
    
    def generate_nodes(self):
        """Generate knowledge graph nodes from the dataframes."""
        if 'final_data' not in self.dataframes:
            logger.warning("Final data not found. Please ensure final_data.csv is loaded.")
            return

        main_df = self.dataframes['final_data'].copy()
        
        # Initialize node lists for each type
        patient_nodes = []
        admission_nodes = []
        diagnosis_nodes = []
        medication_nodes = []
        component_nodes = []
        benefit_nodes = []
        side_effect_nodes = []

        # Generate Patient nodes
        unique_patients = main_df[['subject_id', 'gender', 'anchor_age', 'anchor_year', 
                                 'anchor_year_group', 'dod', 'race']].drop_duplicates()
        for _, row in unique_patients.iterrows():
            node_id = f"patient_{row['subject_id']}"
            metadata = {
                'subject_id': row['subject_id'],
                'gender': row['gender'],
                'age': row['anchor_age'],
                'race': row['race'],
                'dod': row['dod'],
                'node_type': 'patient'
            }
            content = f"Patient {row['subject_id']}: {row['gender']}, age {row['anchor_age']}, {row['race']}"
            patient_nodes.append(TextNode(text=content, id_=node_id, metadata=metadata))

        # Generate Admission nodes
        unique_admissions = main_df[['hadm_id', 'subject_id', 'admission_type', 
                                   'admission_location', 'insurance', 'language', 
                                   'marital_status']].drop_duplicates()
        for _, row in unique_admissions.iterrows():
            node_id = f"admission_{row['hadm_id']}"
            metadata = {
                'hadm_id': row['hadm_id'],
                'subject_id': row['subject_id'],
                'admission_type': row['admission_type'],
                'admission_location': row['admission_location'],
                'insurance': row['insurance'],
                'language': row['language'],
                'marital_status': row['marital_status'],
                'node_type': 'admission'
            }
            content = f"Admission {row['hadm_id']}: Type - {row['admission_type']}, Location - {row['admission_location']}"
            admission_nodes.append(TextNode(text=content, id_=node_id, metadata=metadata))

        # Generate Diagnosis nodes
        unique_diagnoses = main_df[['hadm_id', 'icd_code', 'icd_version_y', 
                                  'long_title']].drop_duplicates()
        for _, row in unique_diagnoses.iterrows():
            node_id = f"diagnosis_{row['hadm_id']}_{row['icd_code']}"
            metadata = {
                'hadm_id': row['hadm_id'],
                'icd_code': row['icd_code'],
                'icd_version': row['icd_version_y'],
                'diagnosis': row['long_title'],
                'node_type': 'diagnosis'
            }
            content = f"Diagnosis: {row['long_title']} (ICD: {row['icd_code']})"
            diagnosis_nodes.append(TextNode(text=content, id_=node_id, metadata=metadata))

        # Generate Medication and related nodes
        unique_meds = main_df[main_df['medication'].notna()][
            ['medication', 'ingredients/components', 'benefits', 'side-effects']
        ].drop_duplicates()
        
        for _, row in unique_meds.iterrows():
            # Medication node
            med_id = f"medication_{str(row['medication']).replace(' ', '_').lower()}"
            med_metadata = {
                'medication': row['medication'],
                'node_type': 'medication'
            }
            med_content = f"Medication: {row['medication']}"
            medication_nodes.append(TextNode(text=med_content, id_=med_id, metadata=med_metadata))

            # Component nodes
            if pd.notna(row['ingredients/components']):
                components = str(row['ingredients/components']).split(',')
                for component in components:
                    comp_id = f"component_{component.strip().lower().replace(' ', '_')}"
                    comp_metadata = {
                        'medication': row['medication'],
                        'component': component.strip(),
                        'node_type': 'component'
                    }
                    comp_content = f"Component: {component.strip()} (Medication: {row['medication']})"
                    component_nodes.append(TextNode(text=comp_content, id_=comp_id, metadata=comp_metadata))

            # Benefit nodes
            if pd.notna(row['benefits']):
                benefits = str(row['benefits']).split(',')
                for benefit in benefits:
                    benefit_id = f"benefit_{benefit.strip().lower().replace(' ', '_')}"
                    benefit_metadata = {
                        'medication': row['medication'],
                        'benefit': benefit.strip(),
                        'node_type': 'benefit'
                    }
                    benefit_content = f"Benefit: {benefit.strip()} (Medication: {row['medication']})"
                    benefit_nodes.append(TextNode(text=benefit_content, id_=benefit_id, metadata=benefit_metadata))

            # Side Effect nodes
            if pd.notna(row['side-effects']):
                side_effects = str(row['side-effects']).split(',')
                for side_effect in side_effects:
                    side_effect_id = f"side_effect_{side_effect.strip().lower().replace(' ', '_')}"
                    side_effect_metadata = {
                        'medication': row['medication'],
                        'side_effect': side_effect.strip(),
                        'node_type': 'side_effect'
                    }
                    side_effect_content = f"Side Effect: {side_effect.strip()} (Medication: {row['medication']})"
                    side_effect_nodes.append(TextNode(text=side_effect_content, id_=side_effect_id, metadata=side_effect_metadata))

        # Store all nodes in the class instance
        self.nodes = {
            'patient': patient_nodes,
            'admission': admission_nodes,
            'diagnosis': diagnosis_nodes,
            'medication': medication_nodes,
            'component': component_nodes,
            'benefit': benefit_nodes,
            'side_effect': side_effect_nodes
        }

        logger.info(f"Generated {len(patient_nodes)} patient nodes")
        logger.info(f"Generated {len(admission_nodes)} admission nodes")
        logger.info(f"Generated {len(diagnosis_nodes)} diagnosis nodes")
        logger.info(f"Generated {len(medication_nodes)} medication nodes")
        logger.info(f"Generated {len(component_nodes)} component nodes")
        logger.info(f"Generated {len(benefit_nodes)} benefit nodes")
        logger.info(f"Generated {len(side_effect_nodes)} side effect nodes")
    
    def load_nodes_to_neo4j(self):
        """Load nodes directly into Neo4j database."""
        try:
            with self.graph_store._driver.session(database=self.neo4j_database) as session:
                # First, clear any existing data
                session.run("MATCH (n) DETACH DELETE n")
                logger.info("Cleared existing nodes and relationships from Neo4j")
                
                # Counter for nodes
                counter = 0
                
                # Load nodes for each entity type
                for node_type, nodes in self.nodes.items():
                    logger.info(f"Loading {len(nodes)} {node_type} nodes...")
                    
                    for node in nodes:
                        # Create Cypher parameters from node metadata
                        params = {k: v for k, v in node.metadata.items() if k != 'node_type'}
                        params['id'] = node.id_
                        params['text'] = node.text
                        params['node_type'] = node_type
                        
                        # Create node with Cypher using MERGE for idempotency
                        session.run(
                            f"""
                            MERGE (n:{node_type}:Entity {{id: $id}})
                            SET n += $params, n.text = $text
                            """, 
                            {'id': params['id'], 'params': params, 'text': params['text']}
                        )
                        
                        counter += 1
                        if counter % 100 == 0:
                            logger.info(f"Created {counter} nodes")
                
                logger.info(f"Successfully loaded {counter} nodes to Neo4j")
                return True
                
        except Exception as e:
            logger.error(f"Error loading nodes to Neo4j: {e}")
            logger.exception("Detailed error:")
            return False
    
    def create_relationships(self):
        """Create relationships between nodes in Neo4j."""
        try:
            with self.graph_store._driver.session(database=self.neo4j_database) as session:
                # 1. Patient-has-Admission relationships
                logger.info("Creating Patient-Admission relationships...")
                result = session.run("""
                    MATCH (p:patient), (a:admission)
                    WHERE p.subject_id = a.subject_id
                    MERGE (p)-[r:HAS_ADMISSION]->(a)
                    RETURN count(r) as rel_count
                """)
                logger.info(f"Created {result.single()['rel_count']} Patient-Admission relationships")

                # 2. Patient-has-Diagnosis relationships (through admissions)
                logger.info("Creating Patient-Diagnosis relationships...")
                result = session.run("""
                    MATCH (p:patient)-[:HAS_ADMISSION]->(a:admission)
                    MATCH (d:diagnosis)
                    WHERE d.hadm_id = a.hadm_id
                    MERGE (p)-[r:HAS_DIAGNOSIS]->(d)
                    RETURN count(r) as rel_count
                """)
                logger.info(f"Created {result.single()['rel_count']} Patient-Diagnosis relationships")

                # 3. Patient-takes-Medication relationships
                logger.info("Creating Patient-Medication relationships...")
                result = session.run("""
                    MATCH (p:patient)-[:HAS_ADMISSION]->(a:admission), (m:medication)
                    WHERE a.hadm_id = m.hadm_id
                    MERGE (p)-[r:TAKES_MEDICATION]->(m)
                    RETURN count(r) as rel_count
                """)
                logger.info(f"Created {result.single()['rel_count']} Patient-Medication relationships")

                # 4. Medication-has-Components relationships
                logger.info("Creating Medication-Component relationships...")
                result = session.run("""
                    MATCH (m:medication), (c:component)
                    WHERE m.medication = c.medication
                    MERGE (m)-[r:HAS_COMPONENT]->(c)
                    RETURN count(r) as rel_count
                """)
                logger.info(f"Created {result.single()['rel_count']} Medication-Component relationships")

                # 5. Medication-has-Benefits relationships
                logger.info("Creating Medication-Benefit relationships...")
                result = session.run("""
                    MATCH (m:medication), (b:benefit)
                    WHERE m.medication = b.medication
                    MERGE (m)-[r:HAS_BENEFIT]->(b)
                    RETURN count(r) as rel_count
                """)
                logger.info(f"Created {result.single()['rel_count']} Medication-Benefit relationships")

                # 6. Medication-has-SideEffects relationships
                logger.info("Creating Medication-SideEffect relationships...")
                result = session.run("""
                    MATCH (m:medication), (s:side_effect)
                    WHERE m.medication = s.medication
                    MERGE (m)-[r:HAS_SIDE_EFFECT]->(s)
                    RETURN count(r) as rel_count
                """)
                logger.info(f"Created {result.single()['rel_count']} Medication-SideEffect relationships")

                # 7. Diagnosis-has-Medication relationships
                logger.info("Creating Diagnosis-Medication relationships...")
                result = session.run("""
                    MATCH (d:diagnosis), (m:medication)
                    WHERE d.hadm_id = m.hadm_id
                    MERGE (d)-[r:HAS_MEDICATION]->(m)
                    RETURN count(r) as rel_count
                """)
                logger.info(f"Created {result.single()['rel_count']} Diagnosis-Medication relationships")

                logger.info("Successfully created all relationships in the knowledge graph")
                return True

        except Exception as e:
            logger.error(f"Error creating relationships in Neo4j: {e}")
            logger.exception("Detailed error:")
            return False
    
    def graph_aware_search(self, query: str, entity_type: Optional[str] = None, max_hops: int = 2) -> List[Dict[str, Any]]:
        """
        Perform graph-aware search combining vector similarity with graph traversal.
        
        Args:
            query: Natural language query
            entity_type: Optional filter for specific entity type
            max_hops: Maximum relationship hops to traverse
            
        Returns:
            List of relevant nodes with their graph context
        """
        results = []
        
        try:
            with self.graph_store._driver.session(database=self.neo4j_database) as session:
                # First, get relevant entities via embedding similarity (if vector index exists)
                # Then expand using graph relationships
                
                if entity_type == 'medication' or 'medication' in query.lower() or 'drug' in query.lower():
                    # Find medications and their full context
                    cypher = """
                        MATCH (m:medication)
                        OPTIONAL MATCH (m)-[:HAS_COMPONENT]->(c:component)
                        OPTIONAL MATCH (m)-[:HAS_BENEFIT]->(b:benefit)
                        OPTIONAL MATCH (m)-[:HAS_SIDE_EFFECT]->(s:side_effect)
                        OPTIONAL MATCH (d:diagnosis)-[:HAS_MEDICATION]->(m)
                        RETURN m.medication as medication,
                               collect(DISTINCT c.component) as components,
                               collect(DISTINCT b.benefit) as benefits,
                               collect(DISTINCT s.side_effect) as side_effects,
                               collect(DISTINCT d.diagnosis) as used_for_diagnoses
                        LIMIT 20
                    """
                    result = session.run(cypher)
                    for record in result:
                        results.append({
                            'type': 'medication',
                            'medication': record['medication'],
                            'components': [c for c in record['components'] if c],
                            'benefits': [b for b in record['benefits'] if b],
                            'side_effects': [s for s in record['side_effects'] if s],
                            'used_for': [d for d in record['used_for_diagnoses'] if d]
                        })
                
                elif entity_type == 'diagnosis' or 'diagnos' in query.lower() or 'disease' in query.lower():
                    # Find diagnoses and related treatments
                    cypher = """
                        MATCH (d:diagnosis)
                        OPTIONAL MATCH (d)-[:HAS_MEDICATION]->(m:medication)
                        OPTIONAL MATCH (p:patient)-[:HAS_DIAGNOSIS]->(d)
                        RETURN d.diagnosis as diagnosis,
                               d.icd_code as icd_code,
                               collect(DISTINCT m.medication) as medications,
                               count(DISTINCT p) as patient_count
                        LIMIT 20
                    """
                    result = session.run(cypher)
                    for record in result:
                        results.append({
                            'type': 'diagnosis',
                            'diagnosis': record['diagnosis'],
                            'icd_code': record['icd_code'],
                            'medications': [m for m in record['medications'] if m],
                            'patient_count': record['patient_count']
                        })
                
                elif entity_type == 'patient' or 'patient' in query.lower():
                    # Find patients with their full clinical history
                    cypher = """
                        MATCH (p:patient)
                        OPTIONAL MATCH (p)-[:HAS_DIAGNOSIS]->(d:diagnosis)
                        OPTIONAL MATCH (p)-[:HAS_ADMISSION]->(a:admission)
                        RETURN p.subject_id as patient_id,
                               p.gender as gender,
                               p.age as age,
                               p.race as race,
                               collect(DISTINCT d.diagnosis) as diagnoses,
                               collect(DISTINCT a.admission_type) as admission_types
                        LIMIT 20
                    """
                    result = session.run(cypher)
                    for record in result:
                        results.append({
                            'type': 'patient',
                            'patient_id': record['patient_id'],
                            'gender': record['gender'],
                            'age': record['age'],
                            'race': record['race'],
                            'diagnoses': [d for d in record['diagnoses'] if d][:5],
                            'admission_types': [a for a in record['admission_types'] if a]
                        })
                
                else:
                    # General graph exploration - find connected components
                    cypher = """
                        MATCH (n:Entity)
                        OPTIONAL MATCH (n)-[r]->(m)
                        RETURN labels(n) as node_labels,
                               n.text as text,
                               type(r) as relationship,
                               labels(m) as connected_labels
                        LIMIT 30
                    """
                    result = session.run(cypher)
                    for record in result:
                        results.append({
                            'type': record['node_labels'][0] if record['node_labels'] else 'unknown',
                            'text': record['text'],
                            'relationship': record['relationship'],
                            'connected_to': record['connected_labels']
                        })
                
                logger.info(f"Graph-aware search returned {len(results)} results")
                
        except Exception as e:
            logger.error(f"Error in graph-aware search: {e}")
        
        return results
    
    def rerank_results(self, query: str, results: List[Dict[str, Any]], top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Rerank search results using Gemini LLM for improved relevance.
        
        Args:
            query: Original query
            results: List of search results to rerank
            top_k: Number of top results to return
            
        Returns:
            Reranked list of results
        """
        if not results or len(results) <= 1:
            return results
        
        try:
            # Format results for LLM reranking
            results_text = "\n".join([
                f"{i+1}. {str(r)}" for i, r in enumerate(results[:20])
            ])
            
            rerank_prompt = f"""Given this query: "{query}"
            
And these search results:
{results_text}

Return ONLY the numbers of the most relevant results in order of relevance, separated by commas.
Example response: 3,1,5,2

Most relevant result numbers:"""
            
            response = self.llm.complete(rerank_prompt)
            
            # Parse the response to get ordered indices
            try:
                indices = [int(x.strip()) - 1 for x in str(response).split(',') if x.strip().isdigit()]
                # Filter valid indices and reorder
                reranked = []
                seen = set()
                for idx in indices:
                    if 0 <= idx < len(results) and idx not in seen:
                        reranked.append(results[idx])
                        seen.add(idx)
                
                # Add remaining results not in reranked list
                for i, r in enumerate(results):
                    if i not in seen:
                        reranked.append(r)
                
                return reranked[:top_k]
            except:
                # If parsing fails, return original order
                return results[:top_k]
                
        except Exception as e:
            logger.warning(f"Reranking failed, returning original order: {e}")
            return results[:top_k]
    
    def build_indices(self):
        """Create vector indices for each node type."""
        logger.info("Building vector indices for search...")
        
        # Combine all nodes for a comprehensive index
        all_nodes = []
        for node_list in self.nodes.values():
            all_nodes.extend(node_list)
        
        if all_nodes:
            # Create a single comprehensive index
            main_index = VectorStoreIndex(
                nodes=all_nodes,
                vector_store=self.vector_store,
                graph_store=self.graph_store
            )
            self.indices['main'] = main_index
            
            # Create separate indices for each node type
            for node_type, nodes in self.nodes.items():
                type_index = VectorStoreIndex(
                    nodes=nodes,
                    vector_store=self.vector_store,
                    graph_store=self.graph_store
                )
                self.indices[node_type] = type_index
            
            logger.info(f"Built {len(self.indices)} vector indices")
        else:
            logger.warning("No nodes available to build indices")
    
    def build_query_tools(self):
        """Build query tools for each index with improved descriptions."""
        tools = []
        
        # Create a tool for each index with specific descriptions
        for index_name, index in self.indices.items():
            # Get description from TOOL_DESCRIPTIONS or use default
            description = TOOL_DESCRIPTIONS.get(
                index_name, 
                f"Tool for querying {index_name} data in the clinical database."
            )
            
            query_engine = index.as_query_engine(
                similarity_top_k=10,
                response_mode="tree_summarize",
                vector_store_query_mode="hybrid",
                structured_answer_filtering=True
            )
            
            tool = QueryEngineTool.from_defaults(
                query_engine=query_engine,
                name=f"{index_name}_tool",
                description=description
            )
            tools.append(tool)
        
        # Create a comprehensive knowledge graph tool with hybrid + reranking
        if 'main' in self.indices:
            graph_query_engine = self.indices['main'].as_query_engine(
                response_mode="tree_summarize",
                include_text=True,
                similarity_top_k=15,
                vector_store_query_mode="hybrid",
                structured_answer_filtering=True,
                hybrid_search_kwargs={
                    "alpha": 0.5, 
                    "use_hybrid_reranking": True
                }
            )
            
            graph_tool = QueryEngineTool.from_defaults(
                query_engine=graph_query_engine,
                name="knowledge_graph_tool",
                description=TOOL_DESCRIPTIONS.get('knowledge_graph')
            )
            tools.append(graph_tool)
        
        # Add graph-aware search as a function tool
        def graph_search_fn(query: str, entity_type: str = None) -> str:
            """Search the knowledge graph with relationship traversal."""
            results = self.graph_aware_search(query, entity_type)
            if not results:
                return "No results found in the knowledge graph."
            
            # Rerank results using Gemini
            reranked = self.rerank_results(query, results, top_k=5)
            
            # Format results as readable text
            formatted = []
            for r in reranked:
                if r.get('type') == 'medication':
                    formatted.append(
                        f"Medication: {r.get('medication')}\n"
                        f"  - Components: {', '.join(r.get('components', [])[:3]) or 'N/A'}\n"
                        f"  - Benefits: {', '.join(r.get('benefits', [])[:3]) or 'N/A'}\n"
                        f"  - Side Effects: {', '.join(r.get('side_effects', [])[:3]) or 'N/A'}\n"
                        f"  - Used for: {', '.join(r.get('used_for', [])[:3]) or 'N/A'}"
                    )
                elif r.get('type') == 'diagnosis':
                    formatted.append(
                        f"Diagnosis: {r.get('diagnosis')} (ICD: {r.get('icd_code')})\n"
                        f"  - Medications: {', '.join(r.get('medications', [])[:5]) or 'N/A'}\n"
                        f"  - Patient count: {r.get('patient_count', 'N/A')}"
                    )
                elif r.get('type') == 'patient':
                    formatted.append(
                        f"Patient {r.get('patient_id')}: {r.get('gender')}, age {r.get('age')}, {r.get('race')}\n"
                        f"  - Diagnoses: {', '.join(r.get('diagnoses', [])[:3]) or 'N/A'}"
                    )
                else:
                    formatted.append(str(r))
            
            return "\n\n".join(formatted)
        
        graph_search_tool = FunctionTool.from_defaults(
            fn=graph_search_fn,
            name="graph_traversal_tool",
            description="""Advanced graph traversal tool for finding relationships between entities.
                Use when you need to:
                - Find all medications for a diagnosis and their side effects
                - Trace patient treatment histories
                - Discover drug-disease-symptom connections
                - Answer multi-hop relationship questions"""
        )
        tools.append(graph_search_tool)
        
        self.tools = tools
        logger.info(f"Built {len(tools)} query tools (including graph traversal)")
        return tools
    
    def build_agent(self):
        """Build an agent using the query tools and Gemini LLM."""
        if not self.tools:
            self.build_query_tools()

        system_prompt = """You are a medical knowledge assistant with access to a clinical database.
        IMPORTANT: Always respond in natural language, NEVER show code or technical details.
        
        Your responses must:
        1. Be in clear, natural language suitable for medical professionals
        2. Include supporting evidence from the knowledge graph when available
        3. Provide relevant clinical context
        4. For patient data: include relevant demographics and statistics
        
        If you can't find specific information in the knowledge graph:
        1. Clearly state that the information isn't in the database
        2. Provide general medical knowledge if relevant only if user wants.
        3. Suggest what additional information might be helpful
        
        Format your responses as:
        
        [Main Answer]
        Direct response to the query.
        
        [Supporting Evidence]
        Evidence from the knowledge graph like nodes and relationships from knowledge graph,
        in plain language and not in JSON format. You can use bullet points or paragraphs.
        
        [Additional Context]
        Related medical information or caveats that might be relevant to the query.
        """

        self.agent = FunctionAgent(
            tools=self.tools,
            llm=self.llm,
            system_prompt=system_prompt,
            verbose=True,
            max_iterations=3
        )
        
        logger.info("Built FunctionAgent with query tools and Gemini LLM")
        return self.agent

    async def query(self, query_text):
        """Use the agent to answer a query using the knowledge graph."""
        if self.agent is None:
            raise RuntimeError("Agent not initialized. Call build_agent() first.")

        try:
            logger.info(f"Querying agent with: {query_text}")
            response = await self.agent.run(query_text)
            
            # Process the response to ensure natural language output
            response_text = str(response)
            if "```" in response_text:  # Remove any code blocks
                response_text = "I found some information about your query, but let me explain it in plain language:\n\n" + \
                              response_text.replace("```python", "").replace("```", "").strip()
            
            # Extract and format response
            result = {
                "query": query_text,
                "response": response_text,
                "source_nodes": []
            }
            
            # Extract source nodes if available
            if hasattr(response, "source_nodes"):
                result["source_nodes"] = [
                    {k: v for k, v in n.node.metadata.items() if not k.startswith('_')} 
                    for n in response.source_nodes
                ]
            
            return result
            
        except Exception as e:
            logger.error(f"Error during agent query: {str(e)}")
            return {
                "query": query_text,
                "response": "I apologize, but I encountered an error while processing your query. " + \
                           "Could you please rephrase your question or be more specific?",
                "source_nodes": []
            }
    
    def run_pipeline(self):
        """Run the complete GraphRAG pipeline."""
        logger.info("Starting GraphRAG pipeline")

        # Check if database already has data
        try:
            with self.graph_store._driver.session(database=self.neo4j_database) as session:
                result = session.run("MATCH (n) RETURN count(n) > 0 AS hasNodes")
                has_nodes = result.single()["hasNodes"]

            if has_nodes:
                logger.info("Existing data found in Neo4j. Skipping data loading steps.")
                # Only build query tools and agent
                self.build_query_tools()
                self.build_agent()
                logger.info("GraphRAG pipeline completed (used existing data).")
                return self
        except Exception as e:
            logger.warning(f"Error checking Neo4j: {e}. Proceeding with full pipeline.")

        # Set up Neo4j indices
        self.ensure_neo4j_indices()
        
        # Load data
        logger.info("Loading data...")
        self.load_data()
        
        # Generate nodes
        logger.info("Generating knowledge graph nodes...")
        self.generate_nodes()
        
        # Load nodes to Neo4j
        logger.info("Loading nodes to Neo4j...")
        node_loading_success = self.load_nodes_to_neo4j()
        if not node_loading_success:
            raise RuntimeError("Failed to load nodes to Neo4j")
            
        # Create relationships
        logger.info("Creating relationships...")
        self.create_relationships()
        
        # Build indices
        logger.info("Building vector indices...")
        self.build_indices()
        
        # Build query tools
        logger.info("Building query tools...")
        self.build_query_tools()
        
        # Build agent
        logger.info("Building agent...")
        self.build_agent()
        
        logger.info("GraphRAG pipeline completed successfully")
        return self


# # Example usage
# if __name__ == "__main__":
#     import asyncio
    
#     # Create and initialize GraphRAG
#     data_path = "./data"  # Path to your data files
#     app = GraphRAG(data_path=data_path, sample_size=1000)
    
#     # Run the full pipeline
#     app.run_pipeline()
    
#     # Example query
#     async def run_query():
#         query = "What information can you tell me about this dataset?"
#         result = await app.query(query)
#         print(f"Query: {result['query']}")
#         print(f"Response: {result['response']}")
#         print(f"Sources: {len(result['source_nodes'])} source nodes found")
    
#     # Run the async query
#     asyncio.run(run_query())