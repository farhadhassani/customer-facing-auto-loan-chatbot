import json
import logging
import numpy as np
from pathlib import Path
from typing import List, Dict, Any

try:
    from sentence_transformers import SentenceTransformer
    import faiss
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False

logger = logging.getLogger(__name__)

class RAGEngine:
    """
    Retrieval Augmented Generation Engine
    Uses sentence-transformers for embeddings and FAISS for efficient similarity search.
    """
    
    def __init__(self, knowledge_base_path: str, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize the RAG engine.
        
        Args:
            knowledge_base_path: Path to the JSON knowledge base file.
            model_name: Name of the sentence-transformer model to use.
        """
        self.knowledge_base_path = Path(knowledge_base_path)
        self.model_name = model_name
        self.documents = []
        self.index = None
        self.model = None
        self.is_ready = False
        
        if not RAG_AVAILABLE:
            logger.warning("RAG dependencies not found. RAG features will be disabled.")
            return

        try:
            self._load_knowledge_base()
            self._initialize_model_and_index()
            self.is_ready = True
            logger.info("✅ RAG Engine initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize RAG Engine: {e}", exc_info=True)

    def _load_knowledge_base(self):
        """Load documents from the JSON knowledge base."""
        if not self.knowledge_base_path.exists():
            raise FileNotFoundError(f"Knowledge base not found at {self.knowledge_base_path}")
            
        with open(self.knowledge_base_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        if not isinstance(data, list):
            raise ValueError("Knowledge base must be a JSON list of documents")
            
        self.documents = data
        logger.info(f"Loaded {len(self.documents)} documents from knowledge base")

    def _initialize_model_and_index(self):
        """Initialize the embedding model and FAISS index."""
        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        
        # Create embeddings for all documents
        texts = [f"{doc['topic']}: {doc['content']}" for doc in self.documents]
        embeddings = self.model.encode(texts)
        
        # Initialize FAISS index
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype('float32'))
        logger.info(f"Created FAISS index with {self.index.ntotal} vectors")

    def retrieve(self, query: str, k: int = 2) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a given query.
        
        Args:
            query: The user's query string.
            k: Number of documents to retrieve.
            
        Returns:
            List of relevant document dictionaries.
        """
        if not self.is_ready:
            return []
            
        try:
            # Encode query
            query_vector = self.model.encode([query]).astype('float32')
            
            # Search index
            distances, indices = self.index.search(query_vector, k)
            
            results = []
            for i, idx in enumerate(indices[0]):
                if idx != -1 and idx < len(self.documents):
                    doc = self.documents[idx]
                    # Add score (distance) for debugging/filtering if needed
                    # Lower distance = better match
                    doc_with_score = doc.copy()
                    doc_with_score['score'] = float(distances[0][i])
                    results.append(doc_with_score)
                    
            return results
            
        except Exception as e:
            logger.error(f"Error during retrieval: {e}", exc_info=True)
            return []

    def format_context(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        """Format retrieved documents into a context string for the LLM."""
        if not retrieved_docs:
            return ""
            
        context_parts = ["Here is some relevant information to help answer the question:"]
        for doc in retrieved_docs:
            context_parts.append(f"- {doc['topic']}: {doc['content']}")
            
        return "\n".join(context_parts)
