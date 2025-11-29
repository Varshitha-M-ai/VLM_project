# MCP Tool: rag_retrieve
name = "rag_retrieve"
description = "Retrieve pathology text using RAG"

def run_rag(query):
    from backend.utils.rag import RAGRetriever
    retriever = RAGRetriever()
    return retriever.retrieve(query)
