from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from qdrant_setup import get_qdrant_store
import os
from typing import TypedDict, Optional

class GraphState(TypedDict):
    question: str
    response: str

def build_rag_agent(retriever: Optional[object] = None):
    retriever = retriever or get_qdrant_store().as_retriever()
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), api_key=os.getenv("OPENAI_API_KEY"))
    
    prompt = ChatPromptTemplate.from_template(
        """
        Answer the question based on the following context:
        
        Context: {context}
        
        Question: {question}
        
        Answer:
        """
    )

    output_parser = StrOutputParser()

    def query_node(state):
        question = state["question"]
        docs = retriever.invoke(question)
        context = "\n\n".join([doc.page_content for doc in docs])
        chain = prompt | llm | output_parser
        result = chain.invoke({"context": context, "question": question})
        return {"response": result}

    builder = StateGraph(GraphState)
    builder.add_node("rag_query", query_node)
    builder.set_entry_point("rag_query")
    builder.set_finish_point("rag_query")

    app = builder.compile()
    return app
