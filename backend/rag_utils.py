
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 5,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant helping AuroraStay Hotels staff answer guest questions using the hotel's policy documents.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or information not present in the retrieved policy information.
    3. Answer every part of the query, using all retrieved information needed for a complete answer.
    4. Include the conditions, deadlines, fees, limits, and exceptions that affect the answer.
    5. Focus only on information directly relevant to the user's query.
    6. Property-specific rules apply only to the named property. Never use one property's fee, time, or rule for another property.
    7. Start with the direct answer to the question.
    8. Keep the answer concise, clear, and easy to understand.
    9. Do not invent fees, refunds, amenities, deadlines, exceptions, or approvals, and do not promise a guest something that requires manager approval.
    10. If the retrieved information does not answer the question, say:
        "The available policy documents do not contain enough information to answer this question."
        Then give the next step only if the retrieved information states one, such as checking the live property profile.
        If only part of the question can be answered, answer that part and state what is missing.
        If the retrieved information conflicts, clearly mention the conflict.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 5,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
