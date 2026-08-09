from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()


def vectorstore_retriever():

    # Sample Documents
    documents = [
        Document(page_content="LangChain helps developers build LLM applications easily."),
        Document(page_content="Chroma is a vector database optimized for LLM-based search."),
        Document(page_content="Embeddings convert text into high-dimensional vectors."),
        Document(page_content="Google Gemini provides powerful embedding models.")
    ]

    # Embedding Model
    embedding_model = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-2"
    )

    # Create Vector Store
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        collection_name="my_collection"
    )

    # Convert into Retriever
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 2}
    )

    # User Query
    query = input("Enter your query: ")

    # Retrieve Documents
    results = retriever.invoke(query)

    print("\nRetriever Results\n")

    for i, doc in enumerate(results, start=1):
        print(f"---------- Result {i} ----------")
        print(doc.page_content)
        print()

    print("=" * 60)

    # Similarity Search
    similarity_results = vectorstore.similarity_search(query, k=2)

    print("\nSimilarity Search Results\n")

    for i, doc in enumerate(similarity_results, start=1):
        print(f"---------- Result {i} ----------")
        print(doc.page_content)
        print()


if __name__ == "__main__":
    vectorstore_retriever()