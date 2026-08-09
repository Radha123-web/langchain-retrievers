from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()


def mmr_retriever():

    # Sample Documents
    documents = [
        Document(page_content="LangChain makes it easy to work with LLMs."),
        Document(page_content="LangChain is used to build LLM based applications."),
        Document(page_content="Chroma is used to store and search document embeddings."),
        Document(page_content="Embeddings are vector representations of text."),
        Document(page_content="MMR helps you get diverse results when doing similarity search."),
        Document(page_content="LangChain supports Chroma, FAISS, Pinecone, and more."),
    ]

    # Embedding Model
    embedding_model = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-2"
    )

    # Create FAISS Vector Store
    vectorstore = FAISS.from_documents(
        documents=documents,
        embedding=embedding_model
    )

    # MMR Retriever
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 3,
            "lambda_mult": 0.5
        }
    )

    # User Query
    query = input("Enter your query: ")

    # Retrieve Documents
    results = retriever.invoke(query)

    print("\nMMR Retrieval Results\n")

    for i, doc in enumerate(results, start=1):
        print(f"---------- Result {i} ----------")
        print(doc.page_content)
        print()


if __name__ == "__main__":
    mmr_retriever()