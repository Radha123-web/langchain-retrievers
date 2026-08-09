from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

load_dotenv()


def multiquery_retriever():

    # Sample Documents
    documents = [
        Document(page_content="Regular walking boosts heart health and can reduce symptoms of depression."),
        Document(page_content="Consuming leafy greens and fruits helps improve longevity."),
        Document(page_content="Deep sleep is crucial for cellular repair and emotional regulation."),
        Document(page_content="Mindfulness and controlled breathing lower stress and improve mental clarity."),
        Document(page_content="Drinking enough water helps maintain metabolism and energy."),
        Document(page_content="Solar energy systems reduce electricity costs."),
        Document(page_content="Python is a powerful programming language."),
        Document(page_content="Photosynthesis converts sunlight into energy."),
        Document(page_content="The FIFA World Cup is one of the biggest sporting events."),
        Document(page_content="Black holes have extremely strong gravitational force."),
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

    # Gemini Chat Model
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.6-flash",
        temperature=0
    )

    # MultiQuery Retriever
    retriever = MultiQueryRetriever.from_llm(
        retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
        llm=llm
    )

    # User Query
    query = input("Enter your query: ")

    # Retrieve Documents
    results = retriever.invoke(query)

    print("\nMultiQuery Retrieval Results\n")

    for i, doc in enumerate(results, start=1):
        print(f"---------- Result {i} ----------")
        print(doc.page_content)
        print()


if __name__ == "__main__":
    multiquery_retriever()