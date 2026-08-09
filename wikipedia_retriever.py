
from langchain_community.retrievers import WikipediaRetriever


def wikipedia_retriever():

    # Create Retriever
    retriever = WikipediaRetriever(
        top_k_results=2,
        lang="en"
    )

    # User Query
    query = input("Enter your query: ")

    # Retrieve Documents
    docs = retriever.invoke(query)

    # Display Results
    print("\nRetrieved Documents:\n")

    for i, doc in enumerate(docs, start=1):
        print(f"---------- Result {i} ----------")
        print(doc.page_content)
        print()


if __name__ == "__main__":
    wikipedia_retriever()
