

from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_core.documents import Document

load_dotenv()


def contextual_compression_retriever():

    # Sample documents (mixed-topic paragraphs, only some sentences relevant to the query)
    docs = [
        Document(page_content=(
            """The Grand Canyon is one of the most visited natural wonders in the world.
            Photosynthesis is the process by which green plants convert sunlight into energy.
            Millions of tourists travel to see it every year. The rocks date back millions of years."""
        ), metadata={"source": "Doc1"}),

        Document(page_content=(
            """In medieval Europe, castles were built primarily for defense.
            The chlorophyll in plant cells captures sunlight during photosynthesis.
            Knights wore armor made of metal. Siege weapons were often used to breach castle walls."""
        ), metadata={"source": "Doc2"}),

        Document(page_content=(
            """Basketball was invented by Dr. James Naismith in the late 19th century.
            It was originally played with a soccer ball and peach baskets. NBA is now a global league."""
        ), metadata={"source": "Doc3"}),

        Document(page_content=(
            """The history of cinema began in the late 1800s. Silent films were the earliest form.
            Thomas Edison was among the pioneers. Photosynthesis does not occur in animal cells.
            Modern filmmaking involves complex CGI and sound design."""
        ), metadata={"source": "Doc4"})
    ]

    # Gemini embedding model
    embedding_model = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-2"
    )

    # Create FAISS vector store
    vectorstore = FAISS.from_documents(docs, embedding_model)

    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    # Gemini chat model as the compressor's LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.6-flash",
        
    )
    compressor = LLMChainExtractor.from_llm(llm)

    # Contextual compression retriever
    compression_retriever = ContextualCompressionRetriever(
        base_retriever=base_retriever,
        base_compressor=compressor
    )

    # Query
    query = input("Enter your query: ")
    compressed_results = compression_retriever.invoke(query)

    print("\nContextual Compression Results\n")
    for i, doc in enumerate(compressed_results, start=1):
        print(f"---------- Result {i} ----------")
        print(doc.page_content)
        print()


if __name__ == "__main__":
    contextual_compression_retriever()