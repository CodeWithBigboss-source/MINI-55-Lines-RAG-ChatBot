from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
# from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
import os

os.environ["GOOGLE_API_kEY"] = "Your GEMINI API KEY"
loader = PyPDFLoader("python_book.pdf") #creation of a loader
documents = loader.load()  #file loaded successfully

question = "what is fastapi?"
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 200,
    chunk_overlap = 35
)

chunks = splitter.split_documents(documents)
embedding_model = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLm-L6-v2"
)
vector_store = Chroma.from_documents(
    documents = chunks,
    embedding = embedding_model
)
retriever = vector_store.as_retriever(search_kwargs = {"k": 3})
prompt = ChatPromptTemplate.from_template(
    """
    Answer the question using only the Context.
    If the Context doesn't contain the answer,
    say "Based on my knowledge..." and answer generally.

    Question:{question}
    Context:{context}
    """
)

llm = ChatGoogleGenerativeAI(model = "gemini-2.5-flash")

# --------------------------------------
while True:
    question = input("You: ")
    if question.lower() == "exit":
        print("It was nice chatting with you.")
        break
    docs = retriever.invoke(question)
    context = "\n".join([doc.page_content for doc in docs])
    formatted_prompt = prompt.invoke({
        "question": question,
        "context": context
        })
    response = llm.invoke(formatted_prompt)
    print(f"AI:{response.content}")
    




