import docx 
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_cohere import CohereEmbeddings 
from langchain_cohere import ChatCohere
from langchain.chains import RetrievalQA
import os
from dotenv import load_dotenv  
load_dotenv()
import streamlit as st

st.title("Word Document Reader")
def read_word(file_path):
    doc=docx.Document(file_path)
    content = ""
    for para in doc.paragraphs:
        content += para.text + "\n"
    return content

def creating_document(content):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=20,
        length_function=len,
        is_separator_regex=False
    )
    return text_splitter.create_documents(texts=[content])

def creat_vector_db(documents, persist_directory="word_vector_db"):
    embeddings = CohereEmbeddings(
        model="embed-english-v3.0",
        cohere_api_key=os.getenv("COHERE_API_KEY")  # ✅ load from env
    )
    vector_db = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    return vector_db

def retrival_function(query, vector_db):
    llm = ChatCohere(
        model="command-r",
        temperature=0,
        cohere_api_key=os.getenv("COHERE_API_KEY")  # ✅ load from env
    )
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )
    result = qa.invoke({"query": query})
    return result["result"], result["source_documents"]

file_path="" #Enter the path to your Word document here
content=read_word(file_path)
documents=creating_document(content)
vector_db= creat_vector_db(documents)

question = st.text_input("Ask a question about the document:")

if question.strip():  # it won’t call Cohere with an empty query.
    answer, sources = retrival_function(question, vector_db)
    st.write("📌 Answer:", answer)