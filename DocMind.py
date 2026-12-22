## Step 0: import all required classes and packages
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_ollama.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain


import streamlit as st
import os

st.set_page_config(
    page_title="DocMind",
    page_icon="📄"
)

st.title("📄 DocMind- AI-Powered PDF Chatbot")

st.write("Upload your PDF and ask questions about it.")

# PDF File Upload
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

# Create folder if it doesn't exist
UPLOAD_DIR = "uploaded_pdfs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

if uploaded_file is not None:

    # Save uploaded file locally
    file_path = os.path.join(
        UPLOAD_DIR,
        uploaded_file.name
    )

    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("PDF uploaded successfully!")


    ## Step 1: Loading Documents
    pdf_loader = PyMuPDFLoader(file_path)
    pdf_doc = pdf_loader.load()

    ## Step 2: Creating Document chunks
    text_splitter = RecursiveCharacterTextSplitter(separators=['\n\n', '\n', ' ', ''], chunk_size = 1000, chunk_overlap = 200)
    splitted_docs = text_splitter.split_documents(pdf_doc)

    ## Step 3: creating embedding model
    embedding_model = OllamaEmbeddings(model='embeddinggemma')

    ## Step 4: creating vector db
    db = Chroma.from_documents(
        documents = splitted_docs,
        embedding = embedding_model,
        collection_name = "documents",
        persist_directory = "./complete_rag_db"
    )

    doc_retriever = db.as_retriever(
        search_kwargs={"k": 3}
    )

    ## Step 5: Creating LLM
    llm = ChatOllama(model = "llama3.2")

    prompt = ChatPromptTemplate.from_template(
        """
        Answer the following question based on the provided context only.
        If answer in not in the provided context, then reply as 'Sorry, topic provide in not found in the document'.

        <context>
            {context}
        </context>
        <question>
            {input}
        </question>
    """
    )

    ## Step 6: Creating document chain
    # Normally we give context manually, but document chain takes all the page_content and pass it to prompt as a string
    document_chain = create_stuff_documents_chain(llm, prompt)

    # response = document_chain.invoke({
    #     "context" : splitted_docs,
    #     "input" : "what is cyber security"
    # })

    # print(response)

    ## Step 7: creating retrieval chain
    # usually we get k similar documents from retriver and we pass manually to the document chain.
    # now we can directly integrate retriverto fetch similar documents that will be provided as context

    retrieval_chain = create_retrieval_chain(doc_retriever, document_chain)

    input = st.text_input("Ask a question from the pdf you have uploaded...")
    final_answer = retrieval_chain.invoke({"input" : input})['answer']

    st.write(final_answer)