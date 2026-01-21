import streamlit as st
import time
import os
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_ollama import ChatOllama
from langchain.chains import RetrievalQA
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
import uuid

# Page Config
st.set_page_config(page_title="Jarvis AI", page_icon="🤖", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #00ff00;
    }
    .stTextInput > div > div > input {
        background-color: #262730;
        color: #ffffff;
    }
    .stChatMessage {
        background-color: #262730;
        border-radius: 10px;
        padding: 10px;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

st.title("🤖 Jarvis AI Assistant (LangChain Powered)")

# --- Configuration ---
PINECONE_API_KEY = "pcsk_5FkSeM_PARBp4i6B8ZWTbB4ofY3gtCU8h8b2n7vXgiN6rzuc21b5W4iznzHV3x62JfbYip"
INDEX_NAME = "jarvis-memory"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
# Set env var for LangChain Pinecone integration
os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY

# --- Initialization ---

@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

@st.cache_resource
def get_pinecone_vectorstore(_embeddings):
    # Initialize Pinecone Client for Index Creation check
    pc = Pinecone(api_key=PINECONE_API_KEY)
    
    existing_indexes = [i.name for i in pc.list_indexes()]
    if INDEX_NAME not in existing_indexes:
        with st.spinner("Initializing Jarvis Memory (Creating Index)..."):
            pc.create_index(
                name=INDEX_NAME,
                dimension=384, 
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )
            time.sleep(2) 
    
    # LangChain Pinecone VectorStore
    return PineconeVectorStore(index_name=INDEX_NAME, embedding=_embeddings)

@st.cache_resource
def get_llm(model_name="llama3"):
    return ChatOllama(model=model_name, temperature=0.7)

# Load Resources
try:
    embeddings = get_embeddings()
    vectorstore = get_pinecone_vectorstore(embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    st.sidebar.success("System Online: LangChain & Memory Ready")
except Exception as e:
    st.error(f"Initialization Error: {e}")
    st.stop()

# --- Knowledge Injection ---
with st.sidebar:
    st.header("🧠 Enterprise Knowledge")
    
    # Hardcoded sentences as requested
    enterprise_knowledge = [
        "The company policy for 2026 is to focus entirely on AI-agent workflows.",
        "Jarvis was originally created by Tony Stark, but this version is built by a brillant developer.",
        "The secret code to the server room is 42-ALPHA-OMEGA."
    ]
    
    if st.button("Upload Enterprise Knowledge"):
        with st.spinner("Ingesting knowledge..."):
            docs = [Document(page_content=sentence, metadata={"source": "hardcoded"}) for sentence in enterprise_knowledge]
            vectorstore.add_documents(docs)
            st.success("Knowledge Ingested Successfully!")

    st.write("---")
    st.header("Settings")
    model_name = st.selectbox("LLM Model", ["llama3", "mistral", "llama2"],0)


# --- Chat Logic ---

llm = get_llm(model_name)

# Create the RetrievalQA Chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input
if prompt := st.chat_input("How can I help you?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        with st.spinner("Thinking..."):
            try:
                # Run the chain
                response = qa_chain.invoke({"query": prompt})
                result = response['result']
                
                # Show source (optional, for debug/demo)
                # sources = [doc.page_content for doc in response['source_documents']]
                
                message_placeholder.markdown(result)
                st.session_state.messages.append({"role": "assistant", "content": result})
            except Exception as e:
                st.error(f"Error: {e}")
