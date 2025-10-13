import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import CSVLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA

# Load environment variables (make sure OPENAI_API_KEY is set in .env)
load_dotenv()
import os
print(os.getcwd())
# 3️⃣ Create embeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
#file_path="faqs.csv"
file_path="example.pdf"
def create_vector_db():
    # 1️⃣ Load CSV file (your FAQ data)
   # loader = CSVLoader(file_path=file_path, source_column="prompt")

    loader = PyPDFLoader(
        file_path="example.pdf",
       # extract_images=True,
        # headers = None
         extraction_mode = "plain",
        # extraction_kwargs = None,
    )

    documents = loader.load()
    print(documents)
    # 2️⃣ Split text (optional if documents are small)
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    docs = splitter.split_documents(documents)
    # 4️⃣ Build vector database (FAISS)
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local("faiss_index")

def get_qa_chain():
    vector_db=FAISS.load_local("faiss_index",embeddings,allow_dangerous_deserialization=True)
    # 5️⃣ Create retriever
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    # 6️⃣ Initialize OpenAI model
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    # 7️⃣ Build RetrievalQA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )
    return qa_chain
