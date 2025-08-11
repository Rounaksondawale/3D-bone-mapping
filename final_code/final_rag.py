from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
import json

def get_api_key(path):

    with open(path, "r") as f:
        creds = json.load(f)

    return creds['api_key']

def get_input(path):

    input = ""
    with open(path, "r") as f:
        data = json.load(f)

    for key, value in data.items():
        input += str(key) + "-" + str(value) + " | "

    return input

def get_embb_model():

    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def get_llm(api_key):

    llm = ChatGroq(api_key=api_key, model="llama3-70b-8192")
    return llm

def get_context(input, embedding_model):

    retriever = Chroma(
        persist_directory="ulna_chroma_db",
        embedding_function=embedding_model
    ).as_retriever()

    docs = retriever.invoke(input)
    context = "\n".join([doc.page_content for doc in docs])

    return context

def main():

    api_path = "creds.json"
    api_key = get_api_key(api_path)

    llm = get_llm(api_key)
    embedding_model = get_embb_model()

    input_path = "input.json"
    input = get_input(input_path)

    context = get_context(input, embedding_model)
    response = llm.invoke("hi").content.strip()
    print(response)

if __name__ == "__main__":
    main()