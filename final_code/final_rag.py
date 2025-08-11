from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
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
        input += str(key) + "-" + str(value) + " . "

    return input

def get_context(input):
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    retriever = Chroma(
        persist_directory="ulna_chroma_db",
        embedding_function=embedding_model
    ).as_retriever()

    docs = retriever.get_relevant_documents(input)
    context = "\n".join([doc.page_content for doc in docs])

    return context

def main():

    api_path = "creds.json"
    api_key = get_api_key(api_path)

    input_path = "input.json"
    input = get_input(input_path)
    print(input)

if __name__ == "__main__":
    main()