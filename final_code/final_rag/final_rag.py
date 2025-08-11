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

def build_prompt(context, input_data):
    prompt_template = f"""
You are a medical reasoning assistant that predicts the likelihood of damage to specific forearm blood vessels and nerves.

### Context:
{context}

### Input Data:
{input_data}

### Task:
Using the provided context and input data, assess the likelihood (between 0.0 and 1.0) of damage to each of the following structures. 
Return your answer ONLY as a valid JSON object with these keys:
- radial_artery_damage_chance
- ulnar_artery_damage_chance
- anterior_interosseous_artery_damage_chance
- posterior_interosseous_artery_damage_chance
- cephalic_vein_damage_chance
- basilic_vein_damage_chance
- median_cubital_vein_damage_chance
- median_antebrachial_vein_damage_chance
- radial_veins_damage_chance
- ulnar_veins_damage_chance
- anterior_interosseous_vein_damage_chance
- posterior_interosseous_vein_damage_chance
- median_nerve_damage_chance
- ulnar_nerve_damage_chance
- radial_nerve_damage_chance
- notes  (1–3 sentences explaining reasoning and risk factors)

### Rules:
1. All *_damage_chance values must be numeric floats between 0.0 and 1.0.
2. The "notes" field must summarize why certain structures have higher or lower risk based on location, bone, and type of damage.
3. Output MUST be strictly valid JSON — no explanations, no markdown, no extra text outside the JSON.
4. Do not wrap JSON in code fences or add labels.
5. Use double quotes for all keys and string values.
"""
    return prompt_template

def main():
    api_path = "creds.json"
    api_key = get_api_key(api_path)

    llm = get_llm(api_key)
    embedding_model = get_embb_model()

    input_path = "input.json"
    input_data = get_input(input_path)

    context = get_context(input_data, embedding_model)
    prompt = build_prompt(context, input_data)

    response_text = llm.invoke(prompt).content.strip()

    try:
        output_data = json.loads(response_text)
    except json.JSONDecodeError:
        print("Error: LLM output was not valid JSON.")
        print(response_text)
        return

    # Save output to file
    output_path = "output.json"
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=4)

    print(f"JSON output saved to {output_path}")

if __name__ == "__main__":
    main()