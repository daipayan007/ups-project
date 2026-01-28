import pandas as pd
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

def ask_agent(question: str) -> str:
    # Load CSV
    df = pd.read_csv("load.csv")

    # Convert CSV to text
    csv_text = df.to_string(index=False)

    # Local Ollama model (CORRECT)
    llm = OllamaLLM(model="llama3")

    prompt = PromptTemplate(
        input_variables=["question"],
        template="""
You are an AI assistant.

Rules:
- Answer ONLY using the CSV data provided.
- Match rows and columns carefully.
- If the answer is not present, say exactly: "Data not found".

CSV Data:
{csv_data}

Question:
{question}

Answer:
"""
    )

    full_prompt = prompt.format(
        csv_data=csv_text,
        question=question
    )

    return llm.invoke(full_prompt)
