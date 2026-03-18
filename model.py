import os
import pandas as pd
from functools import lru_cache
from sklearn.linear_model import LinearRegression

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM

# ==================================================
# DATA LOADING
# ==================================================

@lru_cache(maxsize=1)
def load_data():
    data = pd.read_csv("metadata.csv")
    data = data[data["type"] == "discharge"]
    data["Capacity"] = pd.to_numeric(data["Capacity"], errors="coerce")
    data = data.dropna(subset=["Capacity"])
    data = data.sort_values(by="test_id")
    data["cycle_equivalent"] = data["test_id"]

    initial_capacity = data["Capacity"].iloc[0]
    data["SoH"] = data["Capacity"] / initial_capacity
    return data


# ==================================================
# ML MODELS
# ==================================================

@lru_cache(maxsize=1)
def train_soh_model():
    data = load_data()
    X = data[["cycle_equivalent", "ambient_temperature"]]
    y = data["SoH"]

    model = LinearRegression()
    model.fit(X, y)
    return model



@lru_cache(maxsize=1)
def train_degradation_model():
    data = load_data()
    X = data["cycle_equivalent"].values.reshape(-1, 1)
    y = data["SoH"]

    model = LinearRegression()
    model.fit(X, y)
    return model




def get_degradation_rate():
    """
    Returns absolute SoH degradation per cycle
    """
    model = train_degradation_model()
    rate = model.coef_[0]   # slope (negative)
    return abs(rate)


# ==================================================
# VECTORSTORE & LLM
# ==================================================

@lru_cache(maxsize=1)
def load_vectorstore():
    documents = []
    for file in os.listdir("docs"):
        loader = TextLoader(f"docs/{file}")
        documents.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    docs = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return FAISS.from_documents(docs, embeddings)


@lru_cache(maxsize=1)
def load_llm():
    return OllamaLLM(
        model="llama3:8b-instruct-q4_0",
        temperature=0.3
    )


# ==================================================
# PREDICTIONS
# ==================================================

def predict_soh(cycle, temperature):
    model = train_soh_model()
    X = pd.DataFrame(
        [[cycle, temperature]],
        columns=["cycle_equivalent", "ambient_temperature"]
    )

    soh = model.predict(X)[0]
    soh = max(min(soh, 1.0), 0.0)  # clamp
    return round(soh * 100, 2)




def predict_rul(cycle, temperature, eol_soh=0.8):
    current_soh = predict_soh(cycle, temperature) / 100
    degradation = get_degradation_rate()

    if degradation <= 1e-6:
        return 0

    remaining = current_soh - eol_soh
    if remaining <= 0:
        return 0

    return int(remaining / degradation)


    remaining = current_soh - eol_soh
    return max(0, int(remaining / degradation))



def explain_prediction(cycle, temperature, soh, rul):
    vectorstore = load_vectorstore()
    llm = load_llm()

    docs = vectorstore.similarity_search(
        "battery degradation causes", k=2
    )
    context = "\n".join([d.page_content for d in docs])

    prompt = f"""
Battery Context:
- Cycles: {cycle}
- Temperature: {temperature} °C
- State of Health (SoH): {soh} %
- Remaining Useful Life (RUL): {rul} cycles

Reference Knowledge:
{context}

Explain the battery condition clearly and practically.
"""
    return llm.invoke(prompt)


def get_battery_report(cycle, temperature, detailed=True):
    soh = predict_soh(cycle, temperature)
    rul = predict_rul(cycle, temperature)

    explanation = (
        explain_prediction(cycle, temperature, soh, rul)
        if detailed else
        "Battery health is within expected limits based on usage patterns."
    )

    return {
        "soh": soh,
        "rul": rul,
        "explanation": explanation
    }


# ==================================================
# CHAT INTELLIGENCE
# ==================================================

def chat_about_prediction(user_question, report):
    llm = load_llm()

    prompt = f"""
You are an EV battery expert.

Battery status:
- State of Health: {report['soh']} %
- Remaining Useful Life: {report['rul']} cycles

User question:
"{user_question}"

Answer clearly and conversationally.
If asked whether the battery is good or bad,
classify it as Good, Moderate, or Poor with reasoning.
"""
    return llm.invoke(prompt)