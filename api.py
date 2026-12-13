from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from chatbot import chatbot

app = FastAPI(title="AI Stock Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {
        "message": "AI Stock Prediction API is Running"
    }

@app.get("/chat")
def chat(query: str):
    return {
        "query": query,
        "response": chatbot.get_response(query)
    }

@app.get("/health")
def health():
    return {
        "status": "online"
    }