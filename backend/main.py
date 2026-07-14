from fastapi import FastAPI
from pydantic import BaseModel

from backend.llm.client import client
app = FastAPI()

class Question(BaseModel):
    question: str

@app.get("/")
def home():
    return {"message": "SentinelOps Backend Running 🚀"}

@app.post("/ask")
def ask_ai(data: Question):

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",

        messages=[
            {
                "role": "system",
                "content": "You are a senior DevOps engineer."
            },
            {
                "role": "user",
                "content": data.question
            }
        ],

        temperature=0.2,
        max_tokens=500
    )

    return {
        "answer": response.choices[0].message.content,
        "usage": response.usage
    }