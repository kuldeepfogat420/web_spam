from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from database.url import test_model as predict_url
from database.text import predict_text as predict_text_model

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class URLRequest(BaseModel):
    url: str

@app.post("/predict")
def predict(data: URLRequest):
    result = predict_url(data.url)
    return {
        "url": data.url,
        "prediction": int(result)
    }

if __name__ == "__main__":
    app.run(debug=True)

