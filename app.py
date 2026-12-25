
import streamlit as st
import torch
import torch.nn as nn
import json
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Smart Handwriting AI",
    page_icon="✍️",
    layout="wide"
)

class CRNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2),
            nn.Conv2d(32,64,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2,2),
            nn.Conv2d(64,128,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2,1)),
            nn.Conv2d(128,256,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2,1))
        )
        self.linear = nn.Linear(1024,256)
        self.lstm = nn.LSTM(
            256,128,bidirectional=True,batch_first=True
        )
        self.classifier = nn.Linear(256,num_classes)

    def forward(self,x):
        x = self.cnn(x)
        x = x.permute(0,3,1,2)
        x = x.reshape(x.size(0),x.size(1),-1)
        x = self.linear(x)
        x,_ = self.lstm(x)
        return self.classifier(x).log_softmax(2)

@st.cache_resource
def load_model():
    with open("vocabulary.json") as f:
        vocab = json.load(f)

    device = torch.device("cpu")
    model = CRNN(len(vocab)+1)

    model.load_state_dict(
        torch.load("handwriting_model.pth",map_location=device)
    )
    model.eval()
    return model,vocab

def recognize(image,model,vocab):
    image = image.convert("L")
    w,h = image.size
    nw = int(w*64/h)
    nw = min(nw,1200)

    image = image.resize((nw,64))
    arr = np.array(image,dtype=np.float32)/255

    pw = ((nw+3)//4)*4
    x = torch.ones(1,1,64,pw)
    x[0,0,:,:nw] = torch.tensor(arr)

    with torch.no_grad():
        output = model(x)

    indices = output.argmax(2)[0].tolist()
    reverse = {v:k for k,v in vocab.items()}

    result = []
    previous = 0

    for idx in indices:
        if idx != 0 and idx != previous:
            result.append(reverse[idx])
        previous = idx

    return "".join(result)

st.title("✍️ Smart Handwriting Recognition AI")
st.write("Convert handwritten English text into digital text.")

uploaded = st.file_uploader(
    "Upload a handwritten text line",
    type=["png","jpg","jpeg"]
)

if uploaded:
    image = Image.open(uploaded)

    st.image(image,caption="Uploaded handwriting")

    if st.button("Recognize Text"):
        try:
            model,vocab = load_model()
            text = recognize(image,model,vocab)

            st.subheader("Recognition Result")
            st.text_area("Recognized text",text,height=120)

            st.download_button(
                "Download TXT",
                text,
                file_name="recognized_text.txt"
            )
        except Exception as e:
            st.error(f"Error: {e}")

st.caption("Deep Learning Project | CRNN + CTC")
