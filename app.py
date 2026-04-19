import streamlit as st
import torch
import joblib
import requests

# --- STEP 1: MODEL ARCHITECTURE ---
# Matches your latest training with 10 hidden neurons
class GitHubClassifier(torch.nn.Module):
    def __init__(self):
        super(GitHubClassifier, self).__init__()
        self.hidden = torch.nn.Linear(5, 10) 
        self.output = torch.nn.Linear(10, 3)

    def forward(self, x):
        x = torch.relu(self.hidden(x))
        return self.output(x)

# --- STEP 2: LOAD ASSETS ---
@st.cache_resource
def load_assets():
    model = GitHubClassifier()
    state_dict = torch.load('model_github.pth')
    model.load_state_dict(state_dict)
    model.eval()
    scaler = joblib.load('scaler.pkl')
    return model, scaler

try:
    model, scaler = load_assets()
except Exception as e:
    st.error(f"Initialization Error: {e}")

# --- STEP 3: USER INTERFACE ---
st.title("GitHub Complexity Evaluator")
st.write("Advanced Practical ML Project - aivancity")

url = st.text_input("Paste a GitHub repository URL (e.g., pytorch/pytorch)")

if st.button("Predict Complexity"):
    if url:
        try:
            repo_path = url.replace("https://github.com/", "").strip("/")
            api_url = f"https://api.github.com/repos/{repo_path}"
            
            response = requests.get(api_url)
            if response.status_code == 200:
                data = response.json()
                
                # Feature extraction
                stars = data.get('stargazers_count', 0)
                forks = data.get('forks_count', 0)
                issues = data.get('open_issues_count', 0)
                subscribers = data.get('subscribers_count', 0)
                size = data.get('size', 0)

                # --- STEP 4: INFERENCE ---
                features = [[stars, forks, issues, subscribers, size]]
                features_scaled = scaler.transform(features)
                
                input_tensor = torch.FloatTensor(features_scaled)
                with torch.no_grad():
                    output = model(input_tensor)
                    prediction = torch.argmax(output, dim=1).item()

                # --- STEP 5: DISPLAY RESULTS ---
                classes = ["Beginner", "Intermediate", "Expert/Enterprise"]
                st.success(f"Result: This project is classified as **{classes[prediction]}**")
                st.info(f"Stats: {stars} stars | {size} KB | {forks} forks")
            else:
                st.error("Repository not found. Please check the URL.")
        except Exception as e:
            st.error(f"Analysis Error: {e}")