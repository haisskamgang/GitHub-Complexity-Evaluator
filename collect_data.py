import requests
import pandas as pd
import time

# Configuration
GITHUB_TOKEN = 'GITHUB_TOKEN' 
HEADERS = {'Authorization': f'token {GITHUB_TOKEN}'}
BASE_URL = "https://api.github.com/repos/"

# Liste d'exemples de dépôts pour tester (à étendre à 1000+)
repo_list = [
    "pytorch/pytorch",
    "streamlit/streamlit",
    "karpathy/minGPT",
    "pallets/flask"
]

def get_repo_stats(repo_full_name):
    """Extrait les métriques clés d'un dépôt GitHub via l'API."""
    url = f"{BASE_URL}{repo_full_name}"
    response = requests.get(url, headers=HEADERS)
    
    if response.status_code == 200:
        data = response.json()
        return {
            "repo_name": data['full_name'],
            "stars": data['stargazers_count'],
            "forks": data['forks_count'],
            "open_issues": data['open_issues_count'],
            "subscribers": data['subscribers_count'],
            "size": data['size'] # Taille en KB (approximation des lignes de code)
        }
    else:
        print(f"Erreur pour {repo_full_name}: {response.status_code}")
        return None

# Collecte des données
all_stats = []
for repo in repo_list:
    stats = get_repo_stats(repo)
    if stats:
        all_stats.append(stats)
    time.sleep(1) # Pause pour respecter l'API

# Sauvegarde pour l'entraînement du modèle PyTorch
df = pd.DataFrame(all_stats)
df.to_csv("github_data.csv", index=False)
print("Données sauvegardées dans github_data.csv")