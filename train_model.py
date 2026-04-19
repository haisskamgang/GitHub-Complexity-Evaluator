import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Chargement et Nettoyage [cite: 12]
df = pd.read_csv('github_data.csv')
# On utilise les colonnes numériques comme caractéristiques (features)
X = df[['stars', 'forks', 'open_issues', 'subscribers', 'size']].values
y = df['complexity'].values # Votre nouvelle colonne cible

# Normalisation (Essentiel pour les réseaux de neurones)
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Conversion en tenseurs PyTorch
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train = torch.FloatTensor(X_train)
y_train = torch.LongTensor(y_train)
X_test = torch.FloatTensor(X_test)
y_test = torch.LongTensor(y_test)
# --- 1. ARCHITECTURE DU RÉSEAU DE NEURONES (Exigence : 1 couche cachée) ---
class GitHubClassifier(nn.Module):
    def __init__(self, input_dim):
        super(GitHubClassifier, self).__init__()
        # Couche cachée : on passe de 5 caractéristiques à 10 neurones
        self.hidden = nn.Linear(input_dim, 10) 
        self.relu = nn.ReLU() # Fonction d'activation
        # Couche de sortie : 10 neurones vers les 3 classes (0, 1, 2)
        self.output = nn.Linear(10, 3) 
        
    def forward(self, x):
        # Passage des données à travers les couches
        x = self.relu(self.hidden(x))
        x = self.output(x)
        return x

# Initialisation du modèle
model = GitHubClassifier(X_train.shape[1])

# Définition de la fonction de perte (Loss) et de l'optimiseur
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# --- 2. BOUCLE D'ENTRAÎNEMENT (C'est ici que la Loss apparaît !) ---
print("\nLancement de l'entraînement...")
epochs = 50
for epoch in range(epochs):
    # Forward pass : le modèle essaie de prédire
    outputs = model(X_train)
    loss = criterion(outputs, y_train) # Calcul de l'erreur
    
    # Backward pass : le modèle apprend de ses erreurs
    optimizer.zero_grad() # Réinitialise les calculs précédents
    loss.backward()       # Calcule l'impact de chaque neurone sur l'erreur
    optimizer.step()      # Met à jour les poids des neurones
    
    # Affichage de la progression tous les 10 passages
    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

# --- 3. SAUVEGARDE FINALE ---
torch.save(model.state_dict(), 'model_github.pth')
print("\nSuccès : Modèle entraîné et fichier 'model_github.pth' créé !")
import joblib
joblib.dump(scaler, 'scaler.pkl')
print("Scaler sauvegardé sous 'scaler.pkl' !")