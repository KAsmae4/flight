from flask import Flask, request, render_template
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import os

app = Flask(__name__)

# --- PHASE D'APPRENTISSAGE (Les 4 étapes de ton projet) ---

print("Démarrage du projet : Prédiction des retards de vols...")

# Étape 1 : DATASET
# On charge les données historiques
file_path = 'Data/Processed_data15.csv'
if not os.path.exists(file_path):
    # Si le dossier Data n'existe pas, on cherche à la racine
    file_path = 'Processed_data15.csv'

df = pd.read_csv(file_path)

# Nettoyage et Encodage (Transformation des noms en chiffres)
le_carrier = LabelEncoder()
df['carrier'] = le_carrier.fit_transform(df['carrier'].astype(str))

le_dest = LabelEncoder()
df['dest'] = le_dest.fit_transform(df['dest'].astype(str))

le_origin = LabelEncoder()
df['origin'] = le_origin.fit_transform(df['origin'].astype(str))

# Étape 2 & 4 : MODELE & ALGORITHME D'APPRENTISSAGE
# On définit les caractéristiques (X) et la cible (y)
X = df[['year', 'month', 'day', 'carrier', 'origin', 'dest']]
y = df['delayed']

# Utilisation du Random Forest (Algorithme d'apprentissage supervisé)
model = RandomForestClassifier(n_estimators=10, random_state=42)
model.fit(X, y)

print("Modèle entraîné avec succès !")

# --- ROUTES FLASK ---

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Récupération des données depuis le formulaire HTML (index.html)
        # On utilise les noms définis dans les attributs 'name' de tes inputs
        year = int(request.form['year'])
        month = int(request.form['month'])
        day = int(request.form['day']) # Correspond à name="day" dans le HTML
        carrier_val = request.form['carrier']
        origin_val = request.form['origin']
        dest_val = request.form['dest']
        
        # Transformation des entrées utilisateur pour le modèle
        input_df = pd.DataFrame([{
            'year': year,
            'month': month,
            'day': day,
            'carrier': le_carrier.transform([carrier_val])[0],
            'origin': le_origin.transform([origin_val])[0],
            'dest': le_dest.transform([dest_val])[0]
        }])
        
        # Étape 3 : PRÉDICTION (Le modèle calcule le résultat)
        prediction = int(model.predict(input_df)[0])
        
        # On renvoie le chiffre (0 ou 1) vers le HTML
        return render_template('index.html', prediction_text=prediction)

    except Exception as e:
        print(f"Erreur : {e}")
        return render_template('index.html', prediction_text="Erreur de saisie")

if __name__ == '__main__':
    # debug=True permet de voir les erreurs en temps réel
    app.run(debug=True)