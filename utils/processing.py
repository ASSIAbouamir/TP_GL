import numpy as np
import pandas as pd

FEATURES = ['age', 'temperature', 'symptoms', 'fatigue']

class ClinicalPrediction:
    def __init__(self, model):
        """
        Initialise la classe avec un modèle déjà entraîné.
        
        :param model: Modèle entraîné (par exemple, de scikit-learn) pour la prédiction binaire.
        """
        self.model = model
    
    def preprocess(self, data):
        """
        Retourne les variables dans l'ordre et l'échelle vus à l'entraînement.

        Le modèle est entraîné sur les données brutes : il ne faut donc pas les
        normaliser ici. Un scaler ajusté sur un seul patient mettait toutes ses
        valeurs à zéro, et le diagnostic était toujours le même.

        :param data: DataFrame ou array-like (n_patients, n_features).
        :return: DataFrame avec les colonnes FEATURES.
        """
        if isinstance(data, pd.DataFrame):
            return data[FEATURES]
        return pd.DataFrame(np.atleast_2d(data), columns=FEATURES)
    
    def diagnose(self, patient_data):
        """
        Diagnostique un patient en fonction des données fournies.
        
        :param patient_data: Données du patient (array-like de shape (1, n_features)).
        :return: 'infecté' si la probabilité > 0.5, sinon 'sain'.
        """
        patient_data = self.preprocess(patient_data)
        proba = self.model.predict_proba(patient_data)[0][1]
        
        if proba > 0.5:
            return "infecté"
        else:
            return "sain"

def load_and_split_data(file_path, test_size=0.2, random_state=42):
    """
    Charge les données CSV et les split en train/test.
    
    :param file_path: Chemin vers le CSV.
    :return: X_train, X_test, y_train, y_test
    """
    df = pd.read_csv(file_path)
    X = df.drop('target', axis=1)
    y = df['target']
    from sklearn.model_selection import train_test_split
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
