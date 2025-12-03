import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Carregar Dataset Local
try:
    df = pd.read_csv('insurance.csv')
except FileNotFoundError:
    print("Erro: O arquivo 'insurance.csv' não foi encontrado na pasta.")
    exit()

# Transformando texto em números manualmente para facilitar a aplicação depois
df['sex'] = df['sex'].map({'male': 0, 'female': 1})
df['smoker'] = df['smoker'].map({'yes': 1, 'no': 0})

# Variáveis
features = ['age', 'sex', 'bmi', 'children', 'smoker']
target = 'charges'

X = df[features]
y = df[target]

# 3. Separar Treino e Teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Criar os modelos individuais
modelo_linear = LinearRegression()
modelo_rf = RandomForestRegressor(n_estimators=100, random_state=42)

# 5. Criar o Voting Regressor (Média dos dois)
voting_model = VotingRegressor(estimators=[
    ('lr', modelo_linear), 
    ('rf', modelo_rf)
])

# 6. Treinar
voting_model.fit(X_train, y_train)

# 7. Avaliar
y_pred = voting_model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"--- Resultados (Voting) ---")
print(f"R² (Precisão): {r2:.4f}")
print(f"Erro Médio Absoluto: ${mae:.2f}")

# 8. Salvar o modelo treinado
joblib.dump(voting_model, 'meu_modelo_voting.pkl')
print("\nModelo salvo como 'meu_modelo_voting.pkl'")