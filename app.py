import streamlit as st
import joblib
import pandas as pd

# Configuração visual da página
st.set_page_config(page_title="Simulador de Seguro", layout="centered")

st.title(" Previsão de Custo de Seguro")
st.markdown("Utilizando **Voting Regressor** (Linear Regression + Random Forest)")

# Carregar o modelo
try:
    model = joblib.load('meu_modelo_voting.pkl')
except FileNotFoundError:
    st.error("Primeiro rode o arquivo 'train.py' para gerar o modelo!")
    st.stop()

# --- Interface do Usuário ---
st.sidebar.header("Dados do Paciente")

# Inputs (Entradas)
age = st.sidebar.number_input("Idade", 18, 100, 30)
sex = st.sidebar.selectbox("Sexo", ["Masculino", "Feminino"])
bmi = st.sidebar.slider("IMC (Índice de Massa Corporal)", 15.0, 55.0, 24.0)
children = st.sidebar.selectbox("Número de Filhos/Dependentes", [0, 1, 2, 3, 4, 5])
smoker = st.sidebar.radio("Fumante?", ["Não", "Sim"])

# --- Lógica de Predição ---
if st.sidebar.button("Calcular Seguro"):
    
    # 1. Transformar os dados do usuário em números (igual fizemos no treino)
    sex_num = 1 if sex == "Feminino" else 0
    smoker_num = 1 if smoker == "Sim" else 0
    
    # 2. Criar DataFrame com os dados
    dados_usuario = pd.DataFrame({
        'age': [age],
        'sex': [sex_num],
        'bmi': [bmi],
        'children': [children],
        'smoker': [smoker_num]
    })
    
    # 3. Fazer a predição
    prediction = model.predict(dados_usuario)
    valor_estimado = prediction[0]
    
    # 4. Exibir Resultado
    st.markdown("---")
    st.metric(label="Valor Estimado do Seguro", value=f"$ {valor_estimado:,.2f}")
    
    # Feedback visual (Interpretação básica)
    if smoker == "Sim":
        st.warning(" Nota: O fator 'Fumante' tende a aumentar drasticamente o custo neste modelo.")
    
    st.write(f"Paciente: {age} anos, IMC {bmi}, {children} filhos.")