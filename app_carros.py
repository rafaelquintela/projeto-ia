import streamlit as st
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import plotly.express as px

# ==========================================
# 1. CONFIGURAÇÃO DA PÁGINA
# ==========================================
st.set_page_config(page_title="Preditor de Preços de Carros", page_icon="🚗")

st.title(" IA: Quanto vale o seu carro?")
st.markdown("""
Este aplicativo utiliza um **Modelo de Votação (Ensemble)** combinando 
*Regressão Linear* e *Random Forest* para estimar o preço de venda.
""")

# ==========================================
# 2. TREINAMENTO (COM CACHE)
# ==========================================
@st.cache_resource(show_spinner=False)
def treinar_modelos():
    np.random.seed(42)
    n = 1000

    anos = np.random.randint(2010, 2024, n)
    kms = np.random.randint(0, 150000, n)
    hps = np.random.randint(70, 400, n)

    precos = (
        10000 + (anos - 2000) * 1500 + hps * 200 - kms * 0.15 +
        np.random.normal(0, 5000, n)
    )

    df = pd.DataFrame({
        'Ano': anos,
        'Km': kms,
        'HP': hps,
        'Preco': precos
    })

    X = df[['Ano', 'Km', 'HP']]
    y = df['Preco']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    modelo_lr = LinearRegression()
    modelo_rf = RandomForestRegressor(n_estimators=100, random_state=42)

    modelo = VotingRegressor(estimators=[
        ('lr', modelo_lr),
        ('rf', modelo_rf)
    ])

    modelo.fit(X_train, y_train)

    pred = modelo.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    return modelo, mae, r2, df

# Carregar modelo
model, mae, r2, df_dados = treinar_modelos()

# Barra lateral
st.sidebar.header(" Desempenho do Modelo")
st.sidebar.write(f"**Erro Médio Absoluto (MAE):** R$ {mae:.2f}")
st.sidebar.write(f"**Coeficiente de Determinação (R²):** {r2:.4f}")
st.sidebar.markdown("---")

# ==========================================
# 3. INTERFACE DO USUÁRIO
# ==========================================
st.subheader("Informe as características do veículo:")

col1, col2, col3 = st.columns(3)

with col1:
    ano = st.number_input("Ano de Fabricação", min_value=2010, max_value=2024, value=2018)

with col2:
    km = st.number_input("Quilometragem (Km)", min_value=0, value=50000)

with col3:
    hp = st.slider(
        "Potência (Cavalos)",
        min_value=int(df_dados['HP'].min()),
        max_value=int(df_dados['HP'].max()),
        value=int(df_dados['HP'].median())
    )

# ==========================================
# 4. PREDIÇÃO
# ==========================================
if st.button(" Calcular Preço Estimado"):
    entrada = pd.DataFrame([[ano, km, hp]], columns=['Ano', 'Km', 'HP'])
    preco_estimado = model.predict(entrada)[0]

    st.success(f"O valor estimado de mercado é: **R$ {preco_estimado:,.2f}**")

    # ==========================================
    # 5. GRÁFICO INTERATIVO
    # ==========================================
    st.markdown("### 📈 Comparação com o Mercado")

    fig = px.scatter(
        df_dados,
        x='HP',
        y='Preco',
        opacity=0.3,
        labels={'HP':'Potência (HP)', 'Preco':'Preço (R$)'},
        title='Relação entre Potência e Preço'
    )
    fig.add_scatter(
        x=[hp],
        y=[preco_estimado],
        mode='markers',
        marker=dict(size=15, color='red'),
        name='Seu Carro'
    )
    fig.update_layout(
        xaxis_title='Potência (HP)',
        yaxis_title='Preço (R$)',
        legend_title='Legenda'
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            'displaylogo': False,
            'locale': 'pt-BR'
        }
    )

    # ==========================================
    # 6. SALVAR ENTRADA DO USUÁRIO
    # ==========================================
    arquivo_csv = 'carros_usuario.csv'
    entrada['PrecoEstimado'] = preco_estimado

    if os.path.exists(arquivo_csv):
        df_existente = pd.read_csv(arquivo_csv)
        df_existente = pd.concat([df_existente, entrada], ignore_index=True)
        df_existente.to_csv(arquivo_csv, index=False)
    else:
        entrada.to_csv(arquivo_csv, index=False)