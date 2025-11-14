import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import joblib
import os
import sys

# Configuración de la página
st.set_page_config(
    page_title="Forecasting de Ventas",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Título principal
st.title("🚀 Sistema de Forecasting de Ventas")
st.markdown("---")

# Sidebar
st.sidebar.header("⚙️ Configuración")

# Función para cargar datos de ejemplo
@st.cache_data
def load_sample_data():
    """Genera datos de ejemplo para demostración"""
    dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='D')
    np.random.seed(42)
    
    # Simular datos de ventas con tendencia y estacionalidad
    trend = np.linspace(1000, 1500, len(dates))
    seasonal = 200 * np.sin(2 * np.pi * np.arange(len(dates)) / 365.25)
    noise = np.random.normal(0, 50, len(dates))
    sales = trend + seasonal + noise
    
    df = pd.DataFrame({
        'fecha': dates,
        'ventas': sales,
        'producto': np.random.choice(['Producto A', 'Producto B', 'Producto C'], len(dates)),
        'region': np.random.choice(['Norte', 'Sur', 'Este', 'Oeste'], len(dates))
    })
    
    return df

# Función principal
def main():
    # Cargar datos
    st.subheader("📊 Datos de Ventas")
    
    # Opción para cargar archivo o usar datos de ejemplo
    data_option = st.sidebar.radio(
        "Selecciona la fuente de datos:",
        ["Usar datos de ejemplo", "Cargar archivo CSV"]
    )
    
    if data_option == "Cargar archivo CSV":
        uploaded_file = st.sidebar.file_uploader(
            "Sube tu archivo CSV",
            type=['csv'],
            help="El archivo debe contener columnas: fecha, ventas"
        )
        
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.success("✅ Archivo cargado exitosamente!")
        else:
            st.info("👆 Por favor, sube un archivo CSV para continuar")
            return
    else:
        df = load_sample_data()
        st.info("📈 Usando datos de ejemplo para demostración")
    
    # Mostrar datos
    with st.expander("Ver datos raw"):
        st.dataframe(df.head(100))
    
    # Estadísticas básicas
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📅 Total de registros", len(df))
    
    with col2:
        st.metric("💰 Ventas promedio", f"${df['ventas'].mean():.2f}")
    
    with col3:
        st.metric("📈 Ventas máximas", f"${df['ventas'].max():.2f}")
    
    with col4:
        st.metric("📉 Ventas mínimas", f"${df['ventas'].min():.2f}")
    
    # Visualizaciones
    st.subheader("📈 Visualizaciones")
    
    # Gráfico de serie temporal
    fig_line = px.line(
        df.groupby('fecha')['ventas'].sum().reset_index(),
        x='fecha',
        y='ventas',
        title='Serie Temporal de Ventas',
        labels={'ventas': 'Ventas ($)', 'fecha': 'Fecha'}
    )
    fig_line.update_layout(height=400)
    st.plotly_chart(fig_line, use_container_width=True)
    
    # Gráficos adicionales en columnas
    col1, col2 = st.columns(2)
    
    with col1:
        # Distribución de ventas
        fig_hist = px.histogram(
            df,
            x='ventas',
            title='Distribución de Ventas',
            labels={'ventas': 'Ventas ($)', 'count': 'Frecuencia'}
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    
    with col2:
        # Ventas por producto (si existe la columna)
        if 'producto' in df.columns:
            ventas_producto = df.groupby('producto')['ventas'].sum().reset_index()
            fig_bar = px.bar(
                ventas_producto,
                x='producto',
                y='ventas',
                title='Ventas por Producto',
                labels={'ventas': 'Ventas Totales ($)', 'producto': 'Producto'}
            )
            st.plotly_chart(fig_bar, use_container_width=True)
    
    # Sección de predicciones
    st.subheader("🔮 Predicciones")
    
    # Parámetros de predicción
    col1, col2 = st.columns(2)
    
    with col1:
        dias_prediccion = st.slider(
            "Días a predecir:",
            min_value=7,
            max_value=365,
            value=30,
            step=7
        )
    
    with col2:
        modelo_seleccionado = st.selectbox(
            "Modelo de predicción:",
            ["Linear Regression", "Random Forest", "Prophet", "ARIMA"]
        )
    
    # Botón para generar predicciones
    if st.button("🚀 Generar Predicción", type="primary"):
        with st.spinner("Generando predicción..."):
            # Simulación de predicción (aquí irían tus modelos reales)
            fechas_futuras = pd.date_range(
                start=df['fecha'].max() + timedelta(days=1),
                periods=dias_prediccion,
                freq='D'
            )
            
            # Predicción simulada
            np.random.seed(42)
            predicciones = df['ventas'].mean() + np.random.normal(0, 100, dias_prediccion)
            
            df_prediccion = pd.DataFrame({
                'fecha': fechas_futuras,
                'ventas_predichas': predicciones,
                'tipo': 'Predicción'
            })
            
            # Datos históricos para el gráfico
            df_historico = df.groupby('fecha')['ventas'].sum().reset_index()
            df_historico['tipo'] = 'Histórico'
            df_historico['ventas_predichas'] = df_historico['ventas']
            
            # Combinar datos
            df_combined = pd.concat([
                df_historico[['fecha', 'ventas_predichas', 'tipo']],
                df_prediccion
            ])
            
            # Gráfico de predicción
            fig_pred = px.line(
                df_combined,
                x='fecha',
                y='ventas_predichas',
                color='tipo',
                title=f'Predicción de Ventas - {modelo_seleccionado}',
                labels={'ventas_predichas': 'Ventas ($)', 'fecha': 'Fecha'}
            )
            fig_pred.update_layout(height=500)
            st.plotly_chart(fig_pred, use_container_width=True)
            
            # Métricas de predicción
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("📊 Ventas promedio predichas", f"${predicciones.mean():.2f}")
            
            with col2:
                st.metric("📈 Crecimiento esperado", f"{((predicciones.mean() / df['ventas'].mean() - 1) * 100):.1f}%")
            
            with col3:
                st.metric("🎯 Confianza del modelo", "85%")
        
        st.success("✅ Predicción generada exitosamente!")

# Información adicional en sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("### 📋 Información")
st.sidebar.info(
    "Esta aplicación permite cargar datos de ventas, "
    "visualizar tendencias y generar predicciones usando "
    "diferentes modelos de Machine Learning."
)

st.sidebar.markdown("### 🛠️ Herramientas")
st.sidebar.markdown(
    "- **Streamlit**: Interface web\n"
    "- **Plotly**: Visualizaciones\n"
    "- **Pandas**: Manipulación de datos\n"
    "- **Scikit-learn**: Machine Learning"
)

if __name__ == "__main__":
    main()