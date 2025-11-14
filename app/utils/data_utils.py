"""
Utilidades para la aplicación Streamlit
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go

def load_and_validate_data(file):
    """
    Carga y valida los datos del archivo CSV
    
    Args:
        file: Archivo CSV cargado
    
    Returns:
        pd.DataFrame: Datos validados
    """
    try:
        df = pd.read_csv(file)
        
        # Validaciones básicas
        required_columns = ['fecha', 'ventas']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise ValueError(f"Columnas faltantes: {missing_columns}")
        
        # Convertir fecha
        df['fecha'] = pd.to_datetime(df['fecha'])
        
        # Validar valores numéricos
        df['ventas'] = pd.to_numeric(df['ventas'], errors='coerce')
        
        # Remover valores nulos
        df = df.dropna()
        
        return df
    
    except Exception as e:
        raise Exception(f"Error al procesar el archivo: {str(e)}")

def create_time_series_plot(df, title="Serie Temporal de Ventas"):
    """
    Crea un gráfico de serie temporal
    
    Args:
        df: DataFrame con datos
        title: Título del gráfico
    
    Returns:
        plotly.graph_objects.Figure: Gráfico
    """
    fig = px.line(
        df,
        x='fecha',
        y='ventas',
        title=title,
        labels={'ventas': 'Ventas ($)', 'fecha': 'Fecha'}
    )
    
    fig.update_layout(
        height=400,
        showlegend=True,
        hovermode='x unified'
    )
    
    return fig

def calculate_metrics(df):
    """
    Calcula métricas básicas de los datos
    
    Args:
        df: DataFrame con datos
    
    Returns:
        dict: Diccionario con métricas
    """
    return {
        'total_records': len(df),
        'mean_sales': df['ventas'].mean(),
        'max_sales': df['ventas'].max(),
        'min_sales': df['ventas'].min(),
        'std_sales': df['ventas'].std(),
        'date_range': (df['fecha'].max() - df['fecha'].min()).days
    }

def generate_sample_prediction(df, days_ahead=30):
    """
    Genera una predicción simple para demostración
    
    Args:
        df: DataFrame con datos históricos
        days_ahead: Número de días a predecir
    
    Returns:
        pd.DataFrame: Predicciones
    """
    # Crear fechas futuras
    last_date = df['fecha'].max()
    future_dates = pd.date_range(
        start=last_date + timedelta(days=1),
        periods=days_ahead,
        freq='D'
    )
    
    # Predicción simple basada en tendencia y media móvil
    recent_sales = df['ventas'].tail(30).mean()
    trend = (df['ventas'].tail(10).mean() - df['ventas'].head(10).mean()) / len(df)
    
    # Generar predicciones con algo de ruido
    np.random.seed(42)
    predictions = []
    
    for i, date in enumerate(future_dates):
        base_value = recent_sales + (trend * i)
        seasonal_factor = 1 + 0.1 * np.sin(2 * np.pi * i / 7)  # Componente semanal
        noise = np.random.normal(0, recent_sales * 0.05)  # 5% de ruido
        
        prediction = base_value * seasonal_factor + noise
        predictions.append(max(0, prediction))  # No ventas negativas
    
    return pd.DataFrame({
        'fecha': future_dates,
        'ventas_predichas': predictions
    })

def format_currency(value):
    """
    Formatea un valor como moneda
    
    Args:
        value: Valor numérico
    
    Returns:
        str: Valor formateado
    """
    return f"${value:,.2f}"

def calculate_growth_rate(current_value, previous_value):
    """
    Calcula la tasa de crecimiento
    
    Args:
        current_value: Valor actual
        previous_value: Valor anterior
    
    Returns:
        float: Tasa de crecimiento en porcentaje
    """
    if previous_value == 0:
        return 0
    return ((current_value - previous_value) / previous_value) * 100