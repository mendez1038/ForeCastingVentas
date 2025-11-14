import streamlit as st
import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Obtener la ruta base del proyecto (directorio padre de app/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Configuración de la página
st.set_page_config(
    page_title="Simulación Ventas Nov 2025",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 30px;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #667eea;
    }
    .black-friday-row {
        background-color: #ffebee !important;
        font-weight: bold;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        border: none;
        padding: 15px;
        border-radius: 10px;
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)

# Función para cargar modelo y datos
@st.cache_resource
def cargar_modelo():
    """Carga el modelo entrenado"""
    try:
        modelo_path = BASE_DIR / 'models' / 'modelo_final.joblib'
        modelo = joblib.load(modelo_path)
        return modelo
    except (FileNotFoundError, IOError, ValueError) as e:
        st.error(f"❌ Error al cargar el modelo: {e}")
        return None

@st.cache_data
def cargar_datos():
    """Carga el dataframe de inferencia ya preparado"""
    try:
        datos_path = BASE_DIR / 'data' / 'processed' / 'inferencia_df_transformado.csv'
        df = pd.read_csv(datos_path)
        df['fecha'] = pd.to_datetime(df['fecha'])
        return df
    except (FileNotFoundError, IOError, pd.errors.EmptyDataError, ValueError) as e:
        st.error(f"❌ Error al cargar los datos: {e}")
        return None

# Función para hacer predicciones recursivas
def predecir_recursivo(df_producto, modelo, ajuste_descuento, escenario_competencia):
    """
    Realiza predicciones recursivas actualizando lags día a día
    
    Args:
        df_producto: DataFrame filtrado para un producto específico
        modelo: Modelo entrenado
        ajuste_descuento: Ajuste de descuento en puntos porcentuales (-50 a +50)
        escenario_competencia: Ajuste de precios de competencia (0, -5, +5)
    
    Returns:
        DataFrame con predicciones y variables actualizadas
    """
    # Crear copia para no modificar original
    df_pred = df_producto.copy().sort_values('fecha').reset_index(drop=True)
    
    # Guardar dia_semana original (texto) para mostrar en la tabla
    dias_semana_texto = df_pred['dia_semana'].copy() if 'dia_semana' in df_pred.columns else None
    
    # Convertir variables categóricas a códigos numéricos (como en el entrenamiento)
    categoricas = ['dia_semana', 'nombre_h', 'categoria_h', 'subcategoria_h']
    for col in categoricas:
        if col in df_pred.columns and df_pred[col].dtype == 'object':
            df_pred[col] = df_pred[col].astype('category').cat.codes
    
    # Ajustar precio_venta según descuento
    descuento_actual = df_pred['descuento_porcentaje'].iloc[0]
    nuevo_descuento = descuento_actual + ajuste_descuento
    df_pred['descuento_porcentaje'] = nuevo_descuento
    df_pred['precio_venta'] = df_pred['precio_base'] * (1 + nuevo_descuento / 100)
    
    # Ajustar precios de competencia según escenario
    factor_competencia = 1 + (escenario_competencia / 100)
    for col in ['Amazon', 'Decathlon', 'Deporvillage']:
        if col in df_pred.columns:
            df_pred[col] = df_pred[col] * factor_competencia
    
    # Recalcular precio_competencia promedio
    if all(col in df_pred.columns for col in ['Amazon', 'Decathlon', 'Deporvillage']):
        df_pred['precio_competencia'] = df_pred[['Amazon', 'Decathlon', 'Deporvillage']].mean(axis=1)
    
    # Recalcular ratio_precio
    df_pred['ratio_precio'] = df_pred['precio_venta'] / df_pred['precio_competencia']
    
    # Obtener features que el modelo espera
    feature_cols = modelo.feature_names_in_
    
    # Verificar que todas las features necesarias existen
    columnas_disponibles = df_pred.columns.tolist()
    features_faltantes = [f for f in feature_cols if f not in columnas_disponibles]
    if features_faltantes:
        st.error(f"⚠️ Faltan features: {features_faltantes[:5]}")
        return df_pred
    
    # Almacenar predicciones
    predicciones = []
    
    # Iterar día por día haciendo predicciones recursivas
    for i in range(len(df_pred)):
        # Preparar features para este día
        X_dia = df_pred.iloc[[i]][feature_cols]
        
        # Hacer predicción
        pred = modelo.predict(X_dia)[0]
        pred = max(0, round(pred))  # No permitir ventas negativas
        predicciones.append(pred)
        
        # Actualizar lags para el siguiente día (si no es el último)
        if i < len(df_pred) - 1:
            # Desplazar lags hacia la derecha
            for lag in range(7, 1, -1):
                col_lag_actual = f'unidades_vendidas_lag_{lag}'
                col_lag_anterior = f'unidades_vendidas_lag_{lag-1}'
                if col_lag_actual in df_pred.columns and col_lag_anterior in df_pred.columns:
                    df_pred.loc[i+1, col_lag_actual] = df_pred.loc[i, col_lag_anterior]
            
            # Actualizar lag_1 con la predicción actual
            if 'unidades_vendidas_lag_1' in df_pred.columns:
                df_pred.loc[i+1, 'unidades_vendidas_lag_1'] = pred
            
            # Actualizar media móvil de 7 días
            if 'unidades_vendidas_ma7' in df_pred.columns:
                # Obtener las últimas 7 predicciones disponibles
                inicio = max(0, i - 5)  # Últimas 6 predicciones + la actual
                ultimas_predicciones = predicciones[inicio:i+1]
                
                # Si tenemos menos de 7, usar los lags existentes para completar
                if len(ultimas_predicciones) < 7:
                    lags_disponibles = []
                    for lag in range(len(ultimas_predicciones) + 1, 8):
                        col_lag = f'unidades_vendidas_lag_{lag}'
                        if col_lag in df_pred.columns:
                            lags_disponibles.append(df_pred.loc[i, col_lag])
                    
                    todas_ventas = ultimas_predicciones + lags_disponibles[:7-len(ultimas_predicciones)]
                    df_pred.loc[i+1, 'unidades_vendidas_ma7'] = np.mean(todas_ventas[:7])
                else:
                    df_pred.loc[i+1, 'unidades_vendidas_ma7'] = np.mean(ultimas_predicciones[-7:])
    
    # Añadir predicciones al dataframe
    df_pred['unidades_predichas'] = predicciones
    df_pred['ingresos_predichos'] = df_pred['unidades_predichas'] * df_pred['precio_venta']
    
    # Restaurar dia_semana original (texto) para mostrar en la tabla
    if dias_semana_texto is not None:
        df_pred['dia_semana'] = dias_semana_texto
    
    return df_pred

# Función para crear gráfico de predicción
def crear_grafico_prediccion(df_pred):
    """Crea gráfico de predicción diaria con Black Friday destacado"""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Configurar estilo seaborn
    sns.set_style("whitegrid")
    sns.set_palette("husl")
    
    # Crear array de días (1-30)
    dias = df_pred['fecha'].dt.day.values
    unidades = df_pred['unidades_predichas'].values
    
    # Línea principal de predicción
    ax.plot(dias, unidades, marker='o', linewidth=2.5, markersize=6, 
            color='#667eea', label='Predicción', zorder=3)
    
    # Identificar Black Friday (día 28 de noviembre)
    black_friday_dia = 28
    if black_friday_dia in dias:
        idx_bf = np.where(dias == black_friday_dia)[0][0]
        unidades_bf = unidades[idx_bf]
        
        # Línea vertical en Black Friday
        ax.axvline(x=black_friday_dia, color='#e74c3c', linestyle='--', 
                   linewidth=2, alpha=0.7, zorder=2, label='Black Friday')
        
        # Punto destacado en Black Friday
        ax.scatter([black_friday_dia], [unidades_bf], color='#e74c3c', 
                   s=200, zorder=4, edgecolors='white', linewidths=2)
        
        # Anotación
        ax.annotate('🛍️ BLACK FRIDAY', 
                    xy=(black_friday_dia, unidades_bf),
                    xytext=(black_friday_dia + 1, unidades_bf + max(unidades) * 0.1),
                    fontsize=12, fontweight='bold', color='#e74c3c',
                    arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=2),
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                             edgecolor='#e74c3c', linewidth=2))
    
    # Configuración del gráfico
    ax.set_xlabel('Día de Noviembre', fontsize=12, fontweight='bold')
    ax.set_ylabel('Unidades Vendidas', fontsize=12, fontweight='bold')
    ax.set_title('📊 Predicción de Ventas Diarias - Noviembre 2025', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='best', fontsize=10)
    
    # Ajustar límites del eje X
    ax.set_xlim(0.5, 30.5)
    ax.set_xticks(range(1, 31, 2))
    
    plt.tight_layout()
    return fig

# Función principal
def main():
    # Cargar modelo y datos
    modelo = cargar_modelo()
    df_inferencia = cargar_datos()
    
    if modelo is None or df_inferencia is None:
        st.error("❌ No se pudieron cargar los recursos necesarios. Verifica que existan los archivos.")
        return
    
    # SIDEBAR - Controles de simulación
    st.sidebar.markdown("## 🎛️ Controles de Simulación")
    st.sidebar.markdown("---")
    
    # Selector de producto
    productos = sorted(df_inferencia['nombre'].unique())
    producto_seleccionado = st.sidebar.selectbox(
        "🏷️ Selecciona un producto:",
        productos,
        index=0
    )
    
    # Slider de descuento
    ajuste_descuento = st.sidebar.slider(
        "💰 Ajuste de descuento:",
        min_value=-50,
        max_value=50,
        value=0,
        step=5,
        help="Ajusta el descuento en puntos porcentuales"
    )
    st.sidebar.caption(f"Descuento actual: {ajuste_descuento:+d}%")
    
    # Selector de escenario de competencia
    st.sidebar.markdown("### 🏪 Escenario de Competencia")
    escenario = st.sidebar.radio(
        "Ajuste de precios de competencia:",
        ["Actual (0%)", "Competencia -5%", "Competencia +5%"],
        index=0
    )
    
    # Mapear escenario a valor numérico
    escenarios_map = {
        "Actual (0%)": 0,
        "Competencia -5%": -5,
        "Competencia +5%": 5
    }
    escenario_valor = escenarios_map[escenario]
    
    st.sidebar.markdown("---")
    
    # Botón de simulación
    simular = st.sidebar.button("🚀 Simular Ventas", type="primary")
    
    # ZONA PRINCIPAL
    st.markdown(
        f'<div class="main-header"><h1>📈 Dashboard de Simulación - Noviembre 2025</h1>'
        f'<h3>{producto_seleccionado}</h3></div>',
        unsafe_allow_html=True
    )
    
    if simular:
        with st.spinner("⏳ Generando predicciones recursivas..."):
            # Filtrar datos del producto seleccionado
            df_producto = df_inferencia[df_inferencia['nombre'] == producto_seleccionado].copy()
            
            if len(df_producto) == 0:
                st.error(f"❌ No se encontraron datos para {producto_seleccionado}")
                return
            
            # Hacer predicciones recursivas
            df_resultados = predecir_recursivo(
                df_producto, 
                modelo, 
                ajuste_descuento, 
                escenario_valor
            )
            
            # Calcular KPIs
            unidades_totales = int(df_resultados['unidades_predichas'].sum())
            ingresos_totales = df_resultados['ingresos_predichos'].sum()
            precio_promedio = df_resultados['precio_venta'].mean()
            descuento_promedio = df_resultados['descuento_porcentaje'].mean()
            
            # Mostrar KPIs
            st.markdown("### 📊 KPIs Proyectados")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "📦 Unidades Totales",
                    f"{unidades_totales:,}",
                    help="Total de unidades vendidas proyectadas"
                )
            
            with col2:
                st.metric(
                    "💰 Ingresos Totales",
                    f"{ingresos_totales:,.2f} €",
                    help="Ingresos totales proyectados"
                )
            
            with col3:
                st.metric(
                    "🏷️ Precio Promedio",
                    f"{precio_promedio:.2f} €",
                    help="Precio de venta promedio"
                )
            
            with col4:
                st.metric(
                    "🎯 Descuento Promedio",
                    f"{descuento_promedio:.2f}%",
                    help="Descuento promedio aplicado"
                )
            
            st.markdown("---")
            
            # Gráfico de predicción diaria
            st.markdown("### 📈 Predicción Diaria de Ventas")
            fig_pred = crear_grafico_prediccion(df_resultados)
            st.pyplot(fig_pred)
            
            st.markdown("---")
            
            # Tabla detallada
            st.markdown("### 📋 Detalle Diario de Predicciones")
            
            # Preparar tabla para mostrar
            tabla_display = df_resultados[['fecha', 'precio_venta', 'precio_competencia', 
                                           'descuento_porcentaje', 'unidades_predichas', 
                                           'ingresos_predichos']].copy()
            tabla_display['dia_semana'] = df_resultados['dia_semana']
            tabla_display['fecha'] = tabla_display['fecha'].dt.strftime('%d/%m/%Y')
            
            # Renombrar columnas
            tabla_display.columns = ['Fecha', 'Precio Venta (€)', 'Precio Competencia (€)', 
                                     'Descuento (%)', 'Unidades', 'Ingresos (€)', 'Día']
            
            # Reordenar columnas
            tabla_display = tabla_display[['Fecha', 'Día', 'Precio Venta (€)', 
                                           'Precio Competencia (€)', 'Descuento (%)', 
                                           'Unidades', 'Ingresos (€)']]
            
            # Formatear números
            tabla_display['Precio Venta (€)'] = tabla_display['Precio Venta (€)'].map('{:.2f}'.format)
            tabla_display['Precio Competencia (€)'] = tabla_display['Precio Competencia (€)'].map('{:.2f}'.format)
            tabla_display['Descuento (%)'] = tabla_display['Descuento (%)'].map('{:.2f}'.format)
            tabla_display['Unidades'] = tabla_display['Unidades'].astype(int)
            tabla_display['Ingresos (€)'] = tabla_display['Ingresos (€)'].map('{:.2f}'.format)
            
            # Destacar Black Friday
            def destacar_black_friday(row):
                if '28/11/2025' in row['Fecha']:
                    return ['background-color: #ffebee; font-weight: bold'] * len(row)
                return [''] * len(row)
            
            tabla_styled = tabla_display.style.apply(destacar_black_friday, axis=1)
            
            st.dataframe(tabla_styled, width='stretch', height=400)
            
            # Añadir nota sobre Black Friday
            st.info("🛍️ **Black Friday**: 28 de noviembre de 2025 (resaltado en la tabla)")
            
            st.markdown("---")
            
            # Comparativa de escenarios
            st.markdown("### 🔄 Comparativa de Escenarios de Competencia")
            st.caption("Manteniendo el descuento actual, comparamos diferentes escenarios de competencia")
            
            col1, col2, col3 = st.columns(3)
            
            # Calcular escenario actual (0%)
            with st.spinner("Calculando escenario actual..."):
                df_escenario_0 = predecir_recursivo(df_producto, modelo, ajuste_descuento, 0)
                unidades_0 = int(df_escenario_0['unidades_predichas'].sum())
                ingresos_0 = df_escenario_0['ingresos_predichos'].sum()
            
            # Calcular escenario -5%
            with st.spinner("Calculando escenario -5%..."):
                df_escenario_menos5 = predecir_recursivo(df_producto, modelo, ajuste_descuento, -5)
                unidades_menos5 = int(df_escenario_menos5['unidades_predichas'].sum())
                ingresos_menos5 = df_escenario_menos5['ingresos_predichos'].sum()
            
            # Calcular escenario +5%
            with st.spinner("Calculando escenario +5%..."):
                df_escenario_mas5 = predecir_recursivo(df_producto, modelo, ajuste_descuento, 5)
                unidades_mas5 = int(df_escenario_mas5['unidades_predichas'].sum())
                ingresos_mas5 = df_escenario_mas5['ingresos_predichos'].sum()
            
            with col1:
                st.markdown("#### 📊 Sin Cambios (0%)")
                st.metric("Unidades", f"{unidades_0:,}")
                st.metric("Ingresos", f"{ingresos_0:,.2f} €")
            
            with col2:
                st.markdown("#### 📉 Competencia -5%")
                delta_unidades = unidades_menos5 - unidades_0
                delta_ingresos = ingresos_menos5 - ingresos_0
                st.metric("Unidades", f"{unidades_menos5:,}", 
                         delta=f"{delta_unidades:+,}")
                st.metric("Ingresos", f"{ingresos_menos5:,.2f} €",
                         delta=f"{delta_ingresos:+,.2f} €")
            
            with col3:
                st.markdown("#### 📈 Competencia +5%")
                delta_unidades = unidades_mas5 - unidades_0
                delta_ingresos = ingresos_mas5 - ingresos_0
                st.metric("Unidades", f"{unidades_mas5:,}",
                         delta=f"{delta_unidades:+,}")
                st.metric("Ingresos", f"{ingresos_mas5:,.2f} €",
                         delta=f"{delta_ingresos:+,.2f} €")
            
            st.success("✅ Simulación completada exitosamente!")
    
    else:
        st.info("👈 Configura los parámetros en el panel izquierdo y pulsa 'Simular Ventas' para ver las predicciones")
        
        # Mostrar información del producto seleccionado
        df_producto_info = df_inferencia[df_inferencia['nombre'] == producto_seleccionado].iloc[0]
        
        st.markdown("### 📦 Información del Producto Seleccionado")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Categoría", df_producto_info['categoria'])
        with col2:
            st.metric("Subcategoría", df_producto_info['subcategoria'])
        with col3:
            st.metric("Precio Base", f"{df_producto_info['precio_base']:.2f} €")

if __name__ == "__main__":
    main()