# Documentación del Proyecto

## Arquitectura del Sistema

### Componentes Principales

1. **Procesamiento de Datos** (`src/data/`)
   - Ingesta de datos raw
   - Limpieza y validación
   - Transformaciones iniciales

2. **Ingeniería de Características** (`src/features/`)
   - Creación de variables derivadas
   - Encoding de variables categóricas
   - Escalado de features

3. **Modelado** (`src/models/`)
   - Entrenamiento de modelos
   - Validación cruzada
   - Optimización de hiperparámetros

4. **Aplicación Web** (`app/`)
   - Interface de usuario con Streamlit
   - Visualizaciones interactivas
   - Predicciones en tiempo real

## Flujo de Trabajo

```mermaid
graph TD
    A[Datos Raw] --> B[Procesamiento]
    B --> C[Feature Engineering]
    C --> D[Entrenamiento]
    D --> E[Validación]
    E --> F[Modelo Final]
    F --> G[Aplicación Web]
```

## Modelos Implementados

### 1. Linear Regression
- **Uso**: Baseline y interpretabilidad
- **Ventajas**: Simple, rápido, interpretable
- **Desventajas**: Limitado para relaciones no lineales

### 2. Random Forest
- **Uso**: Modelo robusto para datos tabulares
- **Ventajas**: Maneja overfitting, feature importance
- **Desventajas**: Menos interpretable que linear regression

### 3. XGBoost
- **Uso**: Modelo de alta performance
- **Ventajas**: Excelente performance, regularización
- **Desventajas**: Requiere tuning de hiperparámetros

### 4. Prophet (Facebook)
- **Uso**: Series temporales con estacionalidad
- **Ventajas**: Maneja holidays, tendencias automáticamente
- **Desventajas**: Específico para series temporales

## Métricas de Evaluación

### Métricas de Regresión
- **MAE (Mean Absolute Error)**: Error promedio absoluto
- **RMSE (Root Mean Square Error)**: Penaliza errores grandes
- **MAPE (Mean Absolute Percentage Error)**: Error porcentual
- **R² Score**: Varianza explicada por el modelo

### Validación
- **Time Series Split**: Para datos temporales
- **Cross Validation**: Para validación robusta
- **Hold-out Test**: Set de prueba final

## Configuración del Entorno

### Dependencias Principales
```
pandas>=1.5.0
numpy>=1.24.0
scikit-learn>=1.2.0
streamlit>=1.28.0
plotly>=5.17.0
```

### Variables de Entorno
```
MODEL_PATH=models/trained/
DATA_PATH=data/processed/
LOG_LEVEL=INFO
```

## Guía de Despliegue

### Desarrollo Local
```bash
streamlit run app/main.py
```

### Producción
- Configurar servidor web (nginx)
- Usar Docker para containerización
- Implementar CI/CD pipeline

## Troubleshooting

### Problemas Comunes

1. **Error de importación de módulos**
   - Verificar PYTHONPATH
   - Instalar dependencias: `pip install -r requirements.txt`

2. **Datos faltantes**
   - Verificar formato de fechas
   - Comprobar columnas requeridas

3. **Performance lenta**
   - Usar cache de Streamlit
   - Optimizar queries de datos
   - Reducir tamaño de dataset para demo

## Mejoras Futuras

- [ ] Implementar más modelos (LSTM, ARIMA)
- [ ] Agregar detección de anomalías
- [ ] Implementar A/B testing
- [ ] Agregar monitoreo de modelo
- [ ] Integrar con base de datos
- [ ] Implementar API REST