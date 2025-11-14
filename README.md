# Proyecto de Forecasting de Ventas

## Descripción
Este proyecto implementa un sistema completo de Machine Learning para el pronóstico de ventas, incluyendo análisis exploratorio de datos, modelado predictivo y una aplicación web interactiva desarrollada con Streamlit.

## Estructura del Proyecto

```
ForeCastingVentas/
├── data/                   # Datos del proyecto
│   ├── raw/               # Datos originales sin procesar
│   ├── processed/         # Datos procesados y limpios
│   └── external/          # Datos externos de terceros
├── notebooks/             # Jupyter Notebooks
│   ├── exploratory/       # Análisis exploratorio de datos
│   └── modeling/          # Desarrollo de modelos
├── src/                   # Código fuente
│   ├── data/              # Scripts de procesamiento de datos
│   ├── features/          # Ingeniería de características
│   ├── models/            # Modelos de ML
│   └── visualization/     # Visualizaciones
├── models/                # Modelos entrenados
│   ├── trained/           # Modelos finales
│   └── artifacts/         # Artefactos del modelo
├── app/                   # Aplicación Streamlit
│   ├── pages/             # Páginas de la aplicación
│   └── utils/             # Utilidades de la app
├── tests/                 # Tests unitarios
├── docs/                  # Documentación
├── config/                # Archivos de configuración
├── requirements.txt       # Dependencias Python
├── .gitignore            # Archivos ignorados por Git
└── README.md             # Este archivo
```

## Instalación

1. Clona el repositorio:
```bash
git clone <url-del-repositorio>
cd ForeCastingVentas
```

2. Crea un entorno virtual:
```bash
python -m venv venv
venv\Scripts\activate  # En Windows
# source venv/bin/activate  # En Linux/Mac
```

3. Instala las dependencias:
```bash
pip install -r requirements.txt
```

## Uso

### 1. Procesamiento de Datos
Coloca tus datos raw en la carpeta `data/raw/` y ejecuta los scripts de procesamiento:

```bash
python src/data/make_dataset.py
```

### 2. Análisis Exploratorio
Abre los notebooks en `notebooks/exploratory/` para realizar el análisis de datos.

### 3. Entrenamiento de Modelos
Ejecuta los notebooks en `notebooks/modeling/` para entrenar los modelos.

### 4. Aplicación Web
Ejecuta la aplicación Streamlit:

```bash
streamlit run app/main.py
```

## Funcionalidades Principales

- **Análisis Exploratorio**: Visualizaciones y estadísticas descriptivas
- **Preprocesamiento**: Limpieza y transformación de datos
- **Modelado**: Implementación de múltiples algoritmos de ML
- **Evaluación**: Métricas de rendimiento y validación
- **Aplicación Web**: Interface interactiva para predicciones

## Modelos Implementados

- Linear Regression
- Random Forest
- XGBoost
- LSTM (para series temporales)
- Prophet (Facebook)
- ARIMA

## Métricas de Evaluación

- MAE (Mean Absolute Error)
- RMSE (Root Mean Square Error)
- MAPE (Mean Absolute Percentage Error)
- R² Score

## Contribución

1. Fork el proyecto
2. Crea una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## Licencia

Este proyecto está bajo la Licencia MIT - ver el archivo [LICENSE](LICENSE) para más detalles.

## Contacto

Tu Nombre - tu.email@ejemplo.com

Link del Proyecto: [https://github.com/tu-usuario/ForeCastingVentas](https://github.com/tu-usuario/ForeCastingVentas)