# Gamma o hadrón: clasificación de eventos del telescopio MAGIC

Trabajo final de la materia **Minería de Datos y Aprendizaje Automatizado** (Licenciatura en Ciencia de datos - Universidad Nacional de La Plata). 

Conextualización: A partir de los parámetros de la imagen que deja una lluvia de partículas en la cámara del telescopio MAGIC, el objetivo es distinguir los eventos originados por **rayos gamma** (la señal) de los originados por **hadrones** (el ruido de fondo).

El trabajo recorre el proceso completo: análisis exploratorio, clasificación supervisada, ensambles por stacking, interpretación de árboles y clustering, con validación cruzada estratificada, comparación estadística entre modelos y un conjunto de test que se usó una sola vez al final.

## Equipo

**Trabajo grupal**: Ana Nogueira, Dario Micheli, Delfina González, Noemí Gudiño y Pablo Luberriaga.

**Mi aporte:** diseñé e implementé el stacking con validación cruzada anidada (verificado contra `StackingClassifier` de scikit-learn), la comparación de meta-modelos, la búsqueda de hiperparámetros y la elección de la ejecución representativa, la comparación estadística con los modelos del punto 2, el análisis en la zona de falsos positivos bajos y la prueba adicional con Gradient Boosting.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-datos-150458?logo=pandas&logoColor=white)

## Resultados principales

| Modelo | AUC (validación cruzada) | AUC (test) | Gammas detectados con ~5 % de falsos positivos (test) |
|---|---|---|---|
| KNN (mejor ejecución) | 0,916 | 0,919 | 55 % |
| Random Forest (mejor ejecución) | 0,931 | 0,939 | 60 % |
| Stacking (logística sobre 10 modelos) | 0,932 | 0,940 | 62 % |
| Stacking + Gradient Boosting | **0,935** | **0,942** | **62,5 %** |

La conclusión central: **se puede distinguir gamma de hadrón, pero no por completo**. Modelos muy distintos llegan al mismo techo de AUC (0,92 a 0,94) porque hay hadrones cuyas imágenes son prácticamente iguales a las de un gamma. El límite lo ponen los datos, no la técnica.

## Dataset

[MAGIC Gamma Telescope](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope), UCI Machine Learning Repository: 19.020 eventos simulados, 10 atributos numéricos (los parámetros de Hillas de la elipse que forma la imagen) y una clase binaria. Después de eliminar 27 filas con faltantes y 115 duplicados quedaron 18.878 eventos, 65 % gammas y 35 % hadrones.

Como la proporción de clases es simulada y aceptar un hadrón como gamma contamina la observación, la accuracy no es una buena medida. Usamos el **AUC** como métrica principal y el **porcentaje de gammas detectados con un 5 % de falsos positivos** como medida cercana al uso real del telescopio.

## Qué se hizo

**1. Análisis exploratorio.** Calidad de datos (faltantes analizados con el test exacto de Fisher, duplicados, reglas físicas), distribuciones, outliers por clase y correlaciones. `fAlpha`, el ángulo de la elipse respecto del centro de la cámara, es el atributo más discriminante, y tiene una explicación física: los gammas vienen de la fuente hacia la que apunta el telescopio.

**2. Clasificación: Random Forest y KNN.** Selección de atributos por filtrado (información mutua) y por empaquetado (RFE, eliminación hacia atrás), análisis de sensibilidad de hiperparámetros y `GridSearchCV`, con cinco ejecuciones por técnica. Comparación con el **test t pareado corregido de Nadeau y Bengio**, porque los folds de validación cruzada comparten el 75 % de las filas y el test común da p-valores optimistas. Random Forest supera a KNN en todas las métricas salvo el recall, sobre todo en especificidad (0,75 contra 0,64).

**3. Stacking con validación cruzada anidada.** Los diez modelos del punto anterior funcionan como modelos débiles y un meta-modelo aprende a combinarlos con predicciones *out-of-fold*. Comparamos ocho meta-modelos, buscamos hiperparámetros y elegimos la ejecución representativa con la regla del error estándar. La mejora sobre Random Forest es consistente pero chica: los modelos débiles están correlacionados 0,96 y se equivocan en los mismos eventos. Sumar un modelo de otra familia (Gradient Boosting) aportó más que cualquier ajuste del meta-modelo.

![Comparación de stacking, Random Forest y KNN](img/comparacion_tecnicas.png)

**4. Árboles del Random Forest.** Análisis de cinco árboles con raíces distintas: atributos, profundidad, pureza de las hojas y reglas de los primeros niveles. La raíz cambia, pero `fAlpha` es el atributo más importante en todos los árboles analizados. Cada árbol solo acierta alrededor del 80 % en test y el bosque, el 88 %.

**5. Clustering.** K-means y DBSCAN sobre los atributos estandarizados, sin usar la clase, evaluados con métricas internas (Silhouette, Davies-Bouldin) y externas (pureza, índice de Rand ajustado). Los algoritmos encuentran estructura, pero no la clase: K-means agrupa por tamaño del evento y DBSCAN separa lo denso de lo raro.

![Clase real, K-means y DBSCAN sobre las dos primeras componentes principales](img/clustering_pca.png)

## Lo que dejó el trabajo

- **El umbral importa tanto como el modelo.** Con el umbral de 0,5, Random Forest acepta uno de cada cuatro hadrones. Fijándolo con probabilidades de validación para un 5 % de falsos positivos, esa tasa se sostiene en test.
- **En un ensamble, la diversidad vale más que la complejidad.** El meta-modelo más simple, una regresión logística, fue el mejor, y un promedio simple rindió casi igual.
- **Cuando las diferencias son de milésimas, conviene elegir lo más simple.** La configuración que ganó la búsqueda en validación cruzada fue la peor de las cinco en test.
- **Hay un límite en los datos.** Los modelos dejan una cola de hadrones con probabilidad alta que ninguno separa.

![Probabilidad asignada por el stacking a cada clase](img/cola_hadrones.png)

## Estructura del repositorio

```
├── Trabajo_final_MyAA.ipynb    # notebook completo: código, tablas, gráficos y conclusiones
├── Informe_TP_MAGIC.pdf        # informe escrito del trabajo
├── Datos.txt                   # dataset original (UCI, licencia CC BY 4.0)
├── img/                        # figuras usadas en este README
└── README.md
```

## Cómo ejecutarlo

```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn joblib
jupyter notebook Trabajo_final_MyAA.ipynb
```

El notebook lee el dataset desde `Datos.txt`, en la raíz del repositorio, y corre de punta a punta con semilla fija. Los cálculos más lentos se guardan en la carpeta `cache_tp`. Para recalcular todo desde cero, poné `USAR_CACHE = False` en la celda de constantes o borrá esa carpeta.

