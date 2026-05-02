import os
import numpy as np
import pandas as pd
import kagglehub
from sklearn.impute import SimpleImputer
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping

# ==================================================
# CONFIGURACION GENERAL
# ==================================================
IMG_SIZE = (28, 28) # El dataset ya está en 28x28, pero esta variable se puede ajustar si se decide usar un tamaño diferente.
BATCH = 32 # Tamaño de batch para el entrenamiento, un valor común que equilibra eficiencia y estabilidad del entrenamiento.
EPOCHS = 50 # Número máximo de épocas para el entrenamiento, con EarlyStopping para evitar overfitting si el modelo deja de mejorar en la validación.
SEED = 42 # Semilla para reproducibilidad, asegurando que las divisiones de datos y cualquier operación aleatoria sean consistentes entre ejecuciones.
N_CLASSES = 7 # Número de clases en el dataset HAM10000, que incluye 7 tipos diferentes de lesiones cutáneas.
IMAGE_SHAPE = (28, 28, 3) # Forma de las imágenes en el dataset, con 3 canales para RGB. Esta variable se utiliza para redimensionar las imágenes y definir la entrada de la rama de imagen en el modelo multimodal.

# ==================================================
# 1. CARGA Y PREPARACION DE DATOS
# ==================================================

features = ['age', 'sex', 'localization']  # quitamos dx_type para evitar leakage
num_cols = ['age']
cat_cols = ['sex', 'localization']
#Utilizamos el archivo hmnist_28_28_RGB.csv, que contiene las imágenes dermatológicas en array de píxeles. 
def load_datasets():
    dataset_path = kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")

    metadata = pd.read_csv(
        os.path.join(dataset_path, "HAM10000_metadata.csv"),
        on_bad_lines="skip",
    )
    image_df = pd.read_csv(
        os.path.join(dataset_path, "hmnist_28_28_RGB.csv"),
        on_bad_lines="skip",
    )

    return metadata, image_df

# Limpiamos y preprocesamos la metadata, normalizando texto, manejando valores faltantes y corrigiendo edades anómalas.
def clean_metadata(metadata):
    df = metadata.copy()

    df["sex"] = df["sex"].astype(str).str.strip().str.lower()
    df["sex"] = df["sex"].replace({"unknown": np.nan, "nan": np.nan})

    df["localization"] = df["localization"].astype(str).str.strip().str.lower()
    df["dx_type"] = df["dx_type"].astype(str).str.strip().str.lower()
    df.loc[df["age"] > 120, "age"] = np.nan

    return df

# Reconstruimos las matrices  de forma tensorial (28,28,3) para entrenar las redes convolucionales.
def load_images(image_df):
    pixel_columns = [col for col in image_df.columns if col.startswith("pixel")]
    # Normalizamos los valores de píxeles a [0,1] dividiendo por 255, y convertimos a float32 para eficiencia en TensorFlow.
    images_array = image_df[pixel_columns].to_numpy(dtype=np.float32) / 255.0
    # Redimensionamos el array de imágenes a la forma (num_samples, 28, 28, 3) para que sea compatible con las CNNs.
    images = images_array.reshape((-1, *IMAGE_SHAPE))
    labels = image_df["label"].to_numpy(dtype=np.int32)

    return images, labels

# Aseguramos que metadata, imágenes y etiquetas estén alineados, recortando al mínimo común si es necesario.
def align_modalities(metadata, images, labels):
    sample_count = min(len(metadata), len(images), len(labels))
    # Si las longitudes no coinciden, recortamos a la longitud mínima para evitar desalineación entre las modalidades.
    if len(metadata) != len(images) or len(images) != len(labels):
        print(
            "Aviso: metadata e imagenes no tienen la misma longitud. "
            f"Se recortan a {sample_count} muestras para mantener alineacion."
        )

    return (
        metadata.iloc[:sample_count].reset_index(drop=True),
        images[:sample_count],
        labels[:sample_count],
    )

# Dividimos el dataset en entrenamiento, validación y prueba, manteniendo la proporción de clases con stratify.
def split_data(metadata, images, labels):
    # Primero dividimos el dataset en un 80% para entrenamiento y un 20% para validación/prueba, manteniendo la proporción de clases con stratify.
    train_idx, temp_idx = train_test_split(
        np.arange(len(metadata)),
        test_size=0.2,
        stratify=labels,
        random_state=SEED,
    )
    # Dividimos el 20% restante en partes iguales para validación y prueba, manteniendo la proporción de clases con stratify.
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.5,
        stratify=labels[temp_idx],
        random_state=SEED,
    )
    # Creamos un diccionario para almacenar los splits de metadata, imágenes y etiquetas, facilitando el acceso 
    # a cada conjunto durante el entrenamiento y evaluación.
    splits = {
        "train_df": metadata.iloc[train_idx].reset_index(drop=True),
        "val_df": metadata.iloc[val_idx].reset_index(drop=True),
        "test_df": metadata.iloc[test_idx].reset_index(drop=True),
        "X_train_images": images[train_idx],
        "X_val_images": images[val_idx],
        "X_test_images": images[test_idx],
        "y_train": labels[train_idx],
        "y_val": labels[val_idx],
        "y_test": labels[test_idx],
    }

    return splits

# Construimos un preprocesador para los datos tabulares, imputando valores faltantes y aplicando one-hot encoding a 
# las variables categóricas, y escalado a la variable numérica.
def build_tabular_preprocessor():
    # Definimos las columnas categóricas y numéricas para el preprocesamiento, lo que permite aplicar transformaciones específicas a cada tipo de dato.
    categorical_cols = ["dx_type", "sex", "localization"]
    numeric_cols = ["age"]
    # Construimos un ColumnTransformer que aplica un pipeline de imputación y one-hot encoding a las columnas categóricas, y un pipeline 
    # de imputación y escalado a las columnas numéricas, preparando los datos tabulares para el entrenamiento del modelo.
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            ),
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
        ]
    )

    return preprocessor, categorical_cols + numeric_cols

# ==================================================
# 2. FUNCIONES DE IMAGEN
# ==================================================
# Cargamos y preprocesamos las imágenes, normalizando los píxeles a [0,1] y redimensionando a IMG_SIZE.
def load_image(path):
    img = tf.io.read_file(path)
    # Decodificamos la imagen JPEG, asegurándonos de que tenga 3 canales (RGB), y luego la redimensionamos a las dimensiones especificadas por IMG_SIZE.
    img = tf.image.decode_jpeg(img, channels=3)
    # Redimensionamos la imagen a las dimensiones especificadas por IMG_SIZE, y normalizamos los valores de píxeles a [0,1] dividiendo por 255.0.
    img = tf.image.resize(img, IMG_SIZE)
    # Normalizamos los valores de píxeles a [0,1] dividiendo por 255.0, y convertimos a float32 para eficiencia en TensorFlow.
    img = tf.cast(img, tf.float32) / 255.0
    return img

# ==================================================
# 3. DATASET Y AUMENTOS
# ==================================================
# Creamos un dataset de TensorFlow que combina las características tabulares y las imágenes, aplicando aumentos de datos a las imágenes durante el entrenamiento.
def make_ds(tab, paths, y, train=False):
    # Definimos una secuencia de aumentos de datos para las imágenes
    augment = tf.keras.Sequential([
    layers.RandomFlip('horizontal'),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.05)
    ])
    # Creamos un dataset de TensorFlow a partir de las características tabulares, las rutas de las imágenes y las etiquetas, 
    # y aplicamos la función de mapeo para cargar y aumentar las imágenes durante el entrenamiento.
    ds = tf.data.Dataset.from_tensor_slices((tab.astype('float32'), paths, y))
    def f(tab_x, path_x, y_x):
        img = load_image(path_x)
        if train:
            img = augment(img)
        return (tab_x, img), y_x
    ds = ds.map(f, num_parallel_calls=tf.data.AUTOTUNE)
    if train:
        ds = ds.shuffle(1024, seed=SEED)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)

# ==================================================
# 4. MODELO TABULAR
# ==================================================
# Construimos un modelo simple para los datos tabulares, con capas densas y dropout para evitar overfitting, y una capa de salida con softmax para clasificación multiclase.
def build_tabular(input_dim):
    inp = layers.Input(shape=(input_dim,))
    # Agregamos una serie de capas densas con activación relu, seguidas de capas de dropout para evitar el 
    # overfitting, y finalmente una capa de salida con activación softmax para clasificación multiclase.
    x = layers.Dense(64, activation='relu')(inp)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation='relu')(x)
    out = layers.Dense(N_CLASSES, activation='softmax')(x)
    return Model(inp, out, name='tabular_model')

# ==================================================
# 5. MODELO IMAGEN CNN
# ==================================================
# Construimos una CNN simple para las imágenes, con varias capas convolucionales, pooling y dropout, seguida de una capa densa para la clasificación.
# son suficientes para teenr buen accuracy dado que el tamaño del dataset es relativamente pequeño, evitamos también el overfitting.
def build_image():
    # La entrada del modelo es una imagen de tamaño IMG_SIZE con 3 canales (RGB)
    inp = layers.Input(shape=(*IMG_SIZE,3))
    #  Agregamos una serie de capas convolucionales con activación relu y padding 'same' para mantener las dimensiones, seguidas de capas de pooling para reducir la dimensionalidad,
    x = layers.Conv2D(32,3,padding='same',activation='relu')(inp)
    x = layers.MaxPool2D()(x)
    x = layers.Conv2D(64,3,padding='same',activation='relu')(x)
    x = layers.MaxPool2D()(x)
    x = layers.Conv2D(128,3,padding='same',activation='relu')(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(N_CLASSES, activation='softmax')(x)
    return Model(inp, out, name='image_model')

# ==================================================
# 6. EARLY FUSION 
# ==================================================
# Construimos un modelo de early fusion que combina las características internas de la rama tabular y la rama de imagen 
# antes de la capa de salida, permitiendo que el modelo aprenda interacciones entre ambas modalidades.
def build_early_fusion(tab_dim):
    tab_in = layers.Input(shape=(tab_dim,))
    t = layers.Dense(64, activation='relu')(tab_in)

    img_in = layers.Input(shape=(*IMG_SIZE,3))
    x = layers.Conv2D(32,3,activation='relu',padding='same')(img_in)
    x = layers.MaxPool2D()(x)
    x = layers.Conv2D(64,3,activation='relu',padding='same')(x)
    x = layers.GlobalAveragePooling2D()(x)

    fusion = layers.concatenate([t, x])
    z = layers.Dense(128, activation='relu')(fusion)
    z = layers.Dropout(0.4)(z)
    out = layers.Dense(N_CLASSES, activation='softmax')(z)
    return Model([tab_in, img_in], out, name='early_fusion_model')

# ==================================================
# 7. LATE FUSION 
# ==================================================
# Construimos un modelo de late fusion que toma las salidas de ambos modelos (tabular e imagen) y las combina mediante un promedio, 
# permitiendo que cada rama aprenda de forma independiente antes de fusionar sus predicciones.
def build_late_fusion(tab_model, img_model, tab_dim):
    tab_in = layers.Input(shape=(tab_dim,))
    img_in = layers.Input(shape=(*IMG_SIZE,3))
    p1 = tab_model(tab_in)
    p2 = img_model(img_in)
    out = layers.Average()([p1, p2])
    return Model([tab_in, img_in], out, name='late_fusion_model')

# ==================================================
# 8. ENTRENAMIENTO Y EVALUACION
# ==================================================
# Compilamos el modelo con el optimizador Adam, la función de pérdida de entropía cruzada categórica y 
# métricas de precisión y AUC para evaluar el rendimiento en clasificación multiclase.
def compile_model(model):
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc', multi_label=False)]
    )

# Evaluamos el modelo en el conjunto de prueba, adaptando la evaluación según el tipo de modelo 
# (tabular, imagen o multimodal) y mostrando las métricas de pérdida, precisión y AUC.
def evaluate_model(model, X_test_images, X_test_tab, y_test_onehot, y_test):
    model_name = model.name
    
    if model_name == "tabular_model":
        # Evaluamos solo con los datos tabulares, pasando X_test_tab como entrada y y_test_onehot como etiquetas 
        test_loss, test_accuracy, test_auc = model.evaluate(
            X_test_tab,
            y_test_onehot,
            verbose=1
        )
    elif model_name == "image_model":
        # Evaluamos solo con las imágenes, pasando X_test_images como entrada y y_test_onehot como etiquetas
        test_loss, test_accuracy, test_auc = model.evaluate(
            X_test_images,
            y_test_onehot,
            verbose=1
        )
    else:
        # Para los modelos de fusión (early y late), evaluamos con ambas entradas tabular e imagen y las etiquetas correspondientes
        test_loss, test_accuracy, test_auc = model.evaluate(
            [X_test_tab, X_test_images],
            y_test_onehot,
            verbose=1
        )
    
    print(f"[{model_name}] Test Loss: {test_loss:.4f}, Accuracy: {test_accuracy:.4f}, AUC: {test_auc:.4f}")
# Construimos callbacks para el entrenamiento, incluyendo EarlyStopping para detener el entrenamiento si la validación no mejora durante 
# 10 épocas, y ReduceLROnPlateau para reducir la tasa de aprendizaje si la validación no mejora durante 5 épocas.
def build_callbacks():
    return [
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
    ]
# Entrenamos cada modelo (tabular, imagen, early fusion y late fusion) utilizando los conjuntos de entrenamiento y 
# validación correspondientes, y evaluamos su rendimiento en el conjunto de prueba
def train_models(tab_model, img_model, early, late, X_train_tab, y_train_onehot, X_val_tab, y_val_onehot, splits, X_test_tab, y_test_onehot):
     # Train tabular model
    print("\n" + "="*50)
    print("TRAINING TABULAR MODEL")
    print("="*50)
    compile_model(tab_model)
    # Entrenamos los modelos utilizando las características de entrenamiento de cada uno, construimos el callback 
    # con la función build_callbacks y hacemos la evaluación llamando a la función evaluate_model
    tab_model.fit(
        X_train_tab,
        y_train_onehot,
        validation_data=(X_val_tab, y_val_onehot),
        epochs=EPOCHS,
        batch_size=BATCH,
        callbacks=build_callbacks(),
        verbose=2,
    )
    evaluate_model(
        tab_model,
        splits["X_test_images"],
        X_test_tab,
        y_test_onehot,
        splits["y_test"],
    )

    print("\n" + "="*50)
    print("TRAINING IMAGE MODEL")
    print("="*50)
    compile_model(img_model)
    img_model.fit(
        splits["X_train_images"],
        y_train_onehot,
        validation_data=(splits["X_val_images"], y_val_onehot),
        epochs=EPOCHS,
        batch_size=BATCH,
        callbacks=build_callbacks(),
        verbose=2,
    )
    evaluate_model(
        img_model,
        splits["X_test_images"],
        X_test_tab,
        y_test_onehot,
        splits["y_test"],
    )
    
    print("\n" + "="*50)
    print("TRAINING EARLY FUSION MODEL")
    print("="*50)
    compile_model(early)
    early.fit(
        [X_train_tab, splits["X_train_images"]],
        y_train_onehot,
        validation_data=([X_val_tab, splits["X_val_images"]], y_val_onehot),
        epochs=EPOCHS,
        batch_size=BATCH,
        callbacks=build_callbacks(),
        verbose=2,
    )
    evaluate_model(
        early,
        splits["X_test_images"],
        X_test_tab,
        y_test_onehot,
        splits["y_test"],
    )
    
    # Train late fusion model
    print("\n" + "="*50)
    print("TRAINING LATE FUSION MODEL")
    print("="*50)
    compile_model(late)
    late.fit(
        [X_train_tab, splits["X_train_images"]],
        y_train_onehot,
        validation_data=([X_val_tab, splits["X_val_images"]], y_val_onehot),
        epochs=EPOCHS,
        batch_size=BATCH,
        callbacks=build_callbacks(),
        verbose=2,
    )
    evaluate_model(
        late,
        splits["X_test_images"],
        X_test_tab,
        y_test_onehot,
        splits["y_test"],
    )

# ==================================================
# 9.  PRINCIPAL
# ==================================================
def main():
    metadata, image_df = load_datasets()
    metadata = clean_metadata(metadata)
    images, labels = load_images(image_df)
    metadata, images, labels = align_modalities(metadata, images, labels)

    print(f"Metadata: {metadata.shape}")
    print(f"Imagenes: {images.shape}")
    print(f"Labels: {labels.shape}")
    print(f"Distribucion de clases: {np.bincount(labels)}")

    splits = split_data(metadata, images, labels)
    preprocessor, tabular_cols = build_tabular_preprocessor()

    X_train_tab = preprocessor.fit_transform(splits["train_df"][tabular_cols]).astype("float32")
    X_val_tab = preprocessor.transform(splits["val_df"][tabular_cols]).astype("float32")
    X_test_tab = preprocessor.transform(splits["test_df"][tabular_cols]).astype("float32")

    num_classes = len(np.unique(labels))
    y_train_onehot = tf.keras.utils.to_categorical(splits["y_train"], num_classes)
    y_val_onehot = tf.keras.utils.to_categorical(splits["y_val"], num_classes)
    y_test_onehot = tf.keras.utils.to_categorical(splits["y_test"], num_classes)

    tab_model = build_tabular(X_train_tab.shape[1])
    img_model = build_image()
    early = build_early_fusion(X_train_tab.shape[1])
    late = build_late_fusion(tab_model, img_model, X_train_tab.shape[1])
    print("\nResumen rama convolucional:")
    img_model.summary()

    print("\nResumen rama tabular:")
    tab_model.summary()

    print("\nResumen early fusion:")
    early.summary()

    print("\nResumen modelo multimodal:")
    late.summary()
    train_models(
        tab_model,
        img_model,
        early,
        late,
        X_train_tab,
        y_train_onehot,
        X_val_tab,
        y_val_onehot,
        splits,
        X_test_tab,
        y_test_onehot
    )
    compute_class_weight(
        class_weight="balanced",
        classes=np.unique(splits["y_train"]),
        y=splits["y_train"],
    )
if __name__ == "__main__":
    main()
