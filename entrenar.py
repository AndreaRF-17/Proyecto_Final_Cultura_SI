from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

carpeta_data = Path("data")
archivos = sorted(
    [p for p in carpeta_data.glob("*.csv") if "analitico" not in p.stem.lower()]
)

if not archivos:
    raise FileNotFoundError("No se encontraron archivos .csv en la carpeta 'data'.")

mapa_perfil = {
    "biblioteca_rnbp": "LECTURA_Y_CONOCIMIENTO",
    "bibliotecas": "LECTURA_Y_CONOCIMIENTO",
    "libreria": "LECTURA_Y_CONOCIMIENTO",
    "universidad": "LECTURA_Y_CONOCIMIENTO",
    "museo": "PATRIMONIO_Y_EXHIBICION",
    "galeria": "PATRIMONIO_Y_EXHIBICION",
    "casa_artesania": "PATRIMONIO_Y_EXHIBICION",
    "teatro": "ESCENICO_Y_COMUNITARIO",
    "comp_cine": "ESCENICO_Y_COMUNITARIO",
    "centro_cultural": "ESCENICO_Y_COMUNITARIO",
    "centro_desarrollo_indigena": "ESCENICO_Y_COMUNITARIO",
}

frames = []
for arch in archivos:
    try:
        df_i = pd.read_csv(arch, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        df_i = pd.read_csv(arch, encoding="latin-1", low_memory=False)

    df_i.columns = [c.strip().upper() for c in df_i.columns]

    if "NOM_ENT" not in df_i.columns and "NOM_ENT_CORTO" in df_i.columns:
        df_i["NOM_ENT"] = df_i["NOM_ENT_CORTO"]

    cols_adscr = [c for c in df_i.columns if c.endswith("_ADSCRIPCION")]
    df_i["ADSCRIPCION"] = df_i[cols_adscr[0]] if cols_adscr else "SIN_ADSCRIPCION"

    cols_nombre = [c for c in df_i.columns if c.endswith("_NOMBRE")]
    df_i["NOMBRE_RECINTO"] = df_i[cols_nombre[0]] if cols_nombre else ""

    cols_calle = [c for c in df_i.columns if c.endswith("_CALLE_NUMERO")]
    df_i["DIRECCION"] = df_i[cols_calle[0]] if cols_calle else ""

    cols_colonia = [c for c in df_i.columns if c.endswith("_COLONIA")]
    df_i["COLONIA"] = df_i[cols_colonia[0]] if cols_colonia else ""

    cols_fecha = [c for c in df_i.columns if c.endswith("_FECHA_FUNDACION")]
    if cols_fecha:
        serie_fecha = df_i[cols_fecha[0]]
        df_i["TIENE_FECHA"] = serie_fecha.notna().map(
            {True: "CON_FECHA", False: "SIN_FECHA"}
        )
        df_i["FECHA_FUNDACION"] = serie_fecha
    else:
        df_i["TIENE_FECHA"] = "SIN_FECHA"
        df_i["FECHA_FUNDACION"] = ""

    tipo_espacio = (
        arch.stem.replace("0_", "")
        .replace("_directorio_2026", "")
        .replace("_directorio", "")
        .replace("rnbp", "biblioteca_rnbp")
        .strip()
    )
    df_i["TIPO_ESPACIO"] = tipo_espacio
    df_i["PERFIL_CULTURAL"] = mapa_perfil.get(tipo_espacio, "OTRO_ESPACIO")

    for col in [
        "NOM_ENT",
        "NOM_MUN",
        "NOM_LOC",
        "ADSCRIPCION",
        "TIENE_FECHA",
        "NOMBRE_RECINTO",
        "DIRECCION",
        "COLONIA",
        "FECHA_FUNDACION",
    ]:
        if col not in df_i.columns:
            df_i[col] = ""

    frames.append(
        df_i[
            [
                "NOMBRE_RECINTO",
                "TIPO_ESPACIO",
                "PERFIL_CULTURAL",
                "NOM_ENT",
                "NOM_MUN",
                "NOM_LOC",
                "ADSCRIPCION",
                "TIENE_FECHA",
                "DIRECCION",
                "COLONIA",
                "FECHA_FUNDACION",
            ]
        ]
    )

df_total = pd.concat(frames, ignore_index=True)

features = ["NOM_ENT", "NOM_MUN", "NOM_LOC", "ADSCRIPCION", "TIENE_FECHA"]
target = "PERFIL_CULTURAL"
extra_cols = ["TIPO_ESPACIO", "NOMBRE_RECINTO", "DIRECCION", "COLONIA", "FECHA_FUNDACION"]

for col in features + [target] + extra_cols:
    df_total[col] = (
        df_total[col]
        .fillna("")
        .astype(str)
        .str.strip()
        .replace({"nan": "", "None": "", "NULL": ""})
    )

for col in ["NOM_ENT", "NOM_MUN", "NOM_LOC"]:
    df_total.loc[df_total[col] == "", col] = "SIN_DATO"

df_total.loc[df_total["ADSCRIPCION"] == "", "ADSCRIPCION"] = "SIN_ADSCRIPCION"
df_total.loc[~df_total["TIENE_FECHA"].isin(["CON_FECHA", "SIN_FECHA"]), "TIENE_FECHA"] = "SIN_FECHA"

conteo = df_total[target].value_counts()
df_clean = df_total[df_total[target].isin(conteo[conteo >= 5].index)].copy()

X = df_clean[features]
y = df_clean[target]

preprocesador = ColumnTransformer(
    transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), features)]
)

modelo = Pipeline(
    steps=[
        ("prep", preprocesador),
        ("clf", ExtraTreesClassifier(n_estimators=300, random_state=42, n_jobs=-1)),
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

modelo.fit(X_train, y_train)
acc = accuracy_score(y_test, modelo.predict(X_test))

print(f"Total de registros entrenados: {len(df_clean):,}")
print(f"Features (X): {features}")
print(f"Target (y): {target}")
print(f"Accuracy obtenido: {acc:.2%}")

opciones_limpias = {
    col: sorted({val for val in df_clean[col].unique() if val != ""})
    for col in features
}

directorio = df_clean[
    [
        "NOMBRE_RECINTO",
        "TIPO_ESPACIO",
        "PERFIL_CULTURAL",
        "NOM_ENT",
        "NOM_MUN",
        "NOM_LOC",
        "ADSCRIPCION",
        "TIENE_FECHA",
        "DIRECCION",
        "COLONIA",
        "FECHA_FUNDACION",
    ]
].copy()

joblib.dump(
    {
        "modelo": modelo,
        "accuracy": acc,
        "features": features,
        "target": target,
        "opciones": opciones_limpias,
        "directorio": directorio,
        "total_registros": len(df_clean),
    },
    "modelo_cultura.pkl",
)
print("Guardado exitosamente en modelo_cultura.pkl")