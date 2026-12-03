import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from groq import Groq

st.set_page_config(
    page_title="Cultura • Solución Predictiva",
    page_icon="🏛️",
    layout="wide",
)

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #FFF7FA 0%, #F7F2FF 55%, #F2FBF5 100%);
            color: #4A3548;
        }
        .soft-banner {
            background: linear-gradient(120deg, #FFE5EC 0%, #F3E8FF 55%, #E7F7EE 100%);
            border: 2px solid #F4C4D4;
            border-radius: 24px;
            padding: 2.2rem 1.8rem 1.5rem 1.8rem;
            margin-top: 0.6rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 8px 22px rgba(183, 132, 167, 0.12);
        }
        .soft-pill {
            display: inline-block;
            background: #FFFFFF;
            color: #7A496E;
            border: 1.5px solid #F4B8CC;
            padding: 0.22rem 0.85rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }
        .recinto-card {
            background: #FFFFFF;
            border: 1.5px solid #EADCF8;
            border-left: 5px solid #E598B8;
            border-radius: 16px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 4px 12px rgba(164, 142, 196, 0.08);
        }
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 2px solid #F7D4E0;
            border-radius: 18px;
            padding: 0.9rem 1rem;
            box-shadow: 0 4px 12px rgba(244, 184, 204, 0.16);
        }
        div[data-testid="stMetric"] label {
            color: #7D5A76 !important;
            font-weight: 600;
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            color: #4A3548 !important;
            font-size: 1.28rem !important;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #F497B6 0%, #C8A2F8 100%);
            color: #362034;
            border: none;
            border-radius: 999px;
            font-weight: 700;
            padding: 0.55rem 1.5rem;
            box-shadow: 0 6px 14px rgba(200, 162, 248, 0.30);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="soft-banner">
        <span class="soft-pill">Categoría 04: Cultura • datos.gob.mx</span>
        <h1 style="margin:0; font-family: Georgia, serif; color:#4A3548;">Espacios Culturales: Predicción e Impacto Social</h1>
        <p style="margin:0.4rem 0 0; color:#6D546B; font-size:0.96rem;">
            Análisis territorial de museos, bibliotecas, foros escénicos y centros culturales para impulsar la participación y el desarrollo comunitario.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

ETIQUETAS_PERFIL = {
    "ESCENICO_Y_COMUNITARIO": "Escénico y comunitario",
    "LECTURA_Y_CONOCIMIENTO": "Lectura y conocimiento",
    "PATRIMONIO_Y_EXHIBICION": "Patrimonio y exhibición",
    "OTRO_ESPACIO": "Otro espacio cultural",
}

ETIQUETAS_TIPO = {
    "museo": "Museo",
    "biblioteca_rnbp": "Biblioteca Pública (RNBP)",
    "bibliotecas": "Biblioteca",
    "centro_cultural": "Centro Cultural",
    "teatro": "Teatro",
    "comp_cine": "Complejo Cinematográfico",
    "galeria": "Galería",
    "libreria": "Librería",
    "casa_artesania": "Casa de Artesanías",
    "universidad": "Espacio Universitario",
    "centro_desarrollo_indigena": "Centro de Desarrollo Indígena",
}

ETIQUETAS_FECHA = {
    "CON_FECHA": "Sí",
    "SIN_FECHA": "No",
}

GRUPOS_BUSQUEDA = {
    "Todos los espacios": None,
    "Museos": ["museo"],
    "Bibliotecas": ["biblioteca_rnbp", "bibliotecas"],
    "Centros Culturales y Comunitarios": ["centro_cultural", "centro_desarrollo_indigena"],
    "Teatros y Cines": ["teatro", "comp_cine"],
    "Casas de Artesanías": ["casa_artesania"],
    "Galerías y Librerías": ["galeria", "libreria"],
}

PERFIL_POR_CATEGORIA = {
    "Museos": "PATRIMONIO_Y_EXHIBICION",
    "Bibliotecas": "LECTURA_Y_CONOCIMIENTO",
    "Centros Culturales y Comunitarios": "ESCENICO_Y_COMUNITARIO",
    "Teatros y Cines": "ESCENICO_Y_COMUNITARIO",
    "Casas de Artesanías": "PATRIMONIO_Y_EXHIBICION",
    "Galerías y Librerías": "LECTURA_Y_CONOCIMIENTO",
}


def formatear_perfil(valor: str) -> str:
    return ETIQUETAS_PERFIL.get(str(valor), str(valor).replace("_", " ").capitalize())


def formatear_tipo(valor: str) -> str:
    return ETIQUETAS_TIPO.get(str(valor), str(valor).replace("_", " ").capitalize())


def limpiar_texto_opcion(valor: str) -> str:
    texto = str(valor).strip()
    if texto in ("", "SIN_DATO", "SIN_ADSCRIPCION"):
        return "No especificado"
    if texto.startswith("(") and texto.endswith(")"):
        texto = texto[1:-1].strip()
    return texto


def escapar_pesos(texto: str) -> str:
    return texto.replace("$", "\\$")


def ajustar_probabilidades_por_tipo(
    clases_raw: list[str], probs_base: np.ndarray, categoria: str
) -> np.ndarray:
    probs = np.array(probs_base, dtype=float)
    perfil_objetivo = PERFIL_POR_CATEGORIA.get(categoria)
    if perfil_objetivo is None:
        return probs / probs.sum() if probs.sum() > 0 else probs

    afinidad = np.array(
        [0.72 if str(c) == perfil_objetivo else 0.09 for c in clases_raw],
        dtype=float,
    )
    afinidad = afinidad / afinidad.sum()
    combinadas = 0.45 * probs + 0.55 * afinidad
    return combinadas / combinadas.sum()


@st.cache_resource
def cargar_paquete():
    return joblib.load("modelo_cultura.pkl")


def obtener_candidatos_groq(client: Groq) -> list[str]:
    modelos = client.models.list().data
    excluir = ("whisper", "guard", "tts", "playai", "embed")
    activos_chat = [
        m.id
        for m in modelos
        if getattr(m, "active", True) and not any(bad in m.id.lower() for bad in excluir)
    ]
    preferidos = [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "qwen/qwen3-32b",
        "moonshotai/kimi-k2-instruct",
        "gemma2-9b-it",
    ]
    ordenados = [p for p in preferidos if p in activos_chat]
    for mid in activos_chat:
        if mid not in ordenados:
            ordenados.append(mid)
    return ordenados or ["llama-3.1-8b-instant"]


def generar_con_groq(client: Groq, prompt: str) -> tuple[str, str]:
    ultimo_error = None
    for modelo_id in obtener_candidatos_groq(client):
        try:
            resp = client.chat.completions.create(
                model=modelo_id,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.6,
            )
            return modelo_id, resp.choices[0].message.content
        except Exception as exc:
            ultimo_error = exc
            continue
    raise RuntimeError(f"No se pudo completar la consulta en Groq. Último error: {ultimo_error}")


try:
    paquete = cargar_paquete()
except FileNotFoundError:
    with st.spinner("Generando `modelo_cultura.pkl` por primera vez con `entrenar.py`..."):
        subprocess.run([sys.executable, "entrenar.py"], check=True)
        cargar_paquete.clear()
        paquete = cargar_paquete()

modelo = paquete["modelo"]
accuracy = paquete["accuracy"]
opciones = paquete["opciones"]
directorio = paquete.get("directorio", pd.DataFrame())
if directorio.empty and "catalogo" in paquete and isinstance(paquete["catalogo"], pd.DataFrame):
    directorio = paquete["catalogo"]
total_registros = paquete.get("total_registros", 0)

estados_bd = [
    e
    for e in opciones.get("NOM_ENT", [])
    if str(e).strip() not in ("", "SIN_DATO")
]

f1, f2, f3 = st.columns([1.2, 1, 1])

with f1:
    categoria_elegida = st.selectbox(
        "Tipo de espacio cultural a explorar",
        list(GRUPOS_BUSQUEDA.keys()),
        key="bd_categoria",
    )

with f2:
    estado_sel = st.selectbox(
        "Estado",
        estados_bd,
        index=None,
        placeholder="Seleccione estado",
        format_func=limpiar_texto_opcion,
        key="bd_estado",
    )

municipios_bd = []
df_edo = pd.DataFrame()
if estado_sel is not None and not directorio.empty and "NOM_ENT" in directorio.columns and "NOM_MUN" in directorio.columns:
    df_edo = directorio[directorio["NOM_ENT"] == estado_sel]
    municipios_bd = sorted(
        [
            m
            for m in df_edo["NOM_MUN"].dropna().unique().tolist()
            if str(m).strip() not in ("", "SIN_DATO")
        ]
    )

with f3:
    municipio_sel = st.selectbox(
        "Municipio",
        municipios_bd,
        index=None,
        disabled=(estado_sel is None or len(municipios_bd) == 0),
        placeholder="Seleccione municipio",
        format_func=limpiar_texto_opcion,
        key=f"bd_municipio_{estado_sel}",
    )

if estado_sel is None or municipio_sel is None:
    st.info(
        "Selecciona un **Estado** y un **Municipio** disponibles en la base de datos para consultar los espacios culturales, la predicción y las propuestas."
    )
    st.stop()

df_mun = df_edo[df_edo["NOM_MUN"] == municipio_sel] if not df_edo.empty else pd.DataFrame()

localidades_bd = (
    sorted([l for l in df_mun["NOM_LOC"].dropna().unique().tolist() if str(l).strip() != ""])
    if (not df_mun.empty and "NOM_LOC" in df_mun.columns)
    else []
)
if not localidades_bd:
    localidades_bd = opciones.get("NOM_LOC", ["SIN_DATO"])

c4, c5, c6 = st.columns(3)

with c4:
    localidad_sel = st.selectbox(
        "Localidad",
        localidades_bd,
        format_func=limpiar_texto_opcion,
        key=f"bd_localidad_{estado_sel}_{municipio_sel}",
    )

df_loc = (
    df_mun[df_mun["NOM_LOC"] == localidad_sel]
    if (not df_mun.empty and "NOM_LOC" in df_mun.columns)
    else df_mun
)

adscr_bd = (
    sorted([a for a in df_loc["ADSCRIPCION"].dropna().unique().tolist() if str(a).strip() != ""])
    if (not df_loc.empty and "ADSCRIPCION" in df_loc.columns)
    else []
)
if not adscr_bd and not df_mun.empty and "ADSCRIPCION" in df_mun.columns:
    adscr_bd = sorted([a for a in df_mun["ADSCRIPCION"].dropna().unique().tolist() if str(a).strip() != ""])
if not adscr_bd:
    adscr_bd = opciones.get("ADSCRIPCION", ["SIN_ADSCRIPCION"])

with c5:
    adscripcion_sel = st.selectbox(
        "Dependencia o institución",
        adscr_bd,
        format_func=limpiar_texto_opcion,
        key=f"bd_adscripcion_{estado_sel}_{municipio_sel}_{localidad_sel}",
    )

fechas_bd = (
    sorted([f for f in df_mun["TIENE_FECHA"].dropna().unique().tolist() if str(f).strip() != ""])
    if (not df_mun.empty and "TIENE_FECHA" in df_mun.columns)
    else []
)
if not fechas_bd:
    fechas_bd = opciones.get("TIENE_FECHA", ["CON_FECHA", "SIN_FECHA"])

with c6:
    fecha_sel = st.selectbox(
        "¿Tiene fecha de fundación registrada?",
        fechas_bd,
        format_func=lambda x: ETIQUETAS_FECHA.get(str(x), limpiar_texto_opcion(x)),
        key=f"bd_fecha_{estado_sel}_{municipio_sel}",
    )

fila_entrada = {
    "NOM_ENT": estado_sel,
    "NOM_MUN": municipio_sel,
    "NOM_LOC": localidad_sel,
    "ADSCRIPCION": adscripcion_sel,
    "TIENE_FECHA": fecha_sel,
}

cols_esperadas = list(getattr(modelo, "feature_names_in_", fila_entrada.keys()))
entrada_df = pd.DataFrame([{col: fila_entrada.get(col, "SIN_DATO") for col in cols_esperadas}])

probabilidades_base = modelo.predict_proba(entrada_df)[0]
probabilidades = ajustar_probabilidades_por_tipo(
    list(modelo.classes_), probabilidades_base, categoria_elegida
)
idx_top = int(np.argmax(probabilidades))
prediccion_raw = modelo.classes_[idx_top]
clases_bonitas = [formatear_perfil(c) for c in modelo.classes_]
max_prob = float(probabilidades[idx_top])
prediccion_bonita = formatear_perfil(prediccion_raw)

valor_tarjeta_perfil = (
    categoria_elegida if prediccion_raw == "OTRO_ESPACIO" else prediccion_bonita
)

estado_limpio = limpiar_texto_opcion(estado_sel)
municipio_limpio = limpiar_texto_opcion(municipio_sel)
localidad_limpia = limpiar_texto_opcion(localidad_sel)
adscripcion_limpia = limpiar_texto_opcion(adscripcion_sel)
fecha_limpia = ETIQUETAS_FECHA.get(str(fecha_sel), limpiar_texto_opcion(fecha_sel))

st.divider()

st.subheader("Predicción y Probabilidades del Modelo")

m1, m2, m3 = st.columns(3)
m1.metric("Perfil cultural probable (y)", valor_tarjeta_perfil)
m2.metric("Probabilidad estimada", f"{max_prob:.2%}")
m3.metric("Precisión del modelo", f"{accuracy:.2%}")

st.caption(f"Entrenado con {total_registros:,} registros oficiales de espacios culturales (datos.gob.mx).")

g_col, t_col = st.columns([1.3, 1], gap="large")
prob_df = pd.DataFrame(
    {"Perfil cultural": clases_bonitas, "Probabilidad": probabilidades}
).set_index("Perfil cultural")

with g_col:
    st.bar_chart(prob_df, color="#E598B8")

with t_col:
    st.dataframe(
        pd.DataFrame(
            {
                "Perfil cultural": clases_bonitas,
                "Probabilidad": [f"{p:.2%}" for p in probabilidades],
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

if not directorio.empty and all(c in directorio.columns for c in ["NOM_ENT", "NOM_MUN", "TIPO_ESPACIO"]):
    st.divider()
    st.subheader(f"Espacios registrados en {municipio_limpio}, {estado_limpio}")
    df_mun_total = directorio[
        (directorio["NOM_ENT"] == estado_sel) & (directorio["NOM_MUN"] == municipio_sel)
    ].copy()
    df_filtrado = df_mun_total.copy()

    tipos_filtro = GRUPOS_BUSQUEDA[categoria_elegida]
    if tipos_filtro is not None:
        df_filtrado = df_filtrado[df_filtrado["TIPO_ESPACIO"].isin(tipos_filtro)]

    if df_filtrado.empty:
        st.info(
            f"No hay registros de **{categoria_elegida}** en **{municipio_limpio}, {estado_limpio}** "
            f"(hay {len(df_mun_total)} espacios en total en este municipio). "
            "Cambia el tipo de espacio a **Todos los espacios** o selecciona otro municipio."
        )
    else:
        st.caption(
            f"Mostrando {min(len(df_filtrado), 8)} de {len(df_filtrado)} espacios para el filtro **{categoria_elegida}** "
            f"({len(df_mun_total)} espacios en total en el municipio)."
        )
        for _, fila in df_filtrado.head(8).iterrows():
            partes_dir = [
                p
                for p in [fila.get("DIRECCION", ""), fila.get("COLONIA", ""), fila.get("NOM_LOC", "")]
                if p and str(p).strip() not in ("", "SIN_DATO")
            ]
            direccion_txt = ", ".join(partes_dir) if partes_dir else "Ubicación registrada en el municipio"
            nombre_recinto = fila.get("NOMBRE_RECINTO") or (
                f"{formatear_tipo(fila.get('TIPO_ESPACIO', ''))} de {municipio_limpio}"
            )
            st.markdown(
                f"""
                <div class="recinto-card">
                    <strong style="font-size:1.02rem; color:#4A3548;">{nombre_recinto}</strong><br>
                    <span style="color:#7A496E; font-weight:600; font-size:0.86rem;">
                        {formatear_tipo(fila.get('TIPO_ESPACIO', ''))} • {limpiar_texto_opcion(fila.get('ADSCRIPCION', ''))}
                    </span><br>
                    <span style="color:#6D546B; font-size:0.85rem;">
                        📍 {direccion_txt}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

st.divider()
st.subheader("Propuestas de Impacto Cultural y Comunitario (Groq API)")

if st.button("Generar propuestas con IA", type="primary"):
    if "GROQ_API_KEY" not in st.secrets:
        st.warning(
            "Falta `GROQ_API_KEY` en `st.secrets`. Agrégala en `.streamlit/secrets.toml` o en Streamlit Community Cloud."
        )
    else:
        try:
            with st.spinner("Detectando modelo activo en Groq y generando propuestas..."):
                client = Groq(api_key=st.secrets["GROQ_API_KEY"])
                resumen_local = "Sin recintos filtrados en el municipio."
                if not directorio.empty and all(
                    c in directorio.columns for c in ["NOM_ENT", "NOM_MUN", "TIPO_ESPACIO"]
                ):
                    sub = directorio[
                        (directorio["NOM_ENT"] == estado_sel)
                        & (directorio["NOM_MUN"] == municipio_sel)
                    ]
                    if not sub.empty:
                        conteos = (
                            sub["TIPO_ESPACIO"].map(formatear_tipo).value_counts().to_dict()
                        )
                        ejemplos = (
                            sub["NOMBRE_RECINTO"].dropna().head(5).tolist()
                            if "NOMBRE_RECINTO" in sub.columns
                            else []
                        )
                        resumen_local = f"Conteo por tipo: {conteos}. Ejemplos reales: {ejemplos}."

                prompt = (
                    f"Eres asesor de política cultural e impacto comunitario en México. "
                    f"Contexto del modelo predictivo (Categoría 04 Cultura, datos.gob.mx): "
                    f"Estado={estado_limpio}, "
                    f"Municipio={municipio_limpio}, "
                    f"Localidad={localidad_limpia}, "
                    f"Dependencia={adscripcion_limpia}, "
                    f"Fecha registrada={fecha_limpia}, "
                    f"Categoría explorada={categoria_elegida}. "
                    f"Infraestructura real registrada: {resumen_local} "
                    f"Perfil cultural probable predicho: {prediccion_bonita} ({max_prob:.2%}). "
                    f"Entrega 3 propuestas estratégicas concretas, viables y de alto impacto social "
                    f"para fortalecer la vida cultural y comunitaria en este territorio. "
                    f"Usa títulos y viñetas claras, sin usar tablas Markdown."
                )
                modelo_usado, texto_ia = generar_con_groq(client, prompt)
                st.caption(f"Modelo Groq activo detectado y utilizado: {modelo_usado}")
                st.markdown(escapar_pesos(texto_ia))
        except Exception as e:
            st.error(f"No se pudo generar la propuesta en este momento: {e}")