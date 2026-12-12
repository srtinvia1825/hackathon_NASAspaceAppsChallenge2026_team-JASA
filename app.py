import os
import streamlit as st
from dotenv import load_dotenv
from rag_engine import RAGEngine

# Cargar variables de entorno desde .env si existe
load_dotenv()

st.set_page_config(
    page_title="Team JASA - Hackathon NASA space apps challenge 2026 - Flame in free fall challenge",
    page_icon="🚀",
    layout="wide"
)

# Encabezado principal
st.title("AI assistant - Flame in free fall challenge")
st.caption("AI organizer for the NASA PSI documents - fire in microgravity")

# Barra lateral para configuración
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # 1. API Key de Gemini (detecta .env local o Secrets de Streamlit Cloud)
    env_key = os.getenv("GEMINI_API_KEY", "")
    if not env_key:
        try:
            if "GEMINI_API_KEY" in st.secrets:
                env_key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            pass

    api_key = env_key

    if not api_key:
        st.warning("⚠️ Enter your Gemini API Key to activate the assistant.")
        st.stop()

    st.divider()

    # 2. Explorador de documentos en carpetas raíz del repositorio (GitHub) o en data/ (local)
    project_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(project_dir, "data")
    category_names = [
        "Researcher´s guide to combustion science",
        "ACME", "BASS", "DAFT", "FLEX", "SAME", "SPICE", "Saffire", "SLICE"
    ]

    # Palabras clave de respaldo para asociar archivos sueltos si no están en subcarpetas
    category_keywords = {
        "Researcher´s guide to combustion science": ["combustion", "guide", "mini-book", "np-2015"],
        "ACME": ["acme"],
        "BASS": ["bass"],
        "DAFT": ["daft"],
        "FLEX": ["flex"],
        "SAME": ["same"],
        "SPICE": ["spice"],
        "Saffire": ["saffire"],
        "SLICE": ["slice"],
    }

    ignored_dirs = {".git", ".venv", ".venv-1", ".py", ".vscode", "__pycache__", "index_cache", "assets"}
    supported_extensions = (".pdf", ".csv", ".xlsx", ".docx", ".pptx", ".txt", ".md", ".json")

    def matches_category_name(dir_name, category):
        name_cf = dir_name.casefold()
        cat_cf = category.casefold()
        if name_cf == cat_cf:
            return True
        if cat_cf.startswith("researcher") and name_cf.startswith("researcher"):
            return True
        return False

    def find_category_dir(parent, category, skip_dirs=()):
        """Busca un directorio de categoría (incluye subdirectorios como SLICE/SAME)."""
        if not os.path.isdir(parent):
            return None
        skip_set = ignored_dirs | set(skip_dirs)
        for entry in os.scandir(parent):
            if entry.is_dir() and entry.name not in skip_set and not entry.name.startswith("."):
                if matches_category_name(entry.name, category):
                    return entry.path
        for entry in os.scandir(parent):
            if entry.is_dir() and entry.name not in skip_set and not entry.name.startswith("."):
                result = find_category_dir(entry.path, category, skip_dirs=skip_dirs)
                if result:
                    return result
        return None

    # Paso 1: Buscar primero en las carpetas externas de la raíz del repositorio (GitHub)
    root_dirs = {
        folder: find_category_dir(project_dir, folder, skip_dirs=("data", "Data"))
        for folder in category_names
    }
    using_root_folders = any(root_dirs.values())

    category_dirs = {}
    document_sources = []
    display_names = {}

    if using_root_folders:
        search_base = project_dir
        for folder in category_names:
            target_dir = root_dirs[folder]
            category_dirs[folder] = target_dir
            if target_dir:
                document_sources.append(target_dir)
                display_names[folder] = os.path.basename(target_dir)
            else:
                display_names[folder] = folder
    else:
        # Respaldo local (VSCode): buscar dentro de data/ si existe
        search_base = data_dir
        for folder in category_names:
            target_dir = find_category_dir(data_dir, folder) if os.path.isdir(data_dir) else None
            category_dirs[folder] = target_dir
            if target_dir:
                document_sources.append(target_dir)
                display_names[folder] = os.path.basename(target_dir)
            else:
                display_names[folder] = folder

    known_category_paths = {
        os.path.normcase(os.path.abspath(p))
        for p in category_dirs.values()
        if p
    }

    # Incluir cualquier otra carpeta adicional con documentos en la raíz activa
    extra_dirs = {}
    if os.path.isdir(search_base):
        skip_extra = ignored_dirs | ({"data", "Data"} if using_root_folders else set())
        for entry in sorted(os.scandir(search_base), key=lambda e: e.name.casefold()):
            if entry.is_dir() and entry.name not in skip_extra and not entry.name.startswith("."):
                norm_path = os.path.normcase(os.path.abspath(entry.path))
                if norm_path not in known_category_paths:
                    extra_dirs[entry.name] = entry.path
                    document_sources.append(entry.path)

    # Archivos sueltos solo cuando se usa la carpeta data/ local (evita listar README.md de la raíz)
    loose_files = []
    if not using_root_folders and os.path.isdir(data_dir):
        loose_files = sorted(
            filename
            for filename in os.listdir(data_dir)
            if os.path.isfile(os.path.join(data_dir, filename))
            and filename.lower().endswith(supported_extensions)
            and not filename.startswith(".")
        )
        document_sources.extend(os.path.join(data_dir, f) for f in loose_files)

    categories = {}
    assigned_loose_files = set()

    def list_folder_documents(target_dir):
        """Lista documentos de una carpeta excluyendo subcarpetas que pertenecen a otra categoría."""
        found_files = []
        target_norm = os.path.normcase(os.path.abspath(target_dir))
        for root, dirnames, filenames in os.walk(target_dir):
            dirnames[:] = [
                d for d in sorted(dirnames)
                if not d.startswith(".")
                and os.path.normcase(os.path.abspath(os.path.join(root, d))) not in (known_category_paths - {target_norm})
            ]
            for filename in sorted(filenames):
                if filename.lower().endswith(supported_extensions) and not filename.startswith("."):
                    found_files.append(os.path.relpath(os.path.join(root, filename), target_dir))
        return sorted(found_files)

    # Paso A: Documentos dentro de las carpetas de las categorías
    for folder in category_names:
        target_dir = category_dirs[folder]
        label = display_names[folder]
        categories[label] = list_folder_documents(target_dir) if target_dir else []

    # Carpetas adicionales encontradas (solo si contienen documentos soportados)
    for folder, target_dir in extra_dirs.items():
        extra_docs = list_folder_documents(target_dir)
        if extra_docs:
            categories[folder] = extra_docs

    # Paso B: Si alguna carpeta está vacía, asociar archivos sueltos
    for folder, kws in category_keywords.items():
        label = display_names[folder]
        if not categories.get(label):
            matched = []
            for f in loose_files:
                if f in assigned_loose_files:
                    continue
                f_lower = f.lower()
                if any(kw in f_lower for kw in kws):
                    matched.append(f)
                    assigned_loose_files.add(f)
            categories[label] = sorted(matched)

    # Paso C: Documentos sueltos adicionales que no coincidan con las categorías
    other_files = [f for f in loose_files if f not in assigned_loose_files]
    total_sidebar_docs = sum(len(v) for v in categories.values()) + len(other_files)

    logo_col, title_col = st.columns([1, 4])
    logo_path = os.path.join(project_dir, "assets", "nasa-logo.png")
    if not os.path.isfile(logo_path):
        fallback_logo = os.path.join(project_dir, "nasa-logo.png")
        if os.path.isfile(fallback_logo):
            logo_path = fallback_logo

    with logo_col:
        if os.path.isfile(logo_path):
            st.image(logo_path, width=36)
        else:
            st.warning("NASA logo not found. Include assets/nasa-logo.png in the repository.")

    with title_col:
        st.markdown(
            "<h3 style='text-align: left;'>PSI data</h3>",
            unsafe_allow_html=True
        )

    st.caption(f"📚 {total_sidebar_docs} documentos disponibles")

    for folder, folder_files in categories.items():
        with st.expander(f"📁 {folder} ({len(folder_files)})", expanded=False):
            if folder_files:
                for filename in folder_files:
                    st.markdown(f"- 📄 `{filename}`")
            else:
                st.info("No supported documents found in this folder.")

    if other_files:
        with st.expander(f"📁 Other Documents ({len(other_files)})", expanded=False):
            for filename in other_files:
                st.markdown(f"- 📄 `{filename}`")
    
    # Botón para reindexar
    reindex = st.button("Reindex Documents", use_container_width=True)

@st.cache_resource(show_spinner=False)
def init_rag_engine(key: str, sources_tuple: tuple, refresh_nonce: int = 0) -> RAGEngine:
    rag = RAGEngine(api_key=key)
    rag.load_data(data_dir=list(sources_tuple), force_refresh=(refresh_nonce > 0))
    rag.build_index(force_refresh=False)
    return rag

if "rag_refresh_nonce" not in st.session_state:
    st.session_state["rag_refresh_nonce"] = 0

if reindex:
    st.session_state["rag_refresh_nonce"] += 1
    init_rag_engine.clear()

# Inicializar motor RAG en caché compartida de Streamlit
with st.spinner("Loading documents and building index..."):
    try:
        rag = init_rag_engine(
            api_key,
            tuple(document_sources),
            st.session_state["rag_refresh_nonce"],
        )
        st.session_state["rag"] = rag
    except Exception as e:
        st.error(f"Error critical initializing RAG: {e}")
        st.stop()

# Historial de conversación
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I'm your AI assistant for the NASA PSI documents. Ask me anything about the loaded data"}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        # Mostrar categoría si existe
        if msg["role"] == "assistant" and "category" in msg:
            category = msg["category"]
            if category == "global":
                st.caption("🔍 Búsqueda global en todos los documentos")
            elif category != "none":
                st.caption(f"🔍 Priorizando categoría: **{category}** (+ búsqueda global)")
        
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("📚 Checked sources"):
                for chunk, score in msg["sources"]:
                    st.caption(f"**{chunk['source']}** (Similitud: {score:.2f})")
                    st.text(chunk["text"][:300] + ("..." if len(chunk["text"]) > 300 else ""))

# Input del usuario
if user_prompt := st.chat_input("Ask anything about the loaded data..."):
    # Guardar y mostrar mensaje del usuario
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Generar respuesta con RAG
    with st.chat_message("assistant"):
        with st.spinner("Searching data..."):
            try:
                rag: RAGEngine = st.session_state["rag"]
                result = rag.query(user_prompt, top_k=5)
                
                # Mostrar categoría detectada
                category = result.get("category", "global")
                if category == "global":
                    st.caption("🔍 Búsqueda global en todos los documentos")
                elif category != "none":
                    st.caption(f"🔍 Priorizando categoría: **{category}** (+ búsqueda global)")
                
                st.markdown(result["answer"])
                
                if result["sources"]:
                    with st.expander("📚 Checked sources"):
                        for chunk, score in result["sources"]:
                            st.caption(f"**{chunk['source']}** (Similitud: {score:.2f})")
                            st.text(chunk["text"][:300] + ("..." if len(chunk["text"]) > 300 else ""))

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                    "category": category
                })
            except Exception as e:
                error_msg = f"An error occurred while processing your query: {e}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
