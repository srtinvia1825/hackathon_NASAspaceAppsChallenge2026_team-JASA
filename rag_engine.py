import os
import re
import glob
import math
import pickle
import numpy as np
from collections import Counter
from typing import List, Dict, Tuple, Optional, Set
from google import genai
from google.genai import types
from docx import Document
from openpyxl import load_workbook
from pptx import Presentation

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

CACHE_FILE = "index_cache/embeddings.pkl"
VALID_EXTS = {".txt", ".md", ".pdf", ".csv", ".json", ".xlsx", ".docx", ".pptx"}

# ============================================================
# ROUTER POR PALABRAS CLAVE - Prioriza categorías NASA sin bloquear búsqueda global
# ============================================================
CATEGORY_KEYWORDS: Dict[str, Set[str]] = {
    "ACME": {
        "acme", "advanced combustion", "microgravity experiments", "cfi-g", "inverse flames",
        "normal flames", "psi-159", "engineering implementation"
    },
    "BASS": {
        "bass", "burning suppression solids", "burning and suppression", "bass-ii", "bass-2",
        "psi-25", "srd bass", "test matrix", "data faq"
    },
    "DAFT": {
        "daft", "dust aerosol measurement", "dust and aerosol", "feasibility test", "psi-47",
        "p-trak", "condenser tube", "mgueexprsdaft", "urban ices", "fact sheet"
    },
    "FLEX": {
        "flex", "flame extinguishment", "flex-2", "psi-68", "fuel reservoir",
        "fiber arm", "fiber cover", "package assembly", "srd final"
    },
    "SAME": {
        "same", "smoke aerosol measurement", "psi-101", "vpred matrix", "pln-005",
        "samer", "eird", "software description", "thermal precipitator"
    },
    "SPICE": {
        "spice", "smoke point co-flow", "smoke point", "psi-107", "dotson", "phase iii",
        "flight safety", "science verification", "rpt-002"
    },
    "Saffire": {
        "saffire", "spacecraft fire safety", "saffire-i", "saffire-iii", "saffire-3",
        "psi-100", "dod", "image directory"
    },
    "SLICE": {
        "slice", "structure liftoff", "structure-liftoff", "psi-106", "ep-04", "ip-b",
        "ip-h", "infosheet", "duct velocity", "fan settings"
    },
    "Researcher´s guide to combustion science": {
        "combustion science", "reduced gravity", "mini-book", "np-2015",
        "researcher guide", "researcher's guide", "researcher´s guide",
        "guía de combustión", "guia de combustion"
    },
}

# Palabras clave genéricas que NO disparan categoría específica
GENERIC_KEYWORDS = {
    "qué", "que", "cómo", "como", "cuál", "cual", "dónde", "donde", "cuándo", "cuando",
    "por qué", "porque", "explica", "describe", "resumen", "resume", "información",
    "informacion", "datos", "data", "documento", "documentos", "archivo", "archivos",
    "nasa", "experimento", "experimentos", "informe", "reporte", "estudio"
}


def detect_categories(query: str) -> List[str]:
    """
    Detecta una o más categorías NASA relevantes para una consulta.
    Returns: lista de categorías ordenadas de mayor a menor relevancia.
    """
    query_lower = query.lower()
    query_tokens = set(re.findall(r'\b[a-zA-Z0-9áéíóúÁÉÍÓÚñÑüÜ]{2,}\b', query_lower))
    meaningful_tokens = query_tokens - GENERIC_KEYWORDS

    if not meaningful_tokens:
        return []

    scored = []
    for category, keywords in CATEGORY_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in query_lower)
        score += sum(2 for token in meaningful_tokens if token in keywords)
        if category.lower() in meaningful_tokens:
            score += 3
        if score >= 1:
            scored.append((category, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [cat for cat, _ in scored]


def detect_category(query: str) -> Optional[str]:
    """Detecta la categoría NASA más relevante (compatibilidad hacia atrás)."""
    cats = detect_categories(query)
    return cats[0] if cats else None


def filter_chunks_by_category(chunks: List[Dict], category: str) -> List[Dict]:
    """Filtra chunks que pertenecen a una categoría usando los segmentos de ruta."""
    cat_lower = category.lower()
    filtered = []
    for chunk in chunks:
        source_lower = chunk["source"].lower()
        parts = [p for p in re.split(r"[\\/]", source_lower) if p]
        folder_parts = parts[:-1]

        # Para SLICE, evitar duplicar archivos que están dentro de la subcarpeta SAME
        if cat_lower == "slice":
            if "slice" in folder_parts and "same" not in folder_parts:
                filtered.append(chunk)
        elif cat_lower.startswith("researcher"):
            if "researcher" in source_lower:
                filtered.append(chunk)
        elif cat_lower in folder_parts:
            filtered.append(chunk)
    return filtered


def tokenize(text: str) -> List[str]:
    """Tokeniza texto separando palabras limpias."""
    return re.findall(r'\b[a-zA-Z0-9áéíóúÁÉÍÓÚñÑüÜ]{2,}\b', text.lower())


def extract_text_from_file(file_path: str) -> str:
    """Extrae texto de archivos de texto, PDF, CSV y documentos de Office."""
    ext = os.path.splitext(file_path)[1].lower()
    try:
        if ext in [".txt", ".md", ".csv", ".json"]:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        elif ext == ".pdf":
            if PdfReader is None:
                return ""
            reader = PdfReader(file_path)
            text = []
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text.append(page_text)
            return "\n".join(text)
        elif ext == ".xlsx":
            workbook = load_workbook(file_path, read_only=True, data_only=True)
            try:
                text = []
                for worksheet in workbook.worksheets:
                    text.append(f"[Sheet: {worksheet.title}]")
                    for row in worksheet.iter_rows(values_only=True):
                        values = [str(value) for value in row if value is not None]
                        if values:
                            text.append("\t".join(values))
                return "\n".join(text)
            finally:
                workbook.close()
        elif ext == ".docx":
            document = Document(file_path)
            text = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
            for table in document.tables:
                for row in table.rows:
                    text.append("\t".join(cell.text for cell in row.cells))
            return "\n".join(text)
        elif ext == ".pptx":
            presentation = Presentation(file_path)
            text = []
            for slide_number, slide in enumerate(presentation.slides, start=1):
                text.append(f"[Slide {slide_number}]")
                for shape in slide.shapes:
                    if shape.has_text_frame and shape.text.strip():
                        text.append(shape.text)
                    if shape.has_table:
                        for row in shape.table.rows:
                            text.append("\t".join(cell.text for cell in row.cells))
            return "\n".join(text)
    except Exception as e:
        print(f"Error leyendo {file_path}: {e}")
    return ""


def _build_metadata_fallback(file_path: str, rel_name: str) -> str:
    """Genera texto descriptivo para documentos visuales/planos sin texto extraíble."""
    ext = os.path.splitext(file_path)[1].lower()
    extra_info = ""
    if ext == ".pdf" and PdfReader is not None:
        try:
            reader = PdfReader(file_path)
            extra_info = f" ({len(reader.pages)} páginas, diagrama o PDF escaneado sin texto seleccionable)"
        except Exception:
            extra_info = " (documento PDF sin texto seleccionable)"
    clean_name = os.path.splitext(os.path.basename(file_path))[0].replace("_", " ").replace("-", " ")
    return (
        f"[Documento de referencia / plano técnico{extra_info}]\n"
        f"Archivo: {os.path.basename(file_path)}\n"
        f"Ubicación: {rel_name}\n"
        f"Título / palabras clave del archivo: {clean_name}"
    )

def chunk_text(text: str, source: str, chunk_size: int = 1500, overlap: int = 200) -> List[Dict]:
    """Divide el texto en fragmentos con solapamiento para no perder contexto."""
    chunks = []
    text = text.strip()
    if not text:
        return chunks
    
    start = 0
    idx = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append({
            "id": f"{source}_{idx}",
            "source": source,
            "text": chunk.strip()
        })
        idx += 1
        start += chunk_size - overlap
        if end >= len(text):
            break
    return chunks

class LocalBM25Index:
    """Motor de búsqueda BM25 local (estándar de la industria, 0 dependencias externas, nunca falla con 404)."""
    def __init__(self, chunks: List[Dict]):
        self.chunks = chunks
        self.doc_tokens = [tokenize(f"{c['source']} {c['text']}") for c in chunks]
        self.doc_lens = [len(tokens) for tokens in self.doc_tokens]
        self.avg_doc_len = sum(self.doc_lens) / max(len(self.doc_lens), 1)
        self.doc_counts = Counter()
        for tokens in self.doc_tokens:
            for t in set(tokens):
                self.doc_counts[t] += 1
        self.n_docs = len(chunks)

    def search_raw(self, query: str, top_k: int = 4) -> List[Tuple[Dict, float]]:
        query_tokens = tokenize(query)
        if not query_tokens or self.n_docs == 0:
            return [(self.chunks[i], 1.0) for i in range(min(top_k, len(self.chunks)))]

        scores = []
        k1 = 1.5
        b = 0.75
        for i, tokens in enumerate(self.doc_tokens):
            term_freq = Counter(tokens)
            score = 0.0
            doc_len = self.doc_lens[i]
            for q in query_tokens:
                if q in term_freq:
                    df = self.doc_counts.get(q, 0)
                    idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
                    tf = term_freq[q]
                    numerator = tf * (k1 + 1)
                    denominator = tf + k1 * (1 - b + b * (doc_len / max(self.avg_doc_len, 1)))
                    score += idf * (numerator / denominator)
            scores.append((self.chunks[i], score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def search(self, query: str, top_k: int = 4) -> List[Tuple[Dict, float]]:
        raw_results = self.search_raw(query, top_k=top_k)
        max_score = raw_results[0][1] if raw_results and raw_results[0][1] > 0 else 1.0
        return [(chunk, round(score / max_score, 2)) for chunk, score in raw_results]


class RAGEngine:
    def __init__(self, api_key: str):
        self.api_key = api_key
        try:
            self.client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(api_version="v1beta")
            )
        except Exception:
            self.client = genai.Client(api_key=api_key)
        self.chunks: List[Dict] = []
        self.loaded_files: List[str] = []
        self.file_manifest: List[Tuple[str, int]] = []
        self.chunks_by_category: Dict[str, List[Dict]] = {}
        self.bm25_indices: Dict[str, LocalBM25Index] = {}
        self.embeddings: np.ndarray = np.array([])
        self.bm25_index: LocalBM25Index = None
        self.use_local_bm25 = True
        self.data_loaded = False
        self._last_data_dir = "data"
        self._just_refreshed = False

    def _discover_default_sources(self) -> List[str]:
        """Descubre carpetas NASA en la raíz del proyecto (GitHub) o en data/ como respaldo."""
        project_dir = os.path.dirname(os.path.abspath(__file__))
        ignored = {".git", ".venv", ".venv-1", ".py", ".vscode", "__pycache__", "index_cache", "assets", "data"}
        target_names = ("acme", "bass", "daft", "flex", "same", "spice", "saffire", "slice")
        sources = []

        for entry in sorted(os.scandir(project_dir), key=lambda e: e.name.casefold()):
            if not entry.is_dir() or entry.name in ignored or entry.name.startswith("."):
                continue
            name_cf = entry.name.casefold()
            if name_cf in target_names or name_cf.startswith("researcher"):
                sources.append(entry.path)
                if name_cf == "slice":
                    for sub in os.scandir(entry.path):
                        if sub.is_dir() and sub.name.casefold() == "same":
                            sources.insert(0, sub.path)

        if sources:
            return sources

        data_path = os.path.join(project_dir, "data")
        return [data_path] if os.path.isdir(data_path) else []

    def _collect_valid_files(self, data_dir) -> List[Tuple[str, str]]:
        """Recopila todos los archivos válidos manteniendo rutas relativas consistentes."""
        if data_dir is None:
            data_sources = self._discover_default_sources()
        elif isinstance(data_dir, (str, os.PathLike)):
            candidate = os.fspath(data_dir)
            if candidate == "data" and not os.path.isdir(candidate):
                data_sources = self._discover_default_sources()
            else:
                data_sources = [candidate]
        else:
            data_sources = [os.fspath(source) for source in data_dir]

        valid_files = []
        seen_files = set()
        include_source_dir = len(data_sources) > 1

        for source in data_sources:
            if os.path.isfile(source):
                source_dir = os.path.dirname(source)
                files = [source]
            elif os.path.isdir(source):
                source_dir = source
                files = glob.glob(os.path.join(source, "**", "*.*"), recursive=True)
            else:
                continue

            for file_path in sorted(files):
                if os.path.basename(file_path).startswith("."):
                    continue
                if os.path.splitext(file_path)[1].lower() not in VALID_EXTS:
                    continue
                file_key = os.path.normcase(os.path.abspath(file_path))
                if file_key in seen_files:
                    continue
                seen_files.add(file_key)
                rel_name = os.path.relpath(file_path, source_dir)
                if include_source_dir:
                    source_name = os.path.basename(os.path.normpath(source_dir if os.path.isfile(source) else source))
                    rel_name = os.path.join(source_name, rel_name)
                valid_files.append((file_path, rel_name))

        return valid_files

    def _rebuild_bm25_indices(self):
        """Construye índices BM25 por categoría y el índice global."""
        self.chunks_by_category = {}
        self.bm25_indices = {}

        for category in CATEGORY_KEYWORDS.keys():
            cat_chunks = filter_chunks_by_category(self.chunks, category)
            if cat_chunks:
                self.chunks_by_category[category] = cat_chunks
                self.bm25_indices[category] = LocalBM25Index(cat_chunks)

        self.bm25_index = LocalBM25Index(self.chunks)

    def load_data(self, data_dir: str = "data", force_refresh: bool = False) -> int:
        """Carga todos los documentos y usa caché local si los archivos no han cambiado."""
        self._last_data_dir = data_dir
        valid_files = self._collect_valid_files(data_dir)
        manifest = sorted((rel_name.replace("\\", "/"), os.path.getsize(fp)) for fp, rel_name in valid_files)

        if not force_refresh and os.path.exists(CACHE_FILE):
            try:
                with open(CACHE_FILE, "rb") as f:
                    cached = pickle.load(f)
                if cached.get("manifest") == manifest and cached.get("chunks"):
                    self.chunks = cached["chunks"]
                    self.loaded_files = cached.get("loaded_files", [m[0] for m in manifest])
                    self.file_manifest = manifest
                    self._rebuild_bm25_indices()
                    self.data_loaded = True
                    self._just_refreshed = False
                    return len(self.chunks)
            except Exception:
                pass

        all_chunks = []
        loaded_files = []
        for file_path, rel_name in valid_files:
            loaded_files.append(rel_name.replace("\\", "/"))
            content = extract_text_from_file(file_path)
            if not content.strip():
                content = _build_metadata_fallback(file_path, rel_name)
            file_chunks = chunk_text(content, source=rel_name)
            all_chunks.extend(file_chunks)

        self.chunks = all_chunks
        self.loaded_files = sorted(loaded_files)
        self.file_manifest = manifest
        self._rebuild_bm25_indices()
        self.data_loaded = True
        self._just_refreshed = True
        return len(self.chunks)

    def build_index(self, force_refresh: bool = False):
        """Genera/persiste el índice de búsqueda BM25 local (rápido, sin API externa)."""
        try:
            os.makedirs("index_cache", exist_ok=True)
        except Exception:
            pass

        if not self.data_loaded or (force_refresh and not self._just_refreshed):
            self.load_data(data_dir=self._last_data_dir, force_refresh=force_refresh)
        self._just_refreshed = False

        self.use_local_bm25 = True
        self.embeddings = np.array([])

        print(f"[RAG] Índice BM25 local listo: {len(self.chunks)} chunks en {len(self.loaded_files)} archivos")
        for cat, chunks in self.chunks_by_category.items():
            print(f"  - {cat}: {len(chunks)} chunks")

        try:
            with open(CACHE_FILE, "wb") as f:
                pickle.dump(
                    {
                        "chunks": self.chunks,
                        "loaded_files": self.loaded_files,
                        "manifest": self.file_manifest,
                        "embeddings": np.array([]),
                    },
                    f,
                )
        except Exception:
            pass

    def search(self, query: str, top_k: int = 4) -> List[Tuple[Dict, float, str]]:
        """
        Busca fragmentos relevantes usando BM25 global unificado con prioridad a categorías detectadas.
        Nunca bloquea el acceso a documentos fuera de la categoría detectada.
        """
        if not self.chunks or not self.bm25_index:
            return []

        matched_categories = detect_categories(query)
        matched_chunk_boosts: Dict[str, float] = {}
        for idx, category in enumerate(matched_categories):
            boost = 1.5 if idx == 0 else 1.25
            for chunk in self.chunks_by_category.get(category, []):
                if chunk["id"] not in matched_chunk_boosts:
                    matched_chunk_boosts[chunk["id"]] = boost

        candidates: Dict[str, Tuple[Dict, float]] = {}

        # Evaluar todos los chunks con la misma escala IDF del índice global
        for chunk, score in self.bm25_index.search_raw(query, top_k=len(self.chunks)):
            if score <= 0:
                continue
            boost = matched_chunk_boosts.get(chunk["id"], 1.0)
            candidates[chunk["id"]] = (chunk, score * boost)

        # Fallback si ningún término coincidió con el texto
        if not candidates:
            for chunk, score in self.bm25_index.search_raw(query, top_k=top_k):
                candidates[chunk["id"]] = (chunk, score)

        ranked = sorted(candidates.values(), key=lambda x: x[1], reverse=True)
        top_results = ranked[:top_k]
        max_score = top_results[0][1] if top_results and top_results[0][1] > 0 else 1.0
        category_label = ", ".join(matched_categories[:2]) if matched_categories else "global"

        return [
            (chunk, round(score / max_score, 2), category_label)
            for chunk, score in top_results
        ]

    def _build_catalog_context(self) -> str:
        """Resumen compacto de todos los archivos disponibles para consultas de inventario."""
        if not self.loaded_files:
            return ""
        lines = [f"- {path}" for path in self.loaded_files]
        return f"[INVENTARIO COMPLETO DE DOCUMENTOS ({len(self.loaded_files)} archivos)]\n" + "\n".join(lines)

    def query(self, question: str, top_k: int = 5) -> Dict:
        """Flujo completo de RAG: búsqueda de contexto + respuesta con Gemini."""
        retrieved = self.search(question, top_k=top_k)

        used_category = retrieved[0][2] if retrieved else "global"
        context_pieces = [
            f"[Fuente: {chunk['source']}]\n{chunk['text']}"
            for chunk, score, _ in retrieved
        ]

        q_lower = question.lower()
        inventory_hints = (
            "documento", "documentos", "archivo", "archivos", "carpeta", "carpetas",
            "lista", "listar", "cuántos", "cuantos", "disponibles", "document",
            "documents", "file", "files", "folder", "folders", "list", "how many", "all"
        )
        if any(hint in q_lower for hint in inventory_hints) or not context_pieces:
            catalog = self._build_catalog_context()
            if catalog:
                context_pieces.insert(0, catalog)

        context_str = "\n\n---\n\n".join(context_pieces) if context_pieces else "No hay documentos cargados."

        system_instruction = (
            "Eres un asistente de inteligencia artificial especializado para el Hackathon NASA 2026. "
            "Tu misión es responder preguntas del usuario fundamentándote exclusivamente en el contexto proporcionado. "
            "Si la información necesaria para responder no está en el contexto, indícalo con cortesía "
            "y aclara qué es lo que sí se sabe según los datos disponibles. "
            "Sé preciso, conciso y profesional. Cita las fuentes cuando sea relevante."
        )

        prompt = f"""CONTEXTO RECUPERADO DE LOS DATOS:
{context_str}

PREGUNTA DEL USUARIO:
{question}
"""

        response = None
        models_to_try = ["gemini-3.8-flash", "gemini-2.5-flash", "gemini-2.0-flash"]
        last_err = None

        for model_name in models_to_try:
            try:
                response = self.client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.2,
                    )
                )
                break
            except Exception as e:
                last_err = e
                err_str = str(e).lower()
                if "not found" in err_str or "404" in err_str or "not_found" in err_str:
                    continue
                raise e

        if response is None:
            raise last_err or Exception("No se pudo conectar con ningún modelo de Gemini.")

        sources_normalized = [(chunk, score) for chunk, score, _ in retrieved]

        return {
            "answer": response.text,
            "sources": sources_normalized,
            "category": used_category
        }
