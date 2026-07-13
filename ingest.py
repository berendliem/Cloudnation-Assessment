"""M1: parse corpus -> hierarchical chunks (1 chunk = 1 Lid) -> embed -> Qdrant.

Chunking rule: front matter (`key: value` lines up to the first blank line)
carries doc-level metadata. The markdown body is a `#` (wet/document title,
informational only — the citable `wet` name comes from front matter) / `##`
(Artikel) / `###` (Lid) hierarchy. Each Lid becomes exactly one chunk; the
parent Artikel heading is prepended to the chunk text so a chunk is readable
standalone.

Run `python ingest.py --dry-run` to parse the corpus and print the chunk
table without needing Qdrant running. Run `python ingest.py` to actually
embed and upsert into Qdrant (requires `docker compose up -d`).
"""

import argparse
import re
import sys
from dataclasses import dataclass, field

import config


@dataclass
class Chunk:
    doc_id: str
    wet: str
    classification: str
    roles_allowed: list
    artikel: str
    lid: str
    ecli: str
    chunk_text: str
    geldig_van: str  # RFC3339, e.g. "2001-01-01T00:00:00Z" — Qdrant DatetimeRange needs this format
    geldig_tot: str


ARTIKEL_NUM_RE = re.compile(r"Artikel\s+([\w.]+)", re.IGNORECASE)
LID_NUM_RE = re.compile(r"Lid\s+(\w+)", re.IGNORECASE)

# Default validity window when front matter omits geldig_van/geldig_tot: every point gets
# both fields so retrieve.py's temporal filter stays two plain range conditions, no IsEmpty branch.
_DEFAULT_GELDIG_VAN = "0001-01-01"
_DEFAULT_GELDIG_TOT = "9999-12-31"


def _to_rfc3339(date_str: str) -> str:
    return f"{date_str}T00:00:00Z"


def _parse_front_matter(lines: list) -> tuple:
    """Parse `key: value` lines up to the first blank line. Returns (meta, rest_index)."""
    meta = {}
    i = 0
    for i, line in enumerate(lines):
        if not line.strip():
            break
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip()
    return meta, i + 1


def parse_corpus_file(path) -> list:
    """Parse one corpus markdown file into a list of Chunk (one per Lid)."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    meta, body_start = _parse_front_matter(lines)

    doc_id = meta.get("doc_id", path.stem)
    wet = meta.get("wet", "")
    classification = meta.get("classification", "internal")
    roles_allowed = [r.strip() for r in meta.get("roles_allowed", "").split(",") if r.strip()]
    ecli = meta.get("ecli", "")
    geldig_van = _to_rfc3339(meta.get("geldig_van", _DEFAULT_GELDIG_VAN))
    geldig_tot = _to_rfc3339(meta.get("geldig_tot", _DEFAULT_GELDIG_TOT))

    chunks = []
    current_artikel_heading = ""
    current_lid_label = None
    current_lid_lines: list = []

    def flush_lid():
        if current_lid_label is None:
            return
        body = "\n".join(current_lid_lines).strip()
        if not body:
            return
        artikel_match = ARTIKEL_NUM_RE.search(current_artikel_heading)
        artikel = artikel_match.group(1) if artikel_match else current_artikel_heading.strip()
        lid_match = LID_NUM_RE.search(current_lid_label)
        lid = lid_match.group(1) if lid_match else current_lid_label.strip()
        # ponytail: ecli only lived in the payload field before, so BM25 (sparse) could never
        # match a literal "ECLI:..." query — inject it into the chunk text itself, same
        # fix class as the artikel-heading injection above.
        heading = f"{ecli} — {current_artikel_heading.strip()}" if ecli else current_artikel_heading.strip()
        chunk_text = f"{heading}\n\n{body}"
        chunks.append(
            Chunk(
                doc_id=doc_id,
                wet=wet,
                classification=classification,
                roles_allowed=roles_allowed,
                artikel=artikel,
                lid=lid,
                ecli=ecli,
                chunk_text=chunk_text,
                geldig_van=geldig_van,
                geldig_tot=geldig_tot,
            )
        )

    for line in lines[body_start:]:
        if line.startswith("### "):
            flush_lid()
            current_lid_label = line[4:].strip()
            current_lid_lines = []
        elif line.startswith("## "):
            flush_lid()
            current_lid_label = None
            current_lid_lines = []
            current_artikel_heading = line[3:].strip()
        elif line.startswith("# "):
            flush_lid()
            current_lid_label = None
            current_lid_lines = []
            # top-level heading is informational only; wet/citation name comes
            # from front matter so document titles can stay human-readable.
        else:
            current_lid_lines.append(line)
    flush_lid()

    return chunks


def load_all_chunks() -> list:
    chunks = []
    for path in sorted(config.CORPUS_DIR.glob("*.md")):
        chunks.extend(parse_corpus_file(path))
    return chunks


def print_chunk_table(chunks: list) -> None:
    header = f"{'doc_id':<32} {'artikel':<20} {'lid':<5} {'classification':<14}"
    print(header)
    print("-" * len(header))
    for c in chunks:
        print(f"{c.doc_id:<32} {c.artikel:<20} {c.lid:<5} {c.classification:<14}")
    print(f"\n{len(chunks)} chunks from {len(set(c.doc_id for c in chunks))} documents")


def run_ingest(chunks: list) -> None:
    """Embed chunks and upsert into Qdrant. Requires `docker compose up -d`."""
    try:
        from qdrant_client import QdrantClient, models
    except ImportError as e:
        print(f"Missing dependency: {e}. Run: pip install -r requirements.txt")
        sys.exit(1)

    try:
        from fastembed import TextEmbedding, SparseTextEmbedding
    except ImportError as e:
        print(f"Missing dependency: {e}. Run: pip install -r requirements.txt")
        sys.exit(1)

    try:
        client = QdrantClient(url=config.QDRANT_URL)
        client.get_collections()
    except Exception:
        print(
            f"Could not connect to Qdrant at {config.QDRANT_URL}.\n"
            "Run `docker compose up -d` and try again."
        )
        sys.exit(1)

    print("Loading embedding models (first run downloads ONNX weights)...")
    dense_model = TextEmbedding(model_name=config.DENSE_MODEL)
    sparse_model = SparseTextEmbedding(model_name=config.SPARSE_MODEL)

    print(f"Creating collection '{config.COLLECTION_NAME}'...")
    client.recreate_collection(
        collection_name=config.COLLECTION_NAME,
        vectors_config={
            "dense": models.VectorParams(
                size=config.DENSE_VECTOR_SIZE,
                distance=models.Distance.COSINE,
                hnsw_config=models.HnswConfigDiff(
                    m=config.HNSW_M, ef_construct=config.HNSW_EF_CONSTRUCT
                ),
            ),
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(),
        },
        quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8,
                quantile=config.QUANTIZATION_QUANTILE,
                always_ram=config.QUANTIZATION_ALWAYS_RAM,
            )
        ),
    )

    for field_name in config.PAYLOAD_INDEX_FIELDS:
        client.create_payload_index(
            collection_name=config.COLLECTION_NAME,
            field_name=field_name,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    for field_name in ("geldig_van", "geldig_tot"):
        client.create_payload_index(
            collection_name=config.COLLECTION_NAME,
            field_name=field_name,
            field_schema=models.PayloadSchemaType.DATETIME,
        )

    print(f"Embedding {len(chunks)} chunks...")
    texts = [c.chunk_text for c in chunks]
    dense_vectors = list(dense_model.embed(texts))
    sparse_vectors = list(sparse_model.embed(texts))

    points = []
    for i, (chunk, dense_vec, sparse_vec) in enumerate(zip(chunks, dense_vectors, sparse_vectors)):
        points.append(
            models.PointStruct(
                id=i,
                vector={
                    "dense": dense_vec.tolist(),
                    "sparse": models.SparseVector(
                        indices=sparse_vec.indices.tolist(),
                        values=sparse_vec.values.tolist(),
                    ),
                },
                payload={
                    "doc_id": chunk.doc_id,
                    "wet": chunk.wet,
                    "artikel": chunk.artikel,
                    "lid": chunk.lid,
                    "ecli": chunk.ecli,
                    "classification": chunk.classification,
                    "roles_allowed": chunk.roles_allowed,
                    "chunk_text": chunk.chunk_text,
                    "geldig_van": chunk.geldig_van,
                    "geldig_tot": chunk.geldig_tot,
                },
            )
        )

    client.upsert(collection_name=config.COLLECTION_NAME, points=points)
    count = client.count(collection_name=config.COLLECTION_NAME).count
    print(f"Upserted. Collection '{config.COLLECTION_NAME}' now has {count} points.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="parse corpus only, no Qdrant needed")
    args = parser.parse_args()

    all_chunks = load_all_chunks()
    print_chunk_table(all_chunks)

    if not args.dry_run:
        print()
        run_ingest(all_chunks)
