import json
from pathlib import Path

import chromadb
import pandas as pd
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

# IMPORTANT:
# Change this to the SAME persistent database path used by
# your existing embedder.py.
CHROMA_DB_PATH = "./chroma_db"

# Number of records to retrieve for the dashboard at one time.
MAX_RECORDS = 5000


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ChromaDB Explorer",
    page_icon="🔎",
    layout="wide"
)

st.title("🔎 ChromaDB Explorer")
st.caption("Explore collections, document chunks, metadata and embeddings.")


# ============================================================
# CONNECT TO CHROMADB
# ============================================================

@st.cache_resource
def get_chroma_client(db_path):
    return chromadb.PersistentClient(path=db_path)


try:
    db_path = st.sidebar.text_input(
        "ChromaDB persistent directory",
        value=CHROMA_DB_PATH
    )

    if not Path(db_path).expanduser().exists():
        st.error(f"Database directory does not exist: {db_path}")
        st.info(
            "Update the directory above to match the persistent "
            "database path configured in your RAG application."
        )
        st.stop()

    client = get_chroma_client(
        str(Path(db_path).expanduser().resolve())
    )

    collections = client.list_collections()

except Exception as exc:
    st.error(f"Could not connect to ChromaDB: {exc}")
    st.stop()


if not collections:
    st.warning("No collections found in this ChromaDB database.")
    st.stop()


# ============================================================
# COLLECTION OVERVIEW
# ============================================================

st.header("1. Collection Overview")

collection_data = []

for collection_item in collections:
    try:
        collection = client.get_collection(collection_item.name)

        collection_data.append({
            "Collection": collection.name,
            "Record Count": collection.count(),
            "Collection ID": str(collection.id)
        })

    except Exception as exc:
        st.warning(
            f"Could not inspect collection "
            f"{collection_item.name}: {exc}"
        )

if not collection_data:
    st.warning("No readable collections were found.")
    st.stop()

collection_df = pd.DataFrame(collection_data)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Total Collections",
        len(collection_data)
    )

with col2:
    st.metric(
        "Total Records",
        sum(item["Record Count"] for item in collection_data)
    )

st.dataframe(
    collection_df,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# SELECT COLLECTION
# ============================================================

st.header("2. Inspect a Collection")

collection_names = [
    item["Collection"] for item in collection_data
]

selected_collection_name = st.selectbox(
    "Select collection",
    collection_names
)

collection = client.get_collection(
    name=selected_collection_name
)

total_records = collection.count()

st.write(f"Selected collection: **{selected_collection_name}**")
st.write(f"Total records: **{total_records}**")

if total_records == 0:
    st.info("This collection is empty.")
    st.stop()


# ============================================================
# LOAD RECORDS
# ============================================================

st.subheader("3. Stored Document Chunks")

if total_records > MAX_RECORDS:
    st.warning(
        f"This collection contains {total_records} records. "
        f"The dashboard will inspect up to {MAX_RECORDS} records "
        "to avoid loading the entire collection into memory."
    )

fetch_limit = min(total_records, MAX_RECORDS)

records = collection.get(
    limit=fetch_limit,
    include=["documents", "metadatas"]
)

record_ids = records.get("ids", [])
documents = records.get("documents") or []
metadatas = records.get("metadatas") or []

rows = []

for index, record_id in enumerate(record_ids):
    document = (
        documents[index]
        if index < len(documents)
        else None
    )

    metadata = (
        metadatas[index]
        if index < len(metadatas)
        else None
    )

    rows.append({
        "ID": record_id,
        "Document": document or "",
        "Metadata": metadata or {}
    })


# ============================================================
# BUILD A SEARCHABLE DATAFRAME
# ============================================================

def metadata_value(metadata, possible_keys):
    """Find a metadata value using possible field names."""

    if not isinstance(metadata, dict):
        return ""

    for key in possible_keys:
        if key in metadata and metadata[key] is not None:
            return str(metadata[key])

    return ""


table_rows = []

for row in rows:
    metadata = row["Metadata"]

    table_rows.append({
        "ID": row["ID"],
        "Source": metadata_value(
            metadata,
            ["source", "source_file", "filename", "file_name"]
        ),
        "Type": metadata_value(
            metadata,
            ["type", "source_type", "media_type", "modality"]
        ),
        "Timestamp": metadata_value(
            metadata,
            ["timestamp", "start_time", "time"]
        ),
        "Document": row["Document"],
        "Metadata": json.dumps(
            metadata,
            ensure_ascii=False,
            default=str
        )
    })

df = pd.DataFrame(table_rows)


# ============================================================
# FILTER AND SEARCH
# ============================================================

st.subheader("4. Filter Records")

filter_col1, filter_col2 = st.columns(2)

with filter_col1:
    source_options = sorted([
        source for source in df["Source"].unique()
        if source
    ])

    selected_source = st.selectbox(
        "Filter by source",
        ["All sources"] + source_options
    )

with filter_col2:
    text_search = st.text_input(
        "Search text",
        placeholder="e.g. family, Aditi, frame..."
    )

filtered_df = df.copy()

if selected_source != "All sources":
    filtered_df = filtered_df[
        filtered_df["Source"] == selected_source
    ]

if text_search.strip():
    search_mask = (
        filtered_df["Document"]
        .str.contains(text_search, case=False, na=False, regex=False)
        |
        filtered_df["Metadata"]
        .str.contains(text_search, case=False, na=False, regex=False)
        |
        filtered_df["ID"]
        .str.contains(text_search, case=False, na=False, regex=False)
    )

    filtered_df = filtered_df[search_mask]

st.metric("Matching Records", len(filtered_df))

st.dataframe(
    filtered_df[
        ["ID", "Source", "Type", "Timestamp", "Document"]
    ],
    use_container_width=True,
    hide_index=True
)


# ============================================================
# VIEW A SINGLE RECORD
# ============================================================

st.header("5. View a Record")

if filtered_df.empty:
    st.info("No records match the selected filters.")

else:
    selected_id = st.selectbox(
        "Select record ID",
        filtered_df["ID"].tolist()
    )

    selected_row = next(
        row for row in rows
        if row["ID"] == selected_id
    )

    with st.expander("Document Text", expanded=True):
        st.text_area(
            "Stored document",
            value=selected_row["Document"],
            height=250,
            disabled=True,
            key="selected_document"
        )

    with st.expander("Stored Metadata", expanded=True):
        st.json(
            selected_row["Metadata"]
        )

    with st.expander("Embedding Details"):
        try:
            embedding_result = collection.get(
                ids=[selected_id],
                include=["embeddings"]
            )

            embedding_data = embedding_result.get("embeddings")

            if embedding_data is not None and len(embedding_data) > 0:
                embedding = embedding_data[0]

                if embedding is not None:
                    st.metric(
                        "Embedding Dimensions",
                        len(embedding)
                    )

                    st.write("First 20 embedding values:")
                    st.code(str(embedding[:20]))

                else:
                    st.info("No embedding was returned for this record.")
            else:
                st.info("No embedding was returned for this record.")

        except Exception as exc:
            st.warning(f"Could not retrieve embedding: {exc}")


# ============================================================
# EXPORT RECORDS
# ============================================================

st.header("6. Export Records")

export_records = []

for _, row in filtered_df.iterrows():
    export_records.append({
        "id": row["ID"],
        "source": row["Source"],
        "type": row["Type"],
        "timestamp": row["Timestamp"],
        "document": row["Document"],
        "metadata": row["Metadata"]
    })

json_data = json.dumps(
    export_records,
    ensure_ascii=False,
    indent=2
)

st.download_button(
    label="Download filtered records as JSON",
    data=json_data,
    file_name="chroma_records.json",
    mime="application/json"
)

csv_data = filtered_df.to_csv(index=False).encode("utf-8-sig")

st.download_button(
    label="Download filtered records as CSV",
    data=csv_data,
    file_name="chroma_records.csv",
    mime="text/csv"
)

st.caption(
    f"Showing records from {selected_collection_name}. "
    "Embeddings are retrieved separately for the selected record."
)