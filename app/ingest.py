import time
from pathlib import Path

from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config
from app.vectorstore import get_vectorstore, reset_store

DOCS_DIR = Path("data/docs")


def load_documents():
    docs = []
    for path in sorted(DOCS_DIR.glob("*")):
        ext = path.suffix.lower()
        if ext in {".txt", ".md"}:
            loader = TextLoader(str(path), encoding="utf-8")
        elif ext == ".pdf":
            loader = PyPDFLoader(str(path))
        elif ext == ".docx":
            loader = Docx2txtLoader(str(path))
        else:
            print(f"SKIPPED (unsupported type): {path.name}")
            continue

        loaded = loader.load()
        for d in loaded:
            d.metadata["source"] = path.name
        print(f"{path.name}: loaded {len(loaded)} page(s)/section(s)")
        docs.extend(loaded)
    return docs


def main():
    docs = load_documents()
    if not docs:
        print("No documents found in data/docs/. Add .txt, .md or .pdf files.")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")

    reset_store()
    store = get_vectorstore()

    batch = 20
    for i in range(0, len(chunks), batch):
        store.add_documents(chunks[i:i + batch])
        print(f"  embedded {min(i + batch, len(chunks))}/{len(chunks)}")
        time.sleep(1)

    print(f"Done. Stored {len(chunks)} chunks in '{config.VECTOR_STORE}'.")


if __name__ == "__main__":
    main()