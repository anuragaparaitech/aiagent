def chunk_text(text: str, max_chars: int = 800, overlap: int = 100) -> list[str]:
    """Split on paragraphs, then pack them into chunks of ~max_chars."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, current = [], ""

    for para in paragraphs:
        if len(current) + len(para) + 2 <= max_chars:
            current += ("\n\n" if current else "") + para
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:] if current else ""
            current = (tail + "\n\n" + para) if tail else para

    if current:
        chunks.append(current)
    return chunks