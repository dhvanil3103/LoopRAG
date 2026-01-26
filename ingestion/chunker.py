import re
import tiktoken

class ContractChunker:
    def __init__(self, max_tokens: int = 500, overlap_tokens: int = 50):
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.encoder = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        return len(self.encoder.encode(text))

    def split_into_sections(self, text: str) -> list[dict]:
        # Match patterns like "ARTICLE I", "Section 2.1", "1.", "1.1"
        section_pattern = re.compile(
            r'(?=^(ARTICLE\s+[IVXLCDM\d]+|Section\s+\d+(\.\d+)*|SCHEDULE\s+\w+|\d+\.\s+[A-Z]))',
            re.MULTILINE
        )

        splits = list(section_pattern.finditer(text))

        if not splits:
            return [{"title": "", "text": text}]

        sections = []
        for i, match in enumerate(splits):
            start = match.start()
            end = splits[i + 1].start() if i + 1 < len(splits) else len(text)
            section_text = text[start:end].strip()
            title_line = section_text.splitlines()[0].strip()
            sections.append({"title": title_line, "text": section_text})

        return sections

    def split_into_paragraphs(self, text: str) -> list[str]:
        paragraphs = re.split(r'\n\s*\n', text)
        return [p.strip() for p in paragraphs if p.strip()]

    def chunk_text(self, text: str, section_title: str = "") -> list[dict]:
        chunks = []
        paragraphs = self.split_into_paragraphs(text)

        current_chunk = ""
        current_tokens = 0

        for para in paragraphs:
            para_tokens = self.count_tokens(para)

            # If a single paragraph exceeds max, split by sentence
            if para_tokens > self.max_tokens:
                sentences = re.split(r'(?<=[.!?])\s+', para)
                for sentence in sentences:
                    s_tokens = self.count_tokens(sentence)
                    if current_tokens + s_tokens > self.max_tokens:
                        if current_chunk:
                            chunks.append({
                                "text": current_chunk.strip(),
                                "section_title": section_title
                            })
                        current_chunk = sentence
                        current_tokens = s_tokens
                    else:
                        current_chunk += " " + sentence
                        current_tokens += s_tokens
            else:
                if current_tokens + para_tokens > self.max_tokens:
                    if current_chunk:
                        chunks.append({
                            "text": current_chunk.strip(),
                            "section_title": section_title
                        })
                    # Carry over overlap from end of last chunk
                    overlap_text = self._get_overlap(current_chunk)
                    current_chunk = overlap_text + " " + para
                    current_tokens = self.count_tokens(current_chunk)
                else:
                    current_chunk += "\n\n" + para
                    current_tokens += para_tokens

        if current_chunk.strip():
            chunks.append({
                "text": current_chunk.strip(),
                "section_title": section_title
            })

        return chunks

    def _get_overlap(self, text: str) -> str:
        tokens = self.encoder.encode(text)
        overlap = tokens[-self.overlap_tokens:]
        return self.encoder.decode(overlap)

    def chunk_document(self, text: str) -> list[dict]:
        sections = self.split_into_sections(text)
        all_chunks = []
        chunk_index = 0

        for section in sections:
            chunks = self.chunk_text(section["text"], section["title"])
            for chunk in chunks:
                chunk["chunk_index"] = chunk_index
                all_chunks.append(chunk)
                chunk_index += 1

        return all_chunks