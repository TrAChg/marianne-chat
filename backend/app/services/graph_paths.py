from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GraphPath:
    source_entity: str
    relation: str
    target_entity: str
    hop: int
    weight: float
    attachment_id: str
    filename: str
    evidence_chunk_id: str
    evidence_page: int | None
    evidence_excerpt: str

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "source_entity": self.source_entity,
            "relation": self.relation,
            "target_entity": self.target_entity,
            "hop": self.hop,
            "weight": self.weight,
            "attachment_id": self.attachment_id,
            "filename": self.filename,
            "evidence_chunk_id": self.evidence_chunk_id,
            "evidence_page": self.evidence_page,
            "evidence_excerpt": self.evidence_excerpt,
        }
