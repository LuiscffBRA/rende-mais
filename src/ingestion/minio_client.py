"""Cliente S3 para Arquitetura Medalhao (MinIO) com fallback local automatico."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import (
    BRONZE_DIR,
    DATA_DIR,
    GOLD_DIR,
    MINIO_ACCESS_KEY,
    MINIO_ENABLED,
    MINIO_ENDPOINT,
    MINIO_SECRET_KEY,
    SILVER_DIR,
)

LAYER_DIRS = {
    "bronze": BRONZE_DIR,
    "silver": SILVER_DIR,
    "gold": GOLD_DIR,
}
MANIFEST_PATH = DATA_DIR / "medallion_manifest.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


class MedallionStore:
    """Abstrai escrita/leitura nas camadas Bronze, Silver e Gold (MinIO S3 + disco)."""

    def __init__(self, try_minio: bool | None = None) -> None:
        self.try_minio = MINIO_ENABLED if try_minio is None else try_minio
        self.s3 = None
        self.backend = "local_fallback"
        if self.try_minio:
            try:
                import boto3
                from botocore.config import Config

                client = boto3.client(
                    "s3",
                    endpoint_url=MINIO_ENDPOINT,
                    aws_access_key_id=MINIO_ACCESS_KEY,
                    aws_secret_access_key=MINIO_SECRET_KEY,
                    config=Config(connect_timeout=2, read_timeout=3, retries={"max_attempts": 1}),
                )
                client.list_buckets()
                self.s3 = client
                self.backend = "minio_s3"
            except Exception:
                self.s3 = None
                self.backend = "local_fallback"

    def _ensure_bucket(self, layer: str) -> None:
        if self.s3 is None:
            return
        existing = {b["Name"] for b in self.s3.list_buckets().get("Buckets", [])}
        if layer not in existing:
            self.s3.create_bucket(Bucket=layer)

    def register_artifact(
        self,
        layer: str,
        local_path: Path,
        rows: int | None = None,
        description: str = "",
        source: str = "",
    ) -> dict[str, Any]:
        """Sincroniza um arquivo local na camada Medalhao e registra no manifesto JSON."""
        if layer not in LAYER_DIRS:
            raise ValueError(f"Camada invalida: {layer}. Use bronze, silver ou gold.")

        key = local_path.name
        synced_minio = False
        if self.s3 is not None:
            try:
                self._ensure_bucket(layer)
                self.s3.upload_file(str(local_path), layer, key)
                synced_minio = True
            except Exception:
                synced_minio = False

        entry = {
            "layer": layer,
            "object_key": f"s3://{layer}/{key}",
            "local_path": str(local_path.relative_to(DATA_DIR.parent)).replace("\\", "/"),
            "size_bytes": local_path.stat().st_size if local_path.exists() else 0,
            "sha256_short": _sha256(local_path) if local_path.exists() else "",
            "rows": rows,
            "source": source,
            "description": description,
            "synced_minio": synced_minio,
            "backend": "minio_s3" if synced_minio else "local_fallback",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        manifest = self.load_manifest()
        objects = [o for o in manifest.get("objects", []) if not (o["layer"] == layer and o["object_key"] == entry["object_key"])]
        objects.append(entry)
        manifest = {
            "project": "Rende+",
            "architecture": "Medallion (Bronze -> Silver -> Gold)",
            "active_backend": self.backend,
            "endpoint": MINIO_ENDPOINT,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "objects": sorted(objects, key=lambda x: ({"bronze": 0, "silver": 1, "gold": 2}[x["layer"]], x["object_key"])),
        }
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return entry

    @staticmethod
    def load_manifest() -> dict[str, Any]:
        if MANIFEST_PATH.exists():
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        return {"objects": []}
