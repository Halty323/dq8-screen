"""Campaign definition: load, freeze, hash.

A campaign is append-only. `register` writes a frozen copy and a content hash;
that hash is the campaign id. Any later change to campaign.yaml yields a
different id, which is the point: a published screen whose definition shifted
afterwards is worthless to anyone reading the results.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class CampaignError(RuntimeError):
    pass


def _canonical(obj: Any) -> str:
    """Stable JSON serialisation, so the hash does not depend on key order
    or on YAML formatting."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True)
class Campaign:
    root: Path
    spec: dict

    # ------------------------------------------------------------- loading
    @classmethod
    def load(cls, root: str | Path) -> "Campaign":
        root = Path(root)
        path = root / "campaign.yaml"
        if not path.exists():
            raise CampaignError(f"no campaign.yaml in {root}")
        spec = yaml.safe_load(path.read_text())
        cls._validate(spec)
        return cls(root=root, spec=spec)

    @staticmethod
    def _validate(spec: dict) -> None:
        required = ["name", "target", "site", "library", "method",
                    "work_units", "verification", "shortlist", "publishing"]
        missing = [k for k in required if k not in spec]
        if missing:
            raise CampaignError(f"campaign.yaml missing sections: {missing}")

        site = spec["site"]
        if len(site.get("box_center", [])) != 3 or len(site.get("box_size", [])) != 3:
            raise CampaignError("site.box_center and site.box_size must each have 3 numbers")

        sl = spec["shortlist"]
        if sl.get("direction") not in ("ascending", "descending"):
            raise CampaignError("shortlist.direction must be 'ascending' or 'descending'")
        if not isinstance(sl.get("cutoff"), (int, float)):
            raise CampaignError("shortlist.cutoff must be a number, fixed before the run")

    # -------------------------------------------------------------- identity
    @property
    def name(self) -> str:
        return self.spec["name"]

    def digest(self) -> str:
        """Content hash of the campaign definition.

        `method.payload_sha256` is included: a different docking binary is a
        different campaign, because its scores are not comparable.
        """
        return hashlib.sha256(_canonical(self.spec).encode()).hexdigest()

    @property
    def campaign_id(self) -> str:
        return f"{self.name}-{self.digest()[:12]}"

    # ---------------------------------------------------------------- paths
    @property
    def work_dir(self) -> Path:
        return self.root / "_work"

    @property
    def published_dir(self) -> Path:
        return self.root / "published"

    @property
    def registration_path(self) -> Path:
        return self.published_dir / "campaign.registered.json"

    # ----------------------------------------------------------- registration
    def register(self, *, force: bool = False) -> dict:
        """Freeze the definition. Refuses to overwrite a different one."""
        self.published_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "campaign_id": self.campaign_id,
            "definition_sha256": self.digest(),
            "definition": self.spec,
        }
        if self.registration_path.exists() and not force:
            existing = json.loads(self.registration_path.read_text())
            if existing["definition_sha256"] != record["definition_sha256"]:
                raise CampaignError(
                    "campaign.yaml has changed since registration.\n"
                    f"  registered: {existing['campaign_id']}\n"
                    f"  current:    {record['campaign_id']}\n"
                    "A campaign is append-only. Copy the directory and register "
                    "the change as a new campaign."
                )
            return existing
        self.registration_path.write_text(json.dumps(record, indent=2, sort_keys=True))
        return record

    def require_registered(self) -> dict:
        if not self.registration_path.exists():
            raise CampaignError(
                "campaign is not registered. Run `dq8screen register` before "
                "docking anything: the definition is the pre-registration."
            )
        record = json.loads(self.registration_path.read_text())
        if record["definition_sha256"] != self.digest():
            raise CampaignError(
                "campaign.yaml no longer matches its registration. Results "
                "produced now would not belong to the published campaign."
            )
        return record

    # -------------------------------------------------------------- library
    def ligands(self) -> list[tuple[str, str]]:
        """[(identifier, smiles)] in file order. Order fixes the work units."""
        path = self.root / self.spec["library"]["file"]
        if not path.exists():
            raise CampaignError(f"library file not found: {path}")
        out: list[tuple[str, str]] = []
        seen: set[str] = set()
        for lineno, raw in enumerate(path.read_text().splitlines(), 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                raise CampaignError(f"{path}:{lineno}: expected 'SMILES identifier'")
            smiles, ident = parts[0], parts[1]
            if ident in seen:
                raise CampaignError(f"{path}:{lineno}: duplicate identifier {ident!r}")
            seen.add(ident)
            out.append((ident, smiles))
        return out

    def work_units(self) -> list[list[tuple[str, str]]]:
        n = int(self.spec["work_units"]["ligands_per_unit"])
        ligands = self.ligands()
        return [ligands[i:i + n] for i in range(0, len(ligands), n)]
