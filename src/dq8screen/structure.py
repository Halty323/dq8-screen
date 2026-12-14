"""Structure primitives: PDB parsing, sequence alignment, superposition, SASA.

Everything here is numpy only, on purpose. Track B's objective function has to
be computable without a GPU, without a learned model and without a licence,
because it is the thing that judges the designs rather than the thing that
makes them.

Why these four and nothing else:

  parse       the ternary TCR complexes and the design outputs are PDB files
  align       the published DQ8 structures do NOT share a residue numbering
              (see footprint.py), so residue numbers cannot be trusted
  superpose   mapping a TCR from its own crystal onto our reference complex is
              the only numbering-free way to ask what surface it covers
  sasa        "covered" is a statement about solvent-accessible area, so the
              metric has to measure area, not count contacts
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------- constants

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
    # modified residues seen in these entries, mapped to their parent
    "MSE": "M", "SEP": "S", "TPO": "T", "PTR": "Y", "CSO": "C", "CME": "C",
}

# Bondi radii, the set Shrake & Rupley's successors use. Element symbol keys.
VDW_RADII = {
    "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "H": 1.20,
    "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98, "SE": 1.90,
}
DEFAULT_RADIUS = 1.70
PROBE_RADIUS = 1.40  # a water


class StructureError(RuntimeError):
    pass


# ------------------------------------------------------------------ parsing

@dataclass(frozen=True)
class Residue:
    """One amino-acid residue. `key` is (chain, resseq+icode) as written."""
    chain: str
    resid: str          # residue number plus insertion code, stripped
    name: str           # three-letter
    letter: str         # one-letter, X if unknown
    atom_names: tuple[str, ...]
    elements: tuple[str, ...]
    coords: np.ndarray  # (n_atoms, 3)

    @property
    def key(self) -> tuple[str, str]:
        return (self.chain, self.resid)

    @property
    def ca(self) -> np.ndarray | None:
        for i, n in enumerate(self.atom_names):
            if n == "CA":
                return self.coords[i]
        return None

    @property
    def radii(self) -> np.ndarray:
        return np.array([VDW_RADII.get(e, DEFAULT_RADIUS) for e in self.elements])


def _element(line: str, atom_name: str) -> str:
    el = line[76:78].strip().upper()
    if el:
        return el
    # Fall back to the atom name's leading alphabetic character.
    for ch in atom_name:
        if ch.isalpha():
            return ch.upper()
    return "C"


def parse_pdb(text: str, *, chains: set[str] | None = None,
              hetatm: bool = False) -> list[Residue]:
    """Residues in file order. Hydrogens and alternate locations are dropped.

    Only the first altloc of each atom is kept, which is what every structural
    tool does by default and what the receptor prep in this repo already did.
    """
    out: list[Residue] = []
    cur_key: tuple[str, str] | None = None
    names: list[str] = []
    els: list[str] = []
    xyz: list[list[float]] = []
    cur_chain = cur_resid = cur_name = ""
    seen_atoms: set[str] = set()

    def flush() -> None:
        if cur_key is None or not names:
            return
        out.append(Residue(
            chain=cur_chain, resid=cur_resid, name=cur_name,
            letter=AA3.get(cur_name, "X"),
            atom_names=tuple(names), elements=tuple(els),
            coords=np.array(xyz, dtype=float),
        ))

    for line in text.splitlines():
        record = line[:6]
        if record == "ENDMDL":
            break  # first model only
        is_atom = record.startswith("ATOM")
        is_het = record.startswith("HETATM")
        if not (is_atom or (hetatm and is_het)):
            continue
        if len(line) < 54:
            continue
        chain = line[21]
        if chains is not None and chain not in chains:
            continue
        resname = line[17:20].strip()
        if resname not in AA3:
            continue  # waters, sugars, ions: not part of the protein surface
        atom_name = line[12:16].strip()
        element = _element(line, atom_name)
        if element == "H":
            continue
        altloc = line[16]
        resid = line[22:27].strip()
        key = (chain, resid)
        if key != cur_key:
            flush()
            cur_key = key
            cur_chain, cur_resid, cur_name = chain, resid, resname
            names, els, xyz, seen_atoms = [], [], [], set()
        if altloc not in (" ", "A", "1"):
            continue
        if atom_name in seen_atoms:
            continue
        seen_atoms.add(atom_name)
        names.append(atom_name)
        els.append(element)
        xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    flush()
    if not out:
        raise StructureError("no protein residues parsed")
    return out


def _cif_rows(text: str):
    """Yield the _atom_site loop of an mmCIF as dicts, keys without the prefix.

    A deliberately small parser. RFdiffusion3 writes gzipped mmCIF and nothing
    else, so without this the scoring half of Track B cannot read its own
    pipeline's output - and it would discover that only after the design run
    had been paid for. Handling the one loop that matters keeps structure.py
    dependency-free, which is the property that lets a volunteer client
    recompute a score.
    """
    lines = text.splitlines()
    i, n = 0, len(lines)
    while i < n:
        if lines[i].strip() != "loop_":
            i += 1
            continue
        i += 1
        columns: list[str] = []
        while i < n and lines[i].lstrip().startswith("_"):
            columns.append(lines[i].strip())
            i += 1
        if not columns or not columns[0].startswith("_atom_site."):
            continue
        names = [c.split(".", 1)[1] for c in columns]
        while i < n:
            line = lines[i]
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped == "loop_" \
                    or stripped.startswith("_") or stripped.startswith("data_"):
                break
            values = _split_cif(stripped)
            i += 1
            if len(values) != len(names):
                continue
            yield dict(zip(names, values))
        return


def _split_cif(line: str) -> list[str]:
    """Whitespace split that respects mmCIF's single and double quoting."""
    out, cur, quote = [], [], ""
    for ch in line:
        if quote:
            if ch == quote:
                quote = ""
                out.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
        elif ch in "'\"":
            quote = ch
        elif ch.isspace():
            if cur:
                out.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


def _cif_value(row: dict, *keys: str) -> str:
    for k in keys:
        v = row.get(k)
        if v not in (None, ".", "?", ""):
            return v
    return ""


def parse_mmcif(text: str, *, chains: set[str] | None = None) -> list[Residue]:
    """Residues from an mmCIF's _atom_site loop. First model only.

    auth_* fields are preferred over label_* where present, because auth_*
    carries the numbering a PDB file would show and the footprint is expressed
    in exactly that numbering.
    """
    out: list[Residue] = []
    cur_key = None
    names: list[str] = []
    els: list[str] = []
    xyz: list[list[float]] = []
    cur_chain = cur_resid = cur_name = ""
    seen: set[str] = set()
    model = None

    def flush() -> None:
        if cur_key is None or not names:
            return
        out.append(Residue(cur_chain, cur_resid, cur_name,
                           AA3.get(cur_name, "X"), tuple(names), tuple(els),
                           np.array(xyz, dtype=float)))

    for row in _cif_rows(text):
        this_model = row.get("pdbx_PDB_model_num", "1")
        if model is None:
            model = this_model
        elif this_model != model:
            break
        resname = _cif_value(row, "auth_comp_id", "label_comp_id")
        if resname not in AA3:
            continue
        element = _cif_value(row, "type_symbol").upper()
        if element == "H":
            continue
        chain = _cif_value(row, "auth_asym_id", "label_asym_id")
        if chains is not None and chain not in chains:
            continue
        atom_name = _cif_value(row, "auth_atom_id", "label_atom_id")
        seq = _cif_value(row, "auth_seq_id", "label_seq_id")
        icode = _cif_value(row, "pdbx_PDB_ins_code")
        resid = f"{seq}{icode}"
        altloc = _cif_value(row, "label_alt_id")
        key = (chain, resid)
        if key != cur_key:
            flush()
            cur_key = key
            cur_chain, cur_resid, cur_name = chain, resid, resname
            names, els, xyz, seen = [], [], [], set()
        if altloc and altloc not in ("A", "1"):
            continue
        if atom_name in seen:
            continue
        seen.add(atom_name)
        names.append(atom_name)
        els.append(element or "C")
        try:
            xyz.append([float(row["Cartn_x"]), float(row["Cartn_y"]),
                        float(row["Cartn_z"])])
        except (KeyError, ValueError):
            names.pop(), els.pop()
            continue
    flush()
    if not out:
        raise StructureError("no protein residues parsed from mmCIF")
    return out


def read_structure(path, *, chains: set[str] | None = None) -> list[Residue]:
    """Parse .pdb, .cif or .cif.gz by extension. RFdiffusion3 writes .cif.gz."""
    import gzip
    from pathlib import Path as _Path

    path = _Path(path)
    name = path.name.lower()
    if name.endswith(".gz"):
        text = gzip.decompress(path.read_bytes()).decode("utf-8", "replace")
        name = name[:-3]
    else:
        text = path.read_text()
    if name.endswith((".cif", ".bcif", ".mmcif")):
        return parse_mmcif(text, chains=chains)
    return parse_pdb(text, chains=chains)


STRUCTURE_SUFFIXES = ("*.pdb", "*.cif", "*.cif.gz", "*.pdb.gz")


def by_chain(residues: list[Residue]) -> dict[str, list[Residue]]:
    d: dict[str, list[Residue]] = {}
    for r in residues:
        d.setdefault(r.chain, []).append(r)
    return d


def sequence(residues: list[Residue]) -> str:
    return "".join(r.letter for r in residues)


def atom_table(residues: list[Residue]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(coords (N,3), radii (N,), residue_index (N,)) over a residue list."""
    coords = np.concatenate([r.coords for r in residues]) if residues else np.zeros((0, 3))
    radii = np.concatenate([r.radii for r in residues]) if residues else np.zeros(0)
    index = np.concatenate([np.full(len(r.atom_names), i) for i, r in enumerate(residues)]) \
        if residues else np.zeros(0, dtype=int)
    return coords, radii, index.astype(int)


# ---------------------------------------------------------------- alignment

def align_global(a: str, b: str, *, match: int = 2, mismatch: int = -1,
                 gap: int = -3) -> list[tuple[int | None, int | None]]:
    """Needleman-Wunsch. Returns aligned index pairs, None for a gap.

    Identity scoring is deliberate. Every pair of chains this is used on is the
    same gene product (DQA1*03:01 or DQB1*03:02) differing only by construct
    tags, mutations and disordered ends, so a substitution matrix would add
    nothing and would make a mis-assignment easier to miss.
    """
    n, m = len(a), len(b)
    score = np.zeros((n + 1, m + 1), dtype=np.int64)
    score[:, 0] = np.arange(n + 1) * gap
    score[0, :] = np.arange(m + 1) * gap
    # 0 diagonal, 1 up (gap in b), 2 left (gap in a)
    trace = np.zeros((n + 1, m + 1), dtype=np.int8)
    trace[1:, 0] = 1
    trace[0, 1:] = 2
    for i in range(1, n + 1):
        ai = a[i - 1]
        prev, cur = score[i - 1], score[i]
        for j in range(1, m + 1):
            diag = prev[j - 1] + (match if ai == b[j - 1] else mismatch)
            up = prev[j] + gap
            left = cur[j - 1] + gap
            best = diag
            t = 0
            if up > best:
                best, t = up, 1
            if left > best:
                best, t = left, 2
            cur[j] = best
            trace[i, j] = t
    pairs: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        t = trace[i, j]
        if t == 0:
            i, j = i - 1, j - 1
            pairs.append((i, j))
        elif t == 1:
            i -= 1
            pairs.append((i, None))
        else:
            j -= 1
            pairs.append((None, j))
    pairs.reverse()
    return pairs


def matched_pairs(a: str, b: str, **kw) -> list[tuple[int, int]]:
    """Aligned positions where both sides have a residue AND they are identical.

    Requiring identity is what makes this safe to feed to Kabsch: a mutated or
    tagged position is simply left out of the superposition rather than pulling
    on it.
    """
    return [(i, j) for i, j in align_global(a, b, **kw)
            if i is not None and j is not None and a[i] == b[j]]


# ------------------------------------------------------------ superposition

def kabsch(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Rotation R and translation t minimising |(mobile @ R + t) - target|.

    Returns (R, t, rmsd).
    """
    if mobile.shape != target.shape or mobile.ndim != 2 or mobile.shape[1] != 3:
        raise StructureError("kabsch needs two matching (n,3) arrays")
    if len(mobile) < 3:
        raise StructureError("kabsch needs at least 3 points")
    mc, tc = mobile.mean(axis=0), target.mean(axis=0)
    p, q = mobile - mc, target - tc
    h = p.T @ q
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    r = r.T  # so that (x @ r) applies it to row vectors
    moved = p @ r
    rmsd = float(np.sqrt(((moved - q) ** 2).sum(axis=1).mean()))
    return r, tc - mc @ r, rmsd


def apply_transform(residues: list[Residue], r: np.ndarray,
                    t: np.ndarray) -> list[Residue]:
    return [Residue(x.chain, x.resid, x.name, x.letter, x.atom_names,
                    x.elements, x.coords @ r + t) for x in residues]


# ------------------------------------------------------------------- SASA

def _sphere_points(n: int) -> np.ndarray:
    """n roughly equidistant points on the unit sphere (golden spiral)."""
    k = np.arange(n, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * k / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * k
    return np.column_stack([np.cos(theta) * np.sin(phi),
                            np.sin(theta) * np.sin(phi),
                            np.cos(phi)])


def _neighbour_cells(coords: np.ndarray, cutoff: float) -> dict:
    cells: dict[tuple[int, int, int], list[int]] = {}
    keys = np.floor(coords / cutoff).astype(int)
    for i, key in enumerate(map(tuple, keys)):
        cells.setdefault(key, []).append(i)
    return cells, keys


def sasa(coords: np.ndarray, radii: np.ndarray, *, probe: float = PROBE_RADIUS,
         n_points: int = 256, subset: np.ndarray | None = None) -> np.ndarray:
    """Shrake-Rupley per-atom solvent-accessible surface area, in A^2.

    `subset` restricts which atoms get an area computed (every atom still
    occludes). That is what makes the occlusion metric affordable: only the
    footprint's own atoms need areas, but the whole complex must shadow them.
    """
    coords = np.asarray(coords, dtype=float)
    radii = np.asarray(radii, dtype=float)
    n = len(coords)
    if n == 0:
        return np.zeros(0)
    inflated = radii + probe
    cutoff = float(2.0 * inflated.max())
    cells, keys = _neighbour_cells(coords, cutoff)
    points = _sphere_points(n_points)
    todo = range(n) if subset is None else [int(i) for i in subset]
    areas = np.zeros(n)
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
               for dz in (-1, 0, 1)]
    for i in todo:
        kx, ky, kz = keys[i]
        cand: list[int] = []
        for dx, dy, dz in offsets:
            cand.extend(cells.get((kx + dx, ky + dy, kz + dz), ()))
        cand = np.array([c for c in cand if c != i], dtype=int)
        ri = inflated[i]
        test = coords[i] + points * ri
        if len(cand):
            d2 = ((test[:, None, :] - coords[None, cand, :]) ** 2).sum(axis=2)
            buried = (d2 < (inflated[cand] ** 2)[None, :]).any(axis=1)
            accessible = int((~buried).sum())
        else:
            accessible = n_points
        areas[i] = 4.0 * np.pi * ri * ri * accessible / n_points
    return areas


def residue_sasa(residues: list[Residue], *, probe: float = PROBE_RADIUS,
                 n_points: int = 256,
                 of: list[int] | None = None,
                 context: list[Residue] | None = None) -> np.ndarray:
    """Per-residue SASA over `residues`, optionally shadowed by `context` too.

    `of` selects which residues get an area (indices into `residues`).
    """
    own_coords, own_radii, own_index = atom_table(residues)
    if context:
        ctx_coords, ctx_radii, _ = atom_table(context)
        coords = np.concatenate([own_coords, ctx_coords])
        radii = np.concatenate([own_radii, ctx_radii])
    else:
        coords, radii = own_coords, own_radii
    if of is None:
        subset = np.arange(len(own_coords))
    else:
        want = set(of)
        subset = np.array([k for k in range(len(own_coords))
                           if own_index[k] in want], dtype=int)
    atom_areas = sasa(coords, radii, probe=probe, n_points=n_points, subset=subset)
    out = np.zeros(len(residues))
    np.add.at(out, own_index, atom_areas[:len(own_coords)])
    return out


# ---------------------------------------------------------------- contacts

def contact_residues(a: list[Residue], b: list[Residue], *,
                     cutoff: float = 4.5) -> tuple[set[int], set[int]]:
    """Indices in `a` and in `b` whose heavy atoms come within `cutoff`."""
    ca, _, ia = atom_table(a)
    cb, _, ib = atom_table(b)
    if len(ca) == 0 or len(cb) == 0:
        return set(), set()
    hit_a: set[int] = set()
    hit_b: set[int] = set()
    # Chunked to keep the pairwise block small; these are <10k atoms each.
    step = 2048
    c2 = cutoff * cutoff
    for s in range(0, len(ca), step):
        block = ca[s:s + step]
        d2 = ((block[:, None, :] - cb[None, :, :]) ** 2).sum(axis=2)
        close = d2 < c2
        if close.any():
            ai, bi = np.nonzero(close)
            hit_a.update(ia[s + ai].tolist())
            hit_b.update(ib[bi].tolist())
    return hit_a, hit_b


def write_pdb(residues: list[Residue], *, remarks: list[str] | None = None
              ) -> str:
    """Serialise residues back to PDB.

    Needed because the volunteer server hands clients a structure it prepared
    in memory -- a trimmed reference complex, or a receptor moved into that
    complex's frame -- and a client must receive exactly the atoms that were
    hashed, not a recipe for reproducing them. Round-trips through parse_pdb
    to the 0.001 A the format carries.
    """
    lines = [f"REMARK   1 {r}"[:80] for r in (remarks or [])]
    serial = 0
    last_chain = None
    for res in residues:
        if last_chain is not None and res.chain != last_chain:
            serial += 1
            lines.append(f"TER   {serial:5d}")
        last_chain = res.chain
        num = "".join(c for c in res.resid if c.isdigit() or c == "-")
        icode = res.resid[len(num):].strip() or " "
        if not num:
            raise StructureError(f"residue id {res.resid!r} has no number")
        for name, element, (x, y, z) in zip(res.atom_names, res.elements,
                                            res.coords):
            serial += 1
            # Atom names of one or two characters start in column 14, longer
            # ones in column 13; that is what every reader expects.
            atom = f" {name:<3}" if len(name) < 4 else name
            lines.append(
                f"ATOM  {serial:5d} {atom}{' '}{res.name:>3} {res.chain}"
                f"{int(num):4d}{icode}   {x:8.3f}{y:8.3f}{z:8.3f}"
                f"{1.0:6.2f}{0.0:6.2f}          {element:>2}")
    serial += 1
    lines.append(f"TER   {serial:5d}")
    lines.append("END")
    return "\n".join(lines) + "\n"
