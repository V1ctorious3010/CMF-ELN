"""Build CMF-ELN's four feature channels for a drug set the authors' files do not cover.

The authors ship ``datasets/1710/dataset{1,2,3,4}.txt`` for exactly the 1710 drugs of their
DrugBank benchmark. MecDDI uses 1577 drugs, only 1235 of which are in that list, so running the
baseline on MecDDI off the shipped files silently drops 27% of the pairs and empties three classes
out of ``train``. This script rebuilds the three molecular channels from SMILES for *every* drug of
a split, with the authors' own recipe, and reindexes the protein channel onto the new drug list.

The recipe was not guessed. Each channel was reverse-engineered by rebuilding it from the authors'
own ``DB_SMI.csv`` and comparing, drug by drug, against the file they ship (``--verify`` re-runs
that check and prints the match rate):

    dataset2  Morgan/ECFP, radius 2, 1024 bits; tail = the bit index, 0-based.
              Exact set match on 227/300 probed drugs, median symmetric difference 0 bits. The
              residue is RDKit version drift on a minority of molecules, not a different recipe.
    dataset3  RDKit MACCS keys; tail = "MACCS<bit>", bit as RDKit numbers it.
              Exact set match on 300/300 probed drugs. Settled.
    dataset4  Not BRICS, whatever the paper says. Their fragments are: every ring of the SSSR
              separately (fused rings are NOT merged), every acyclic bond as its own two-atom
              piece, and every branch atom on its own -- an atom with >= 3 acyclic bonds, or a ring
              atom with >= 2. All written by MolFragmentToSmiles(canonical=True) on the parent
              molecule, which is why aromatic atoms keep their lowercase outside a ring ("cC",
              "cO") and why the vocabulary holds bare "C", "N", "[N+]". Re-canonicalising the
              fragment makes the match worse, so they do not do it.
              Exact set match on 339/400 probed drugs; ~5% of pairs differ, again version drift.
    dataset1  Drug-protein, with the authors' 35 relation types over UniProt accessions. This one
              cannot be rebuilt from SMILES, so it is filtered from their file onto the new index.
              Drugs absent from it get no protein fact, which is the -1 fill their own format uses
              for "no fact" -- and it is what our own model sees for those drugs too: of the 342
              MecDDI drugs the authors lack, exactly 1 has a protein fact in our kg_protein.

Because every drug of the output goes through this same code, the version drift above does not
make the dataset internally inconsistent; it only means the files are not byte-identical to the
authors' for the drugs they do cover. Do not mix: rebuild all four channels or use theirs.

MUDI needs two more things, both automatic. Its ids carry a ``Compound::`` prefix, which is kept in
the index (so the driver maps the split's own strings) but stripped for every lookup into the
authors' files and the SMILES map. And 374 of its 1295 drugs have no SMILES in the map at all, so
for a drug with no SMILES this script falls back to the authors' own rows for channels 2-4 when
they cover it; only what neither source knows stays empty -- 119 drugs, which the model then sees
exactly as it sees a fully cold-start-masked drug, the -1 fill. Every pair is kept either way:
dropping those drugs instead would cost 16% of MUDI's rows, and our own model does not drop them
(its configs fill a missing modality with the mean rather than discarding the row).

    python build_cmfeln_features.py --split_dir <.../mecddi_random> \
        --smiles_map <.../drugbank_smiles_map.csv> --repo <clone of CMF-ELN> --out_dir datasets/1577

Then point the driver at it with --data_dir and --event_num.

Lives in the ddi-baselines repo, outside ddi_kg.
"""

import argparse
import collections
import sys
from pathlib import Path

import pandas as pd

SPLIT_NAMES = ["train", "val_s0", "val_s1", "val_s2", "test_s0", "test_s1", "test_s2"]
CHANNELS = (1, 2, 3, 4)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split_dir", default="",
                   help="folder with train.csv, val_s0.csv, ... ; its drugs become the index")
    p.add_argument("--split_csv", action="append", default=[],
                   help="instead of --split_dir: one csv per use, for MUDI's own five files")
    p.add_argument("--smiles_map", required=True,
                   help="csv with a DrugBank id column and a SMILES column")
    p.add_argument("--repo", required=True, help="clone of github.com/lhx-cmd/CMF-ELN")
    p.add_argument("--out_dir", required=True, help="where to write DB<n>.txt and dataset1-4.txt")
    p.add_argument("--data_id", default="1710", help="which of the authors' folders to take "
                                                     "dataset1.txt from")
    p.add_argument("--verify", action="store_true",
                   help="rebuild channels 2-4 from the authors' own DB_SMI.csv and report how "
                        "exactly they reproduce the files the authors ship")
    p.add_argument("--verify_n", type=int, default=400, help="drugs to probe under --verify")
    return p.parse_args(argv)


# --------------------------------------------------------------------------------------------
# the three molecular channels
# --------------------------------------------------------------------------------------------

def morgan_tails(mol, radius=2, n_bits=1024):
    from rdkit.Chem import AllChem
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return {str(i) for i in fp.GetOnBits()}


def maccs_tails(mol):
    from rdkit.Chem import MACCSkeys
    return {f"MACCS{i}" for i in MACCSkeys.GenMACCSKeys(mol).GetOnBits()}


def fragment_tails(mol):
    """Rings of the SSSR, acyclic bonds, and branch atoms -- see the module docstring."""
    from rdkit import Chem
    out = set()

    def emit(atoms, bonds):
        out.add(Chem.MolFragmentToSmiles(mol, atomsToUse=list(atoms), bondsToUse=list(bonds),
                                         canonical=True))

    for ring in Chem.GetSymmSSSR(mol):
        atoms = set(ring)
        emit(atoms, [b.GetIdx() for b in mol.GetBonds()
                     if b.GetBeginAtomIdx() in atoms and b.GetEndAtomIdx() in atoms])
    for bond in mol.GetBonds():
        if not bond.IsInRing():
            emit([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()], [bond.GetIdx()])
    for atom in mol.GetAtoms():
        acyclic = sum(1 for b in atom.GetBonds() if not b.IsInRing())
        if acyclic >= 3 or (atom.IsInRing() and acyclic >= 2):
            emit([atom.GetIdx()], [])
    return out


BUILDERS = {2: morgan_tails, 3: maccs_tails, 4: fragment_tails}


# --------------------------------------------------------------------------------------------

def read_smiles_map(path):
    df = pd.read_csv(path, low_memory=False)
    id_col = next((c for c in df.columns if c.lower() in
                   ("drugbank_id", "db_id", "drug_id", "drug", "id")), df.columns[0])
    smi_col = next((c for c in df.columns if "smi" in c.lower()), df.columns[-1])
    out = {}
    for drug, smiles in zip(df[id_col].astype(str), df[smi_col].astype(str)):
        if drug and smiles and smiles.lower() != "nan":
            out[drug] = smiles
    print(f"smiles map: {len(out)} drugs (columns {id_col!r}, {smi_col!r})")
    return out


def split_drugs(split_dir, split_csv=()):
    """Every drug named in the split, whichever of the two file layouts it uses."""
    if split_csv:
        paths = [Path(p) for p in split_csv]
    elif split_dir:
        paths = [Path(split_dir) / f"{name}.csv" for name in SPLIT_NAMES]
    else:
        raise SystemExit("give --split_dir, or one --split_csv per file of the MUDI layout")
    drugs = set()
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: this is not an 'advanced' split folder")
        df = pd.read_csv(path, usecols=["Drug1", "Drug2"], low_memory=False)
        drugs |= set(df["Drug1"].astype(str)) | set(df["Drug2"].astype(str))
    return sorted(drugs)


def bare(drug):
    """The id the authors' files and the SMILES map use: MUDI writes ``Compound::DB04843``."""
    return drug.rsplit("::", 1)[-1]


def read_authors_channel(path, sep="//"):
    rows = collections.defaultdict(list)
    with open(path, encoding="utf8") as reader:
        for line in reader:
            line = line.rstrip("\n")
            if not line:
                continue
            head, tail, relation = line.split(sep, 2)
            rows[head].append((tail, relation))
    return rows


def build(args):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    repo = Path(args.repo)
    src = repo / "datasets" / args.data_id
    if not (src / "dataset1.txt").exists():
        raise FileNotFoundError(f"{src/'dataset1.txt'} missing: is --repo a clone of CMF-ELN?")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    drugs = split_drugs(args.split_dir, args.split_csv)
    smiles = read_smiles_map(args.smiles_map)
    print(f"split drugs: {len(drugs)}, of which SMILES known: "
          f"{sum(1 for d in drugs if bare(d) in smiles)}")
    if any(d != bare(d) for d in drugs):
        print(f"  ids carry a prefix ({drugs[0]!r}): kept in the index, stripped for lookups")

    # ---- drug index -------------------------------------------------------------------------
    db_path = out_dir / f"DB{len(drugs)}.txt"
    db_path.write_text("\n".join(drugs) + "\n", encoding="utf-8")
    print(f"wrote {db_path} ({len(drugs)} drugs)")

    # ---- channels 2, 3, 4: from SMILES, else the authors' own rows -----------------------------
    # only their 1409 folder is comma-separated
    sep = "," if args.data_id == "1409" else "//"
    authors = {num: read_authors_channel(src / f"dataset{num}.txt", sep) for num in (2, 3, 4)}
    built = {num: [] for num in (2, 3, 4)}
    unparseable, fallback, empty = [], [], []
    for drug in drugs:
        mol = Chem.MolFromSmiles(smiles[bare(drug)]) if bare(drug) in smiles else None
        if mol is None:
            if bare(drug) in smiles:
                unparseable.append(drug)
            # no SMILES of our own: take whatever the authors already describe this drug with
            rows = {num: authors[num].get(bare(drug), []) for num in (2, 3, 4)}
            (fallback if any(rows.values()) else empty).append(drug)
            for num in (2, 3, 4):
                for tail, relation in rows[num]:
                    built[num].append((drug, tail, relation))
            continue
        for num in (2, 3, 4):
            try:
                tails = BUILDERS[num](mol)
            except Exception as exc:                       # noqa: BLE001
                print(f"  ! {drug} channel {num}: {type(exc).__name__}: {exc}")
                continue
            for tail in sorted(tails):
                built[num].append((drug, tail, "include"))
    print(f"  channels 2-4: {len(drugs) - len(fallback) - len(empty)} drug(s) built from SMILES, "
          f"{len(fallback)} taken from the authors' files, {len(empty)} left empty (-1 fill, "
          f"same as a cold-start-masked drug)")
    if unparseable:
        print(f"  {len(unparseable)} drug(s) RDKit could not parse: {unparseable[:8]}")
    if empty:
        print(f"  empty: {empty[:8]}")

    # ---- channel 1 reindexed from the authors' file --------------------------------------------
    keep = {bare(d) for d in drugs}
    authors1 = read_authors_channel(src / "dataset1.txt")
    built[1] = [(h, t, r) for h in drugs if bare(h) in authors1 for t, r in authors1[bare(h)]]
    covered = sum(1 for d in drugs if bare(d) in authors1)
    print(f"  dataset1: kept {len(built[1])} fact(s) for {covered}/{len(drugs)} drugs "
          f"({len(built[1]) and len({h for h, _, _ in built[1]})} with >=1 fact); "
          f"dropped {sum(len(v) for k, v in authors1.items() if k not in keep)} fact(s) "
          f"of drugs outside this split")

    # ---- write ---------------------------------------------------------------------------------
    for num in CHANNELS:
        path = out_dir / f"dataset{num}.txt"
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for head, tail, relation in built[num]:
                # the driver splits on '//' with maxsplit=2, so a tail may not contain it
                assert "//" not in tail, f"dataset{num}: tail {tail!r} contains the separator"
                fh.write(f"{head}//{tail}//{relation}\n")
        tails = len({t for _, t, _ in built[num]})
        rels = len({r for _, _, r in built[num]})
        heads = len({h for h, _, _ in built[num]})
        print(f"wrote {path}: {len(built[num])} rows, {heads} drugs, {tails} tails, "
              f"{rels} relation(s)")

    print(f"\npoint the driver at it:\n"
          f"  --data_dir {out_dir}  --n_drug {len(drugs)}")
    return built


# --------------------------------------------------------------------------------------------

def verify(args):
    """Rebuild channels 2-4 from the authors' own SMILES and compare to the files they ship."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    src = Path(args.repo) / "datasets" / args.data_id
    smiles = {}
    for line in (src / "DB_SMI.csv").read_text(encoding="utf-8").splitlines()[1:]:
        if line.strip():
            k, v = line.split(",", 1)
            smiles[k] = v
    print(f"verifying against {src}, {len(smiles)} SMILES")
    for num in (2, 3, 4):
        theirs = collections.defaultdict(set)
        for head, pairs in read_authors_channel(src / f"dataset{num}.txt").items():
            theirs[head] = {t for t, _ in pairs}
        probe = [d for d in list(theirs)[:args.verify_n] if d in smiles]
        exact = pairs_same = pairs_total = 0
        for drug in probe:
            mol = Chem.MolFromSmiles(smiles[drug])
            if mol is None:
                continue
            mine = BUILDERS[num](mol)
            exact += mine == theirs[drug]
            pairs_same += len(mine & theirs[drug])
            pairs_total += len(theirs[drug])
        print(f"  dataset{num}: exact set match {exact}/{len(probe)} drugs "
              f"({exact / len(probe) * 100:.1f}%), pairs reproduced "
              f"{pairs_same}/{pairs_total} ({pairs_same / pairs_total * 100:.1f}%)")


def main(argv=None):
    args = parse_args(argv)
    if args.verify:
        verify(args)
    build(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
