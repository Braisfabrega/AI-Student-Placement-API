"""
Pipeline ETL - Student Placement Dataset (Sessió 6)

Carrega CSV, normalitza columnes, codifica categòriques,
valida, i guarda splits en format Parquet.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from sklearn.model_selection import train_test_split
import sys

from app.config import setup_logging

logger = logging.getLogger(__name__)

DEFAULT_INPUT = "data/student_placement.csv"
DEFAULT_OUTPUT = "data/student_placement_clean.parquet"
RANDOM_SEED = 42
TRAIN_RATIO = 0.60
VAL_RATIO = 0.20
PROD_RATIO = 0.20


def load_csv(file_path: str) -> pd.DataFrame:
    """Carrega un fitxer CSV i mostra informació bàsica."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Fitxer no trobat: {file_path}")

    logger.info(f"Carregant dades de: {file_path}")
    df = pd.read_csv(file_path)
    logger.info(f"Dimensions: {df.shape[0]} files x {df.shape[1]} columnes")
    logger.info(f"Columnes: {list(df.columns)}")
    return df


def validate_basic(df: pd.DataFrame) -> bool:
    """Validació bàsica: valors faltants i DataFrame buit."""
    is_valid = True

    missing = df.isnull().sum()
    missing_cols = missing[missing > 0]
    if len(missing_cols) > 0:
        logger.warning("Valors faltants detectats:")
        for col, count in missing_cols.items():
            pct = (count / len(df)) * 100
            logger.warning(f"  {col}: {count} ({pct:.1f}%)")
    else:
        logger.info("Cap valor faltant detectat")

    if df.empty:
        logger.error("El DataFrame està buit!")
        is_valid = False

    return is_valid


def save_parquet(df: pd.DataFrame, output_path: str) -> None:
    """Guarda el DataFrame en format Parquet."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    size_kb = path.stat().st_size / 1024
    logger.info(f"Guardat: {path} ({size_kb:.1f} KB, {len(df)} files)")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalitza els noms de columnes i prepara el dataset per l'entrenament.

    Decisions de preprocessament:
    - Elimina Student_ID (metadada sense valor predictiu)
    - Converteix tots els noms de columna a lowercase amb underscore
    - Converteix Placement_Status a target binari: Placed=1, Not Placed=0
    - Codifica Gender: Male=1, Female=0
    - Codifica Degree: B.Tech=0, BCA=1, MCA=2, B.Sc=3
    - Codifica Branch: ECE=0, ME=1, Civil=2, CSE=3, IT=4
    """
    df = df.copy()

    # Eliminar columna de metadades sense valor predictiu
    cols_to_drop = [c for c in ['Student_ID'] if c in df.columns]
    if cols_to_drop:
        logger.info(f"Eliminant columnes de metadades: {cols_to_drop}")
        df = df.drop(columns=cols_to_drop)

    # Reanomenar columnes a lowercase
    rename_map = {
        'Age': 'age',
        'Gender': 'gender',
        'Degree': 'degree',
        'Branch': 'branch',
        'CGPA': 'cgpa',
        'Internships': 'internships',
        'Projects': 'projects',
        'Coding_Skills': 'coding_skills',
        'Communication_Skills': 'communication_skills',
        'Aptitude_Test_Score': 'aptitude_test_score',
        'Soft_Skills_Rating': 'soft_skills_rating',
        'Certifications': 'certifications',
        'Backlogs': 'backlogs',
        'Placement_Status': 'target',
    }
    df = df.rename(columns=rename_map)

    # Convertir target a binari: Placed=1, Not Placed=0
    if 'target' in df.columns:
        df['target'] = (df['target'] == 'Placed').astype(int)
        counts = df['target'].value_counts()
        logger.info(f"Target binari: {counts.to_dict()}")

    # Codificar Gender (binari): Female=0, Male=1
    if 'gender' in df.columns:
        df['gender'] = (df['gender'] == 'Male').astype(int)

    # Codificar Degree (ordinal per proximitat al mercat laboral)
    degree_map = {'B.Tech': 0, 'BCA': 1, 'MCA': 2, 'B.Sc': 3}
    if 'degree' in df.columns:
        df['degree'] = df['degree'].map(degree_map)
        logger.info(f"Degree codificat: {degree_map}")

    # Codificar Branch (ordinals arbitraris - no hi ha jerarquia natural)
    branch_map = {'ECE': 0, 'ME': 1, 'Civil': 2, 'CSE': 3, 'IT': 4}
    if 'branch' in df.columns:
        df['branch'] = df['branch'].map(branch_map)
        logger.info(f"Branch codificat: {branch_map}")

    logger.info(f"Columnes normalitzades: {list(df.columns)}")
    return df


def create_splits(df: pd.DataFrame) -> tuple:
    """
    Crea splits estratificats 60/20/20.

    Estratègia en dos passos:
    1. Separar training (60%) de la resta (40%)
    2. Dividir la resta en validation (20%) i production (20%)
    """
    stratify_col = 'target' if 'target' in df.columns else None
    stratify = df[stratify_col] if stratify_col else None

    train_df, rest_df = train_test_split(
        df,
        test_size=1 - TRAIN_RATIO,
        random_state=RANDOM_SEED,
        stratify=stratify,
    )

    stratify_rest = rest_df[stratify_col] if stratify_col else None
    val_df, prod_df = train_test_split(
        rest_df,
        test_size=0.5,
        random_state=RANDOM_SEED,
        stratify=stratify_rest,
    )

    total = len(df)
    logger.info("Splits creats:")
    logger.info(f"  Training:   {len(train_df):5d} files ({len(train_df)/total:.1%})")
    logger.info(f"  Validation: {len(val_df):5d} files ({len(val_df)/total:.1%})")
    logger.info(f"  Production: {len(prod_df):5d} files ({len(prod_df)/total:.1%})")

    return train_df, val_df, prod_df


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    prod_df: pd.DataFrame,
    output_dir: str = "data",
) -> None:
    """Guarda els tres splits com a fitxers Parquet."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for name, df in [
        ("training_set", train_df),
        ("validation_set", val_df),
        ("production_set", prod_df),
    ]:
        path = out / f"{name}.parquet"
        df.to_parquet(path, index=False)
        size_kb = path.stat().st_size / 1024
        logger.info(f"  Guardat: {path} ({size_kb:.1f} KB, {len(df)} files)")


def run_pipeline(
    input_file: str = DEFAULT_INPUT,
    output_file: str = DEFAULT_OUTPUT,
) -> None:
    """Executa el pipeline ETL complet."""
    logger.info("=" * 50)
    logger.info("INICIANT PIPELINE ETL - Student Placement")
    logger.info("=" * 50)

    logger.info("\n[Pas 1/4] Carregant dades...")
    df = load_csv(input_file)

    logger.info("\n[Pas 2/4] Normalitzant i codificant columnes...")
    df = normalize_columns(df)

    logger.info("\n[Pas 3/4] Validant...")
    is_valid = validate_basic(df)
    if not is_valid:
        logger.error("Validació fallida. Aturant pipeline.")
        sys.exit(1)

    logger.info("\n[Pas 4/4] Creant splits 60/20/20...")
    train_df, val_df, prod_df = create_splits(df)
    save_splits(train_df, val_df, prod_df)

    logger.info("=" * 50)
    logger.info("PIPELINE COMPLETAT")
    logger.info("=" * 50)


if __name__ == "__main__":
    setup_logging(log_file="logs/pipeline.log")
    run_pipeline()
