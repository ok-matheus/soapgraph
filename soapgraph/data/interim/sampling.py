# pylint: skip-file
from collections import defaultdict
import copy
import glob
import math
import os
from pathlib import Path

from loguru import logger
from neomodel import UniqueIdProperty
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import numpy as np
import pandas as pd
from scipy.stats import norm

from soapgraph.config import Config
from soapgraph.data.neo4j.models import CLASS_MAPPING

nltk.download("stopwords")
nltk.download("punkt_tab")


def calculate_sample_size(confidence_level=0.95, margin_of_error=0.05, estimated_proportion=0.5):

    z_score = norm.ppf(1 - (1 - confidence_level) / 2)
    n = (z_score**2 * estimated_proportion * (1 - estimated_proportion)) / (margin_of_error**2)
    return math.ceil(n)


def grouped_data_sampling(df: pd.DataFrame, cols: list, total_desired_rows: int) -> pd.DataFrame:
    dataset_size = len(df)
    if dataset_size == 0 or total_desired_rows <= 0:
        return pd.DataFrame(columns=df.columns)

    target = min(total_desired_rows, dataset_size)

    grouped = df.groupby(cols, observed=True)
    group_stats = (
        grouped.size().reset_index(name="group_size").sort_values("group_size", ascending=False).reset_index(drop=True)
    )

    num_groups = len(group_stats)
    if num_groups == 0:
        return pd.DataFrame(columns=df.columns)

    group_stats["proportion"] = group_stats["group_size"] / dataset_size

    fairness_alpha = 0.65
    uniform_share = 1.0 / num_groups

    group_stats["fair_mix"] = (fairness_alpha * group_stats["proportion"]) + ((1 - fairness_alpha) * uniform_share)
    group_stats["fair_mix"] = group_stats["fair_mix"] / group_stats["fair_mix"].sum()

    exact_allocations = group_stats["fair_mix"] * target
    group_stats["allocation"] = np.floor(exact_allocations).astype(int)

    shortfall = target - group_stats["allocation"].sum()
    if shortfall > 0:
        remainders = exact_allocations - group_stats["allocation"]
        order = np.argsort(-remainders.values)
        for idx in order:
            if shortfall == 0:
                break
            if group_stats.loc[idx, "allocation"] < group_stats.loc[idx, "group_size"]:
                group_stats.loc[idx, "allocation"] += 1
                shortfall -= 1

    min_quota = max(1, int(np.floor(target * 0.01)))
    group_stats.loc[group_stats["group_size"] > 0, "allocation"] = group_stats.loc[
        group_stats["group_size"] > 0, "allocation"
    ].clip(lower=min_quota)

    smoothing_cap = np.round(np.sqrt(group_stats["group_size"] / dataset_size) * target)
    smoothing_cap = np.maximum(smoothing_cap, min_quota)
    group_stats["allocation"] = np.minimum(group_stats["allocation"], smoothing_cap)

    group_stats["allocation"] = group_stats[["allocation", "group_size"]].min(axis=1)

    leftover = target - group_stats["allocation"].sum()
    if leftover > 0:
        remainders = exact_allocations - group_stats["allocation"]
        index_order = list(np.argsort(-remainders.values))
        for idx in index_order:
            if leftover == 0:
                break
            if group_stats.loc[idx, "allocation"] < group_stats.loc[idx, "group_size"]:
                group_stats.loc[idx, "allocation"] += 1
                leftover -= 1

    sampled_frames = []
    random_state = int(Config.seed)
    for row in group_stats.itertuples(index=False):
        if row.allocation <= 0:
            continue
        group_key = tuple(getattr(row, col) for col in cols)
        group_df = grouped.get_group(group_key)
        take = min(row.allocation, len(group_df))
        if take > 0:
            sampled_frames.append(group_df.sample(n=int(take), random_state=random_state))

    if not sampled_frames:
        return pd.DataFrame(columns=df.columns)

    result = pd.concat(sampled_frames, ignore_index=True)

    for col in cols:
        missing_values = set(df[col].dropna().unique()) - set(result[col].dropna().unique())
        for value in missing_values:
            candidates = df[df[col] == value]
            if candidates.empty:
                continue
            extra_row = candidates.sample(n=1, random_state=random_state)
            result = pd.concat([result, extra_row], ignore_index=True)

    if len(result) > target:
        result = result.sample(n=target, random_state=random_state)

    result = result.drop_duplicates(subset=df.columns.tolist())
    if len(result) > target:
        result = result.sample(n=target, random_state=random_state)

    return result.reset_index(drop=True)


def get_icd_code_chapter(icd_code: str, icd_code_version: str):
    """
    Given an ICD code and its version, return the corresponding ICD code chapter.

    Args:
        icd_code (str): The ICD code to look up.
        icd_code_version (str): The version of the ICD code ('9' or '10').
    Returns:
        str: The ICD code chapter name, or 'Unknown Chapter' if not found.
    """
    chapters = {
        "9": {
            "001-139": "Infectious \\& Parasitic",
            "140-239": "Neoplasms",
            "240-279": "Endocrine \\& Metabolic",
            "280-289": "Blood Disorders",
            "290-319": "Mental \\& Behavioral",
            "320-389": "Nervous System",
            "390-459": "Circulatory",
            "460-519": "Respiratory",
            "520-579": "Digestive",
            "580-629": "Genitourinary",
            "630-679": "Pregnancy \\& Childbirth",
            "680-709": "Skin \\& Subcutaneous",
            "710-739": "Musculoskeletal",
            "740-759": "Congenital Anomalies",
            "760-779": "Perinatal Conditions",
            "780-799": "Symptoms \\& Signs",
            "800-999": "Injury \\& Poisoning",
            "V01-V91": "Health Status Factors",
            "E00-E99": "External Causes",
        },
        "10": {
            "A00-B99": "Infectious \\& Parasitic",
            "C00-D49": "Neoplasms",
            "D50-D89": "Blood Disorders",
            "E00-E89": "Endocrine \\& Metabolic",
            "F01-F99": "Mental \\& Behavioral",
            "G00-G99": "Nervous System",
            "H00-H59": "Eye Disorders",
            "H60-H95": "Ear Disorders",
            "I00-I99": "Circulatory",
            "J00-J99": "Respiratory",
            "K00-K95": "Digestive",
            "L00-L99": "Skin \\& Subcutaneous",
            "M00-M99": "Musculoskeletal",
            "N00-N99": "Genitourinary",
            "O00-O9A": "Pregnancy \\& Childbirth",
            "P00-P96": "Perinatal Conditions",
            "Q00-Q99": "Congenital Anomalies",
            "R00-R99": "Symptoms \\& Signs",
            "S00-T88": "Injury \\& Poisoning",
            "U00-U49": "Provisional",
            "U82-U85": "Drug Resistance",
            "V00-Y99": "External Causes",
            "Z00-Z99": "Health Status Factors",
        },
    }
    if not icd_code:
        return "Unknown Chapter"

    icd_code = str(icd_code).strip().upper().replace(".", "")
    icd_code_version = str(icd_code_version).strip()
    if icd_code.isdigit():
        code_num = int(icd_code[:4] if len(icd_code) >= 4 else icd_code[:3])
        icd_code = str(code_num).zfill(3)  # Pad to 3 digits for comparison
    code_prefix = icd_code[:3]

    for code_range, chapter in chapters[icd_code_version].items():
        if "-" in code_range:
            start, end = code_range.split("-")
            if start <= code_prefix <= end:
                return chapter

    return "Unknown Chapter"


def generate_mimic_modules(raw_data_path=Config.raw_data_dir):
    mimic_folder = raw_data_path / Config.mimic_subfolder
    mimic_modules = defaultdict(dict)
    for module_path in glob.glob(str(mimic_folder) + "/*"):
        if os.path.isdir(module_path):
            module = os.path.split(module_path)
            mimic_module = module[-1]
            for data_path in glob.glob(module_path + "/*.csv*", recursive=True):
                dataset = Path(data_path).stem.partition(".")[0]
                if not mimic_modules[mimic_module].get(dataset):
                    mimic_modules[mimic_module][dataset] = data_path
                if not os.path.exists(Config.interim_data_dir / mimic_module):
                    os.makedirs(Config.interim_data_dir / mimic_module, exist_ok=True)
    return mimic_folder, mimic_modules


def generate_merged_relationship(model_key, loaded_dfs, data_file, export_path=Config.interim_data_dir, logger=logger):
    # It's gonna be a little expensive to traverse from the relaitonship back to the class mapping
    # but right now I can't think of a better way of doing this and there's a low number of classes
    # TODO: Improve this to a more efficient mechanism
    logger.info(f"------ Starting {model_key} Processing --------")
    store_path = export_path / (model_key + ".csv")
    model = CLASS_MAPPING[model_key]
    model_relationships = vars(model).get("__all_relationships__", [])
    model_unique_keys = [prop for prop, typ_ in vars(model).items() if typ_.__class__ == UniqueIdProperty]
    related_nodes_constraints_dfs = []
    needed_cols = copy.deepcopy(model_unique_keys)
    logger.info(f"Unique keys from model: {needed_cols}")
    for relationship in model_relationships:
        source_node_property, relationship_class = relationship
        other_node = relationship_class._raw_class  # pylint: disable=protected-access
        if not isinstance(other_node, str):
            other_node = f"{other_node.__module__}.{other_node.__name__}"
        for related_module, related_class in CLASS_MAPPING.items():
            related_node_path = f"{related_class.__module__}.{related_class.__name__}"
            if related_node_path.endswith(other_node) and os.path.exists(export_path / (str(related_module) + ".csv")):
                needed_cols.append(source_node_property)
                if related_module in loaded_dfs:
                    related_nodes_constraints_dfs.append(loaded_dfs[related_module])
                    continue
                related_df = pd.read_csv(export_path / (related_module + ".csv"), dtype=str)
                related_nodes_constraints_dfs.append(related_df)
                loaded_dfs[related_module] = related_df.copy()
            elif related_node_path.endswith(other_node):
                return False

    iter_csv = pd.read_csv(data_file, low_memory=False, dtype=str, iterator=True, chunksize=Config.chunk_size)
    first_chunk = True
    total_dataset_size = 0
    final_dataset_size = 0
    for chunk in iter_csv:
        total_dataset_size += len(chunk)
        processed_chunk = chunk
        for related_df in related_nodes_constraints_dfs:
            processed_chunk = processed_chunk.merge(related_df, how="inner")
        processed_chunk = processed_chunk.drop_duplicates().dropna(how="all")
        final_dataset_size += len(processed_chunk)
        if first_chunk:
            processed_chunk.to_csv(store_path, index=False, header=True)
            first_chunk = False
        else:
            processed_chunk.to_csv(store_path, mode="a", index=False, header=False)
    logger.info(f"Final dataset size: {final_dataset_size}")
    logger.info(f"Original dataset size: {total_dataset_size}")
    logger.success(f"----- Finished {model_key} Processing ------")
    return True


def get_merged_dataset(mimic_modules, sampling_columns):
    note_discharge = mimic_modules["note"]["discharge"]
    hosp_patients = mimic_modules["hosp"]["patients"]
    hosp_admissions = mimic_modules["hosp"]["admissions"]
    hosp_diagnoses = mimic_modules["hosp"]["diagnoses_icd"]
    df_note_discharge = (
        pd.read_csv(
            note_discharge,
            usecols=["subject_id", "hadm_id", "text"],
            dtype={"subject_id": str, "hadm_id": str},
            compression="gzip" if note_discharge.endswith(".gz") else "infer",
            encoding="utf-8",
        )
        .dropna(how="all")
        .drop_duplicates()
    )
    df_hosp_patients = (
        pd.read_csv(
            hosp_patients,
            usecols=["subject_id", "gender", "anchor_age"],
            dtype={"subject_id": str, "gender": str},
            compression="gzip" if hosp_patients.endswith(".gz") else "infer",
            encoding="utf-8",
        )
        .dropna(how="all")
        .drop_duplicates()
    )
    df_hosp_admissions = (
        pd.read_csv(
            hosp_admissions,
            usecols=["subject_id", "race", "hadm_id"],
            dtype={"subject_id": str, "race": str, "age": int, "hadm_id": str},
            compression="gzip" if hosp_admissions.endswith(".gz") else "infer",
            encoding="utf-8",
        )
        .dropna(how="all")
        .drop_duplicates()
    )
    diagnoses_df = (
        pd.read_csv(
            hosp_diagnoses,
            dtype={"hadm_id": str, "subject_id": str},
            compression="gzip" if hosp_admissions.endswith(".gz") else "infer",
            encoding="utf-8",
        )
        .dropna(how="all")
        .drop_duplicates()
    )
    df_merged = (
        df_note_discharge.merge(df_hosp_admissions, on=["subject_id", "hadm_id"], how="inner")
        .merge(df_hosp_patients, on=["subject_id"], how="inner")
        .merge(diagnoses_df, how="inner", on=["subject_id", "hadm_id"])
        .drop_duplicates()
    )
    df_merged["icd_code_chapter"] = df_merged.apply(
        lambda x: get_icd_code_chapter(x["icd_code"], str(x["icd_version"])), axis=1
    )

    df_merged["race"] = df_merged["race"].apply(lambda x: x.split("-")[0].strip().split("/")[0])
    df_merged["race"] = df_merged["race"].apply(lambda x: "HISPANIC" if x.startswith("HISPANIC") else x)
    df_merged["race"] = df_merged["race"].apply(
        lambda x: "UNKNOWN" if x in ["OTHER", "UNKNOWN", "PATIENT DECLINED TO ANSWER", "UNABLE TO OBTAIN"] else x
    )
    df_merged["race"] = df_merged["race"].apply(lambda x: x.capitalize())
    bins = [18, 24, 59, np.inf]
    labels = ["Adolescence", "Adulthood", "Senior"]
    df_merged["age_category"] = pd.cut(
        df_merged["anchor_age"], bins=bins, labels=labels, right=True, include_lowest=True
    )
    df_merged = df_merged[sampling_columns + ["subject_id", "hadm_id"]]
    df_merged = (
        df_merged.groupby(df_merged.columns.tolist(), observed=True)
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .drop_duplicates(
            subset=[sample_column for sample_column in sampling_columns if sample_column != "icd_code_chapter"]
            + ["subject_id", "hadm_id"],
            keep="first",
        )
        .drop(columns=["count"])
    )
    return df_merged


def generate_dataset_samples(mimic_modules, n_samples=None):
    n_samples = int(n_samples or calculate_sample_size() * 1.5)
    sampling_columns = ["race", "gender", "age_category", "icd_code_chapter"]
    df_merged = get_merged_dataset(mimic_modules, sampling_columns)
    sampling_total = 15 * n_samples * len(sampling_columns)
    df_note_discharge = (
        pd.read_csv(
            mimic_modules["note"]["discharge"],
            usecols=["subject_id", "hadm_id", "text"],
            dtype={"subject_id": str, "hadm_id": str},
            compression="gzip" if mimic_modules["note"]["discharge"].endswith(".gz") else "infer",
            encoding="utf-8",
        )
        .dropna(how="all")
        .drop_duplicates()
    )
    result = grouped_data_sampling(df_merged, sampling_columns, int(sampling_total)).drop_duplicates()
    # Resample but now based on also the word count
    stop_words = set(stopwords.words("english"))
    filtered_df = df_merged.merge(result[["hadm_id"]], how="inner", on=["hadm_id"])
    filtered_df = filtered_df.merge(df_note_discharge[["hadm_id", "text"]], how="left", on=["hadm_id"])
    filtered_df["word_count"] = filtered_df["text"].apply(
        lambda x: len([w for w in word_tokenize((x or "").lower()) if w.isalnum() and w not in stop_words])
    )
    df_icu_stays = (
        pd.read_csv(
            mimic_modules["icu"]["icustays"],
            usecols=["subject_id", "hadm_id", "stay_id"],
            dtype={"subject_id": str, "hadm_id": str},
            compression="gzip" if mimic_modules["icu"]["icustays"].endswith(".gz") else "infer",
            encoding="utf-8",
        )
        .dropna(how="all")
        .drop_duplicates()
    )
    df_ed_stays = (
        pd.read_csv(
            mimic_modules["ed"]["edstays"],
            usecols=["subject_id", "hadm_id", "stay_id"],
            dtype={"subject_id": str, "hadm_id": str, "stay_id": str},
            compression="gzip" if mimic_modules["ed"]["edstays"].endswith(".gz") else "infer",
            encoding="utf-8",
        )
        .dropna(how="all")
        .drop_duplicates()
    )
    bins = [0, 500, 700, 1500, np.inf]
    labels = [
        "0-500",
        "501-700",
        "701-1500",
        "2200+",
    ]  # Bin the number of words in discharge notes so we can sample accordingly
    filtered_df["has_icu_stay"] = filtered_df["hadm_id"].isin(df_icu_stays["hadm_id"]).astype(bool)
    filtered_df["has_ed_stay"] = filtered_df["hadm_id"].isin(df_ed_stays["hadm_id"]).astype(bool)
    filtered_df["word_count"] = pd.cut(
        filtered_df["word_count"], bins=bins, labels=labels, right=True, include_lowest=True
    )
    sampling_columns = sampling_columns + ["word_count", "has_icu_stay", "has_ed_stay"]
    result = grouped_data_sampling(filtered_df, sampling_columns, int(1.5 * n_samples)).drop_duplicates()
    return df_merged, result


def generate_samples(mimic_modules, interim_data_location=Config.interim_data_dir, n_samples=None):
    df_merged, result = generate_dataset_samples(mimic_modules=mimic_modules, n_samples=n_samples)
    df_hosp_admissions = (
        pd.read_csv(
            mimic_modules["hosp"]["admissions"],
            dtype={"subject_id": str, "hadm_id": str},
            compression="gzip" if mimic_modules["hosp"]["admissions"].endswith(".gz") else "infer",
            encoding="utf-8",
        )
        .dropna(how="all")
        .drop_duplicates()
    )

    df_hosp_admissions.merge(result[["subject_id"]].drop_duplicates(), how="inner", on=["subject_id"]).to_csv(
        interim_data_location / "hosp" / "admissions.csv", index=False, header=True
    )
    result[["subject_id"]].drop_duplicates().to_csv(
        interim_data_location / "hosp" / "patients.csv", index=False, header=True
    )
    all_discharge_notes = pd.read_csv(
        mimic_modules["note"]["discharge"],
        dtype={"subject_id": str, "text": str, "hadm_id": str},
        compression="gzip" if mimic_modules["note"]["discharge"].endswith(".gz") else "infer",
        encoding="utf-8",
    ).dropna(how="all")

    selected_admissions_discharge_notes = all_discharge_notes.merge(result[["hadm_id"]], how="inner", on=["hadm_id"])
    selected_admissions_discharge_notes[["hadm_id"]].drop_duplicates().dropna().to_csv(
        interim_data_location / "test_admissions.csv", index=False, header=True
    )
    selected_admissions_discharge_notes.to_csv(
        interim_data_location / "note" / "discharge.csv", index=False, header=True
    )

    all_icu_stays = pd.read_csv(
        mimic_modules["icu"]["icustays"],
        dtype={"subject_id": str, "text": str, "hadm_id": str},
        compression="gzip" if mimic_modules["icu"]["icustays"].endswith(".gz") else "infer",
        encoding="utf-8",
    ).dropna(how="all")
    selected_icu_stays = all_icu_stays.merge(
        result[["subject_id"]].drop_duplicates(), how="inner", on=["subject_id"]
    ).drop_duplicates()
    selected_icu_stays.to_csv(interim_data_location / "icu" / "icustays.csv", index=False, header=True)


def generate_interim_dataset(
    interim_data_location=Config.interim_data_dir,
    raw_input_location=Config.raw_data_dir,
    logger=logger,
    regenerate_samples_flag=True,
):
    # Now getting all admissions from the selected patients
    mimic_folder, mimic_modules = generate_mimic_modules(raw_data_path=raw_input_location)
    if regenerate_samples_flag:
        sample_size = calculate_sample_size()
        generate_samples(mimic_modules, interim_data_location=interim_data_location, n_samples=sample_size)
    not_found_uniqueness = set()
    loaded_dfs = {}
    max_loops = 5
    first_loop = True
    while True:
        if first_loop:
            for module in mimic_modules:
                for dataset, data_file in mimic_modules[module].items():
                    model_key = f"{module}/{dataset}"
                    if model_key in CLASS_MAPPING and model_key not in [
                        "hosp/admissions",
                        "hosp/patients",
                        "note/discharge",
                        "icu/icustays",
                    ]:
                        found = generate_merged_relationship(model_key, loaded_dfs, data_file, logger=logger)
                        # Now copy over also the dimension tables
                        if not found:
                            not_found_uniqueness.add(model_key)
                        else:
                            if model_key in not_found_uniqueness:
                                not_found_uniqueness.remove(model_key)
            first_loop = False
        if len(not_found_uniqueness) != 0:
            logger.warning(
                f"Some models could not be generated due to missing related nodes: {not_found_uniqueness}. Retrying..."
            )
            to_drop = []
            for model_key in not_found_uniqueness:
                found = generate_merged_relationship(
                    model_key,
                    loaded_dfs,
                    mimic_modules[model_key.split("/")[0]][model_key.split("/")[1]],
                    logger=logger,
                )
                if found:
                    to_drop.append(model_key)
            for model_key in to_drop:
                not_found_uniqueness.remove(model_key)
        max_loops -= 1
        if not not_found_uniqueness or max_loops <= 0:
            if max_loops <= 0 and len(not_found_uniqueness) > 0:
                logger.error(f"Some models could not be generated due to missing related nodes: {not_found_uniqueness}")
            break
    for dimension_file in glob.glob(str(mimic_folder / "*/d_*.csv*")) + glob.glob(
        str(mimic_folder / "*/emar_detail.csv*")
    ):
        dimension_module = os.path.split(os.path.split(dimension_file)[0])[-1]
        dimension_dataset = Path(dimension_file).stem.partition(".")[0]
        store_path = interim_data_location / dimension_module / (dimension_dataset + ".csv")
        if not os.path.exists(store_path):
            os.makedirs(os.path.split(store_path)[0], exist_ok=True)
            pd.read_csv(
                dimension_file,
                dtype=str,
                compression="gzip" if dimension_file.endswith(".gz") else "infer",
                encoding="utf-8",
            ).to_csv(store_path, index=False, header=True)


if __name__ == "__main__":
    generate_interim_dataset()
