# pylint: disable=R0801

import os

from neomodel import (
    BooleanProperty,
    DateTimeNeo4jFormatProperty,
    FloatProperty,
    IntegerProperty,
    Relationship,
    StringProperty,
    StructuredNode,
    UniqueIdProperty,
)

from soapgraph.data.data_process import (
    basic_chunk_process,
)
from soapgraph.data.neo4j.models import Patients


class Admissions(StructuredNode):
    subject_id = Relationship(Patients, "ADMITTED")
    hadm_id = UniqueIdProperty()

    admittime = DateTimeNeo4jFormatProperty()
    dischtime = DateTimeNeo4jFormatProperty()

    admission_type = StringProperty(index=True)
    admission_location = StringProperty(index=True)
    discharge_location = StringProperty(index=True)
    insurance = StringProperty(index=True)
    language = StringProperty(index=True)
    marital_status = StringProperty(index=True)
    race = StringProperty(index=True)
    hospital_expire_flag = BooleanProperty()


class Diagnoses(StructuredNode):
    hadm_id = Relationship(Admissions, "STAY_DIAGNOSIS")
    diagnoses_id = UniqueIdProperty()
    icd_code = StringProperty(index=True)
    icd_version = IntegerProperty(index=True)

    seq_num = StringProperty(index=True)

    long_title = StringProperty()  # Coming from dimension table d_icd_diagnoses

    @staticmethod
    def pre_process_data(chunk, original_file_path, **kwargs):
        return basic_chunk_process(
            chunk=chunk,
            datetime_types=kwargs.get("datetime_types", []),
            valid_columns=kwargs.get("valid_columns", []),
            file_paths=[
                os.path.join(original_file_path, "hosp", "d_icd_diagnoses.csv"),
                os.path.join(original_file_path, "hosp", "d_icd_diagnoses.csv.gz"),
            ],
            merging_keys=["icd_code", "icd_version"],
            merge_strategy="left",
            id_column_name="diagnoses_id",
            id_columns=["hadm_id", "seq_num", "icd_code", "icd_version"],
        )


class Emar(StructuredNode):
    hadm_id = Relationship(Admissions, "NURSING_ADMINISTERED_WITH")
    emar_id = UniqueIdProperty()
    medication = StringProperty(index=True)
    event_txt = StringProperty(index=True)
    medication = StringProperty(index=True)
    dose_given = StringProperty()
    dose_given_unit = StringProperty()
    route = StringProperty(index=True)
    storetime = DateTimeNeo4jFormatProperty()

    @staticmethod
    def pre_process_data(chunk, original_file_path, **kwargs):
        return basic_chunk_process(
            chunk=chunk,
            valid_columns=kwargs.get("valid_columns", []),
            datetime_types=kwargs.get("datetime_types", []),
            file_paths=[
                os.path.join(original_file_path, "hosp", "emar_detail.csv"),
                os.path.join(original_file_path, "hosp", "emar_detail.csv.gz"),
            ],
            merging_keys=["emar_id"],
            merge_strategy="left",
        )


class LabEvents(StructuredNode):
    hadm_id = Relationship(Admissions, "HAS_LAB_EXAM_RESULTS")

    labevent_id = UniqueIdProperty()
    itemid = StringProperty(index=True)

    storetime = DateTimeNeo4jFormatProperty()

    value = StringProperty()
    valueuom = StringProperty()

    ref_range_lower = FloatProperty()
    ref_range_upper = FloatProperty()

    priority = StringProperty(index=True)
    comments = StringProperty()
    label = StringProperty(index=True)
    fluid = StringProperty(index=True)
    category = StringProperty(index=True)

    @staticmethod
    def pre_process_data(chunk, original_file_path, **kwargs):
        return basic_chunk_process(
            chunk=chunk,
            datetime_types=kwargs.get("datetime_types", []),
            valid_columns=kwargs.get("valid_columns", []),
            file_paths=[
                os.path.join(original_file_path, "hosp", "d_labitems.csv"),
                os.path.join(original_file_path, "hosp", "d_labitems.csv.gz"),
            ],
            merging_keys=["itemid"],
            merge_strategy="left",
        )


class MicrobiologyEvents(StructuredNode):
    hadm_id = Relationship(Admissions, "HAS_MICROBIOLOGY_EXAM_RECORD")
    microevent_id = UniqueIdProperty()
    charttime = DateTimeNeo4jFormatProperty()

    spec_type_desc = StringProperty(index=True)
    spec_itemid = StringProperty(index=True)
    test_itemid = StringProperty(index=True)
    test_name = StringProperty(index=True)
    org_name = StringProperty(index=True)
    ab_name = StringProperty(index=True)
    dilution_text = StringProperty(index=True)
    dilution_comparison = StringProperty(index=True)
    dilution_value = FloatProperty()
    comments = StringProperty()

    interpretation = StringProperty(index=True)
    comments = StringProperty()


class Prescriptions(StructuredNode):
    prescription_id = UniqueIdProperty()
    hadm_id = Relationship(Admissions, "PRESCRIBED_WITH")
    starttime = DateTimeNeo4jFormatProperty()
    stoptime = DateTimeNeo4jFormatProperty()

    drug_type = StringProperty(index=True)
    drug = StringProperty(index=True)
    formulary_drug_cd = StringProperty(index=True)

    prod_strength = StringProperty(index=True)
    dose_val_rx = StringProperty()

    dose_unit_rx = StringProperty(index=True)
    doses_per_24_hrs = FloatProperty()
    form_val_disp = StringProperty()
    form_unit_disp = StringProperty(index=True)
    route = StringProperty(index=True)

    @staticmethod
    def pre_process_data(chunk, **kwargs):
        return basic_chunk_process(
            chunk=chunk,
            datetime_types=kwargs.get("datetime_types", []),
            valid_columns=kwargs.get("valid_columns", []),
            id_column_name="prescription_id",
            id_columns=["hadm_id"],
        )


class Procedures(StructuredNode):
    procedure_id = UniqueIdProperty()
    hadm_id = Relationship(Admissions, "UNDERWENT_PROCEDURE")

    chartdate = DateTimeNeo4jFormatProperty()
    seq_num = IntegerProperty()

    icd_code = StringProperty(index=True)
    icd_version = IntegerProperty(index=True)
    long_title = StringProperty()  # Coming from dimension table d_icd_procedures

    @staticmethod
    def pre_process_data(chunk, original_file_path, **kwargs):
        return basic_chunk_process(
            chunk=chunk,
            datetime_types=kwargs.get("datetime_types", []),
            valid_columns=kwargs.get("valid_columns", []),
            file_paths=[
                os.path.join(original_file_path, "hosp", "d_icd_procedures.csv"),
                os.path.join(original_file_path, "hosp", "d_icd_procedures.csv.gz"),
            ],
            merging_keys=["icd_code", "icd_version"],
            merge_strategy="left",
            id_column_name="procedure_id",
            id_columns=["hadm_id", "seq_num", "icd_code", "icd_version"],
        )


class Services(StructuredNode):
    hadm_id = Relationship(Admissions, "SERVICE_TRANSFERRED_TO")
    service_id = UniqueIdProperty()
    transfertime = DateTimeNeo4jFormatProperty()

    prev_service = StringProperty(index=True)
    curr_service = StringProperty(index=True)

    @staticmethod
    def pre_process_data(chunk, **kwargs):
        return basic_chunk_process(
            chunk=chunk,
            datetime_types=kwargs.get("datetime_types", []),
            valid_columns=kwargs.get("valid_columns", []),
            id_columns=["hadm_id", "transfertime"],
            id_column_name="service_id",
        )


class Transfers(StructuredNode):
    hadm_id = Relationship(Admissions, "HAS_TRANSFER_RECORD")

    transfer_id = UniqueIdProperty()
    eventtype = StringProperty(index=True)
    careunit = StringProperty(index=True)

    intime = DateTimeNeo4jFormatProperty()
    outtime = DateTimeNeo4jFormatProperty()
