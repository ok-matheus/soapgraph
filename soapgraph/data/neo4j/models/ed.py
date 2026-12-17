from neomodel import (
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


class EdStays(StructuredNode):
    subject_id = Relationship(".general.Patients", "HAS_STAY")
    hadm_id = Relationship(".hosp.Admissions", "HAS_STAY")
    stay_id = UniqueIdProperty()
    intime = DateTimeNeo4jFormatProperty()
    outtime = DateTimeNeo4jFormatProperty()
    arrival_transport = StringProperty(index=True)
    disposition = StringProperty(index=True)
    gender = StringProperty(index=True)
    race = StringProperty(index=True)

    @staticmethod
    def pre_process_data(chunk, **kwargs):
        return basic_chunk_process(
            chunk=chunk,
            datetime_types=kwargs.get("datetime_types", []),
            valid_columns=kwargs.get("valid_columns", []),
        )


class Triage(StructuredNode):
    subject_id = Relationship(EdStays, "HAS_TRIAGE_RECORD")
    stay_id = Relationship(EdStays, "TRIAGE_FOR_STAY")
    chiefcomplaint = StringProperty()
    triage_id = UniqueIdProperty()
    pain = StringProperty()
    acuity = FloatProperty()
    heartrate = FloatProperty()
    sbp = FloatProperty()
    dbp = FloatProperty()
    o2sat = FloatProperty()
    resprate = FloatProperty()
    temperature = FloatProperty()

    @staticmethod
    def pre_process_data(chunk, **kwargs):
        return basic_chunk_process(
            chunk=chunk,
            datetime_types=kwargs.get("datetime_types", []),
            valid_columns=kwargs.get("valid_columns", []),
            id_column_name="triage_id",
            id_columns=["stay_id", "subject_id"],
        )


class MedRecon(StructuredNode):
    stay_id = Relationship(EdStays, "MEDICATION_RECONCILIATION_FOR_STAY")
    name = StringProperty(index=True)
    gsn = StringProperty()
    etcdescription = StringProperty()
    ndc = StringProperty(index=True)
    medrecon_id = UniqueIdProperty()

    @staticmethod
    def pre_process_data(chunk, **kwargs):
        return basic_chunk_process(
            chunk=chunk,
            valid_columns=kwargs.get("valid_columns", []),
            id_columns=["stay_id", "gsn"],
            id_column_name="medrecon_id",
        )


class Pyxis(StructuredNode):
    stay_id = Relationship(EdStays, "HAS_PYXIS_RECORD")
    charttime = DateTimeNeo4jFormatProperty()
    gsn = StringProperty(index=True)
    gsn_rn = IntegerProperty()
    name = StringProperty()
    pyxis_id = UniqueIdProperty()

    @staticmethod
    def pre_process_data(chunk, **kwargs):
        return basic_chunk_process(
            valid_columns=kwargs.get("valid_columns", []),
            chunk=chunk,
            datetime_types=kwargs.get("datetime_types", []),
            id_column_name="pyxis_id",
            id_columns=["stay_id", "gsn", "gsn_rn"],
        )
