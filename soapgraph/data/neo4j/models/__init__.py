from soapgraph.config import Config
from soapgraph.data.neo4j.models.ed import EdStays, MedRecon, Pyxis, Triage
from soapgraph.data.neo4j.models.general import Patients
from soapgraph.data.neo4j.models.hosp import (
    Admissions,
    Diagnoses,
    Emar,
    LabEvents,
    MicrobiologyEvents,
    Prescriptions,
    Procedures,
    Services,
    Transfers,
)
from soapgraph.data.neo4j.models.icu import (
    ICUStays,
    IngredientEvents,
    InputEvents,
    OutputEvents,
    ProcedureEvents,
)

CLASS_MAPPING = {
    "hosp/patients": Patients,
    "hosp/admissions": Admissions,
    "hosp/diagnoses_icd": Diagnoses,
    "hosp/emar": Emar,
    "hosp/labevents": LabEvents,
    "hosp/microbiologyevents": MicrobiologyEvents,
    "hosp/prescriptions": Prescriptions,
    "hosp/procedures_icd": Procedures,
    "hosp/services": Services,
    "hosp/transfers": Transfers,
    "icu/icustays": ICUStays,
    "icu/procedureevents": ProcedureEvents,
    "icu/outputevents": OutputEvents,
    "icu/inputevents": InputEvents,
    "icu/ingredientevents": IngredientEvents,
    "ed/edstays": EdStays,
    "ed/medrecon": MedRecon,
    "ed/pyxis": Pyxis,
    "ed/triage": Triage,
}

PANDAS_DTYPE_TO_NEOMODEL = {
    "IntegerProperty": "int64",
    "FloatProperty": "float64",
    "StringProperty": "string",
    "BooleanProperty": "bool",
    "DateTimeProperty": "datetime64[s]",
    "DateProperty": "datetime64[s]",
    "DateTimeNeo4jFormatProperty": "datetime64[s]",
    "RelationshipTo": "string",
    "RelationshipFrom": "string",
    "Relationship": "string",
    "UniqueIdProperty": "string",
}
