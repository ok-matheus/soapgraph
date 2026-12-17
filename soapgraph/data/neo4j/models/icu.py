# pylint: disable=R0801

import os

from neomodel import (
    DateTimeNeo4jFormatProperty,
    FloatProperty,
    Relationship,
    StringProperty,
    StructuredNode,
    UniqueIdProperty,
)

from soapgraph.data.data_process import (
    basic_chunk_process,
)
from soapgraph.data.neo4j.models import Admissions


class ICUStays(StructuredNode):
    hadm_id = Relationship(Admissions, "HAS_ICU_STAY")
    stay_id = UniqueIdProperty()
    los = FloatProperty()
    first_careunit = StringProperty(index=True)
    last_careunit = StringProperty(index=True)
    intime = DateTimeNeo4jFormatProperty()
    outtime = DateTimeNeo4jFormatProperty()


class ProcedureEvents(StructuredNode):
    stay_id = Relationship(ICUStays, "UNDERWENT_ICU_PROCEDURE")
    orderid = StringProperty(index=True)
    starttime = DateTimeNeo4jFormatProperty()
    endtime = DateTimeNeo4jFormatProperty()
    label = StringProperty(index=True)
    category = StringProperty(index=True)
    itemid = StringProperty(index=True)
    value = FloatProperty()
    valueuom = StringProperty()
    location = StringProperty()
    locationcategory = StringProperty()
    unitname = StringProperty()
    lownormalvalue = FloatProperty()
    highnormalvalue = FloatProperty()
    procedureevents_id = UniqueIdProperty()

    @staticmethod
    def pre_process_data(chunk, original_file_path, **kwargs):
        return basic_chunk_process(
            chunk=chunk,
            datetime_types=kwargs.get("datetime_types", []),
            valid_columns=kwargs.get("valid_columns", []),
            file_paths=[
                os.path.join(original_file_path, "icu", "d_items.csv"),
                os.path.join(original_file_path, "icu", "d_items.csv.gz"),
            ],
            merging_keys=["itemid"],
            merge_strategy="left",
            id_column_name="procedureevents_id",
            id_columns=["stay_id", "itemid", "orderid"],
        )


class OutputEvents(StructuredNode):
    stay_id = Relationship(ICUStays, "HAS_OUTPUT_EVENTS")
    charttime = DateTimeNeo4jFormatProperty()
    storetime = DateTimeNeo4jFormatProperty()
    label = StringProperty(index=True)
    value = FloatProperty()
    itemid = StringProperty()
    valueuom = StringProperty()
    category = StringProperty(index=True)
    outputevents_id = UniqueIdProperty()

    @staticmethod
    def pre_process_data(chunk, original_file_path, **kwargs):
        return basic_chunk_process(
            chunk=chunk,
            datetime_types=kwargs.get("datetime_types", []),
            valid_columns=kwargs.get("valid_columns", []),
            file_paths=[
                os.path.join(original_file_path, "icu", "d_items.csv"),
                os.path.join(original_file_path, "icu", "d_items.csv.gz"),
            ],
            merging_keys=["itemid"],
            merge_strategy="left",
            id_column_name="outputevents_id",
            id_columns=["stay_id", "itemid", "charttime"],
        )


class InputEvents(StructuredNode):
    stay_id = Relationship(ICUStays, "HAS_INPUT_EVENTS")
    starttime = DateTimeNeo4jFormatProperty()
    endtime = DateTimeNeo4jFormatProperty()
    itemid = StringProperty(index=True)
    label = StringProperty()
    amount = FloatProperty()
    amountuom = StringProperty()
    rate = FloatProperty()
    rateuom = StringProperty()
    orderid = StringProperty()
    linkorderid = StringProperty()
    ordercategoryname = StringProperty()
    ordercomponenttypedescription = StringProperty()
    totalamount = FloatProperty()
    totalamountuom = StringProperty()
    inputevents_id = UniqueIdProperty()

    @staticmethod
    def pre_process_data(chunk, original_file_path, **kwargs):
        return basic_chunk_process(
            chunk=chunk,
            datetime_types=kwargs.get("datetime_types", []),
            valid_columns=kwargs.get("valid_columns", []),
            file_paths=[
                os.path.join(original_file_path, "icu", "d_items.csv"),
                os.path.join(original_file_path, "icu", "d_items.csv.gz"),
            ],
            merging_keys=["itemid"],
            merge_strategy="left",
            id_column_name="inputevents_id",
            id_columns=["stay_id", "itemid", "starttime"],
        )


class IngredientEvents(StructuredNode):
    stay_id = Relationship(ICUStays, "HAS_INGREDIENT_ADMINISTERED")
    starttime = DateTimeNeo4jFormatProperty()
    endtime = DateTimeNeo4jFormatProperty()
    label = StringProperty(index=True)
    amount = FloatProperty()
    amountuom = StringProperty()
    rate = FloatProperty()
    rateuom = StringProperty()
    label = StringProperty(index=True)
    itemid = StringProperty()
    category = StringProperty(index=True)
    ingredientevents_id = UniqueIdProperty()

    @staticmethod
    def pre_process_data(chunk, original_file_path, **kwargs):
        return basic_chunk_process(
            chunk=chunk,
            datetime_types=kwargs.get("datetime_types", []),
            valid_columns=kwargs.get("valid_columns", []),
            file_paths=[
                os.path.join(original_file_path, "icu", "d_items.csv"),
                os.path.join(original_file_path, "icu", "d_items.csv.gz"),
            ],
            merging_keys=["itemid"],
            merge_strategy="left",
            id_column_name="ingredientevents_id",
            id_columns=["stay_id", "itemid", "starttime"],
        )
