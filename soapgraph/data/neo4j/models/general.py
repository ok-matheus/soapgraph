from neomodel import (
    DateProperty,
    IntegerProperty,
    StringProperty,
    StructuredNode,
    UniqueIdProperty,
)


class Patients(StructuredNode):
    subject_id = UniqueIdProperty()
    gender = StringProperty(index=True)
    anchor_age = IntegerProperty(index=True, default=0)
    anchor_year = IntegerProperty(index=True, default=0)
    dod = DateProperty()
