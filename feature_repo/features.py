from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float64, String
from feast.value_type import ValueType

athlete = Entity(name="athlete_id", join_keys=["athlete_id"], value_type=ValueType.INT64)

# --- v1: raw demographics only ---
v1_source = FileSource(
    path="data/athlete_features_v1.parquet",
    timestamp_field="event_timestamp",
)

athlete_features_v1 = FeatureView(
    name="athlete_features_v1",
    entities=[athlete],
    ttl=timedelta(days=3650),
    schema=[
        Field(name="age", dtype=Float64),
        Field(name="height", dtype=Float64),
        Field(name="weight", dtype=Float64),
        Field(name="gender", dtype=String),
        Field(name="region", dtype=String),
    ],
    source=v1_source,
    online=True,
    tags={"version": "v1", "description": "raw demographic features only"},
)

# --- v2: v1 + derived bmi + encoded survey/training-history fields ---
v2_source = FileSource(
    path="data/athlete_features_v2.parquet",
    timestamp_field="event_timestamp",
)

athlete_features_v2 = FeatureView(
    name="athlete_features_v2",
    entities=[athlete],
    ttl=timedelta(days=3650),
    schema=[
        Field(name="age", dtype=Float64),
        Field(name="height", dtype=Float64),
        Field(name="weight", dtype=Float64),
        Field(name="gender", dtype=String),
        Field(name="region", dtype=String),
        Field(name="bmi", dtype=Float64),
        Field(name="background", dtype=String),
        Field(name="experience", dtype=String),
        Field(name="schedule", dtype=String),
        Field(name="howlong", dtype=String),
        Field(name="eat", dtype=String),
    ],
    source=v2_source,
    online=True,
    tags={"version": "v2", "description": "v1 + derived bmi + survey/training-history fields"},
)
