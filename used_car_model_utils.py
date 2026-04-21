import pandas as pd


def clean_features(x):
    x = x.copy()
    for col in [
        "brand",
        "model",
        "fuel_type",
        "milage",
        "model_year",
        "engine",
        "transmission",
        "ext_col",
        "int_col",
        "accident",
        "clean_title",
    ]:
        if col not in x.columns:
            x[col] = None

    x["brand"] = x["brand"].fillna("Unknown").astype(str)
    x["model"] = x["model"].fillna("Unknown").astype(str)
    x["fuel_type"] = x["fuel_type"].fillna("Unknown").astype(str)
    x["transmission"] = x["transmission"].fillna("Unknown").astype(str)
    x["ext_col"] = x["ext_col"].fillna("Unknown").astype(str)
    x["int_col"] = x["int_col"].fillna("Unknown").astype(str)

    x["model_year"] = pd.to_numeric(x["model_year"], errors="coerce").fillna(0).astype(int)

    milage_raw = x["milage"].fillna("0").astype(str)
    milage_num = milage_raw.str.replace(r"[^0-9]", "", regex=True)
    milage_num = milage_num.where(milage_num != "", "0").astype(int)
    x["milage_num"] = milage_num

    engine_raw = x["engine"].fillna("").astype(str)
    hp = engine_raw.str.extract(r"([0-9]+(?:\.[0-9]+)?)\s*HP", expand=False)
    x["engine_hp"] = pd.to_numeric(hp, errors="coerce")

    liters = engine_raw.str.extract(r"([0-9]+(?:\.[0-9]+)?)\s*L", expand=False)
    liters = liters.fillna(engine_raw.str.extract(r"([0-9]+(?:\.[0-9]+)?)\s*Liter", expand=False))
    x["engine_liters"] = pd.to_numeric(liters, errors="coerce")

    cyl = engine_raw.str.extract(r"([0-9]{1,2})\s*Cylinder", expand=False)
    cyl = cyl.fillna(engine_raw.str.extract(r"\bV([0-9]{1,2})\b", expand=False))
    cyl = cyl.fillna(engine_raw.str.extract(r"\bI([0-9]{1,2})\b", expand=False))
    cyl = cyl.fillna(engine_raw.str.extract(r"Straight\s*([0-9]{1,2})", expand=False))
    x["engine_cylinders"] = pd.to_numeric(cyl, errors="coerce")

    accident_raw = x["accident"].fillna("").astype(str).str.lower()
    x["has_accident"] = accident_raw.str.contains("accident|damage", regex=True).astype(int)

    clean_title_raw = x["clean_title"].fillna("").astype(str).str.strip().str.lower()
    x["clean_title_flag"] = (clean_title_raw == "yes").astype(int)

    x["engine_hp"] = x["engine_hp"].fillna(-1)
    x["engine_liters"] = x["engine_liters"].fillna(-1)
    x["engine_cylinders"] = x["engine_cylinders"].fillna(-1)

    return x[
        [
            "brand",
            "model",
            "fuel_type",
            "transmission",
            "ext_col",
            "int_col",
            "model_year",
            "milage_num",
            "engine_hp",
            "engine_liters",
            "engine_cylinders",
            "has_accident",
            "clean_title_flag",
        ]
    ]


def clean_price(y):
    y = y.fillna("0").astype(str)
    y = y.str.replace(r"[^0-9.]", "", regex=True)
    y = y.where(y != "", "0")
    return pd.to_numeric(y, errors="coerce").fillna(0).astype(float)
