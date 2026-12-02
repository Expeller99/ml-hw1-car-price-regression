"""Предобработка сырых данных об автомобилях.

Эти же функции есть в ноутбуке (задание 4 и часть 4), здесь они лежат для app.py.
"""

import re

import numpy as np
import pandas as pd

KGM_TO_NM = 9.80665  # 1 кгс·м = 9.80665 Н·м
MAX_TORQUE_NM = 700  # момент больше 700 Н·м в этих данных бывает только из-за опечаток
MIN_RPM = 500
MAX_RPM = 8000

RAW_COLUMNS = ["name", "year", "km_driven", "fuel", "seller_type", "transmission",
               "owner", "mileage", "engine", "max_power", "torque", "seats"]
FILL_COLUMNS = ["mileage", "engine", "max_power", "torque", "max_torque_rpm", "seats"]


def to_float(value):
    # '23.4 kmpl' -> 23.4, '1248 CC' -> 1248.0, ' bhp' -> NaN
    if pd.isna(value):
        return np.nan
    found = re.search(r"\d+\.?\d*", str(value))
    if found is None:
        return np.nan
    return float(found.group())


def parse_torque(value):
    # '250Nm@ 1500-2500rpm' -> (250.0, 2500.0), '22.4 kgm at 1750-2750rpm' -> (219.7, 2750.0)
    if pd.isna(value):
        return np.nan, np.nan
    s = str(value).lower().replace(",", "")  # '4,500' -> '4500'
    numbers = re.findall(r"\d+\.?\d*", s)
    if len(numbers) == 0:
        return np.nan, np.nan

    torque = float(numbers[0])
    # Перевожу кгс·м в Н·м. Если подписано kgm, но число больше 60, то это опечатка и число уже в Н·м.
    # Если единиц нет совсем, то меньше 45 может быть только кгс·м.
    if "kgm" in s and "nm" not in s and torque <= 60:
        torque = torque * KGM_TO_NM
    elif "kgm" not in s and "nm" not in s and torque < 45:
        torque = torque * KGM_TO_NM

    rpm = np.nan
    parts = re.split(r"@|at|/", s, maxsplit=1)  # обороты идут после '@', 'at' или '/'
    if len(parts) == 2:
        tail = re.sub(r"\+/-\s*\d+", "", parts[1])  # '4000+/-500' -> '4000'
        rpm_numbers = re.findall(r"\d+\.?\d*", tail)
        if len(rpm_numbers) > 0:
            rpm = max(float(x) for x in rpm_numbers)  # из диапазона '1500-2500' беру верхнюю границу

    # неправдоподобные значения считаю пропусками
    if torque > MAX_TORQUE_NM:
        torque = np.nan
    if not (MIN_RPM <= rpm <= MAX_RPM):  # для NaN условие тоже выполняется
        rpm = np.nan
    return torque, rpm


def convert_units(df):
    df = df.copy()
    for col in ["mileage", "engine", "max_power"]:
        df[col] = df[col].apply(to_float)
    parsed = df["torque"].apply(parse_torque)
    df["torque"] = parsed.str[0]
    df["max_torque_rpm"] = parsed.str[1]
    # нулевой расход и нулевая мощность невозможны, это пропуски
    df["mileage"] = df["mileage"].replace(0, np.nan)
    df["max_power"] = df["max_power"].replace(0, np.nan)
    return df


def split_name(name):
    # 'Maruti Swift Dzire VDI' -> ('Maruti', 'Maruti Swift', 'Maruti Swift Dzire')
    words = str(name).split()
    if len(words) == 0:
        return "unknown", "unknown", "unknown"
    return words[0], " ".join(words[:2]), " ".join(words[:3])


def prepare_features(df_raw, medians, reference_year=2021):
    # сырые данные (как в csv) -> признаки для итоговой модели; medians посчитаны по train
    df = convert_units(df_raw)
    df["seats"] = pd.to_numeric(df["seats"], errors="coerce")

    df["was_missing"] = df[FILL_COLUMNS].isna().any(axis=1).astype(int)  # до заполнения пропусков
    for col in FILL_COLUMNS:
        df[col] = df[col].fillna(medians[col])

    names = df["name"].apply(split_name)
    df["brand"] = names.str[0]
    df["model"] = names.str[1]
    df["variant"] = names.str[2]
    df["seats"] = df["seats"].astype(int).astype(str)  # число мест как категория

    df["age"] = reference_year - df["year"]
    df["age2"] = df["age"] ** 2
    df["log_km_driven"] = np.log1p(df["km_driven"])
    df["log_max_power"] = np.log(df["max_power"])
    df["log_engine"] = np.log(df["engine"])
    df["log_torque"] = np.log(df["torque"])
    df["power_per_litre"] = df["max_power"] / df["engine"] * 1000
    df["km_per_year"] = df["km_driven"] / (df["age"] + 1)

    # Взаимодействия с мощностью. ln(мощности) центрирую по медиане train,
    # иначе age * ln(мощности) почти повторяет возраст и вес при year получается с неправильным знаком.
    power_centered = df["log_max_power"] - np.log(medians["max_power"])
    df["auto_x_power"] = (df["transmission"] == "Automatic") * power_centered
    df["age_x_power"] = df["age"] * power_centered

    df["owner_3plus"] = df["owner"].isin(["Third Owner", "Fourth & Above Owner"]).astype(int)
    df["dealer_first_owner"] = ((df["seller_type"] != "Individual")
                                & df["owner"].isin(["First Owner", "Second Owner"])).astype(int)
    return df
