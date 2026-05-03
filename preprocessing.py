import pandas as pd
import numpy as np
import os

def load_data(filepath="data/rumah_jabodetabek.csv"):
    df = pd.read_csv(filepath)
    print(f"[INFO] Dataset berhasil dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")
    return df

def rename_kolom(df):
    rename_map = {
        "price_in_rp"     : "harga",
        "building_size_m2": "luas_bangunan",
        "land_size_m2"    : "luas_tanah",
        "bedrooms"        : "kamar_tidur",
        "bathrooms"       : "kamar_mandi",
        "garages"         : "garasi",
        "city"            : "kota",
    }
    df = df.rename(columns=rename_map)
    print("[INFO] Kolom berhasil direname.")
    return df

def pilih_kolom(df):
    kolom = ["harga", "luas_bangunan", "luas_tanah", "kamar_tidur", "kamar_mandi", "garasi", "kota"]
    df = df[[k for k in kolom if k in df.columns]].copy()
    return df

def handle_missing(df):
    for col in ["harga", "luas_bangunan", "luas_tanah", "kamar_tidur", "kamar_mandi", "garasi"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    if "kota" in df.columns:
        df["kota"] = df["kota"].fillna(df["kota"].mode()[0])
    df = df.dropna(subset=["harga", "luas_bangunan"])
    return df

def remove_outlier(df):
    sebelum = len(df)
    for col in ["harga", "luas_bangunan", "luas_tanah"]:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            df = df[(df[col] >= Q1 - 1.5*IQR) & (df[col] <= Q3 + 1.5*IQR)]
    print(f"[INFO] Outlier dihapus: {sebelum - len(df)} baris | Sisa: {len(df)} baris")
    return df

def validasi_tipe(df):
    for col in ["harga", "luas_bangunan", "luas_tanah", "kamar_tidur", "kamar_mandi", "garasi"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def normalisasi_kota(df):
    if "kota" in df.columns:
        df["kota"] = df["kota"].str.strip().str.title()
        print("[INFO] Kota:", df["kota"].unique())
    return df

def simpan_data(df, output="data/rumah_clean.csv"):
    os.makedirs("data", exist_ok=True)
    df.to_csv(output, index=False)
    print(f"[INFO] Data bersih disimpan ke: {output}")

def preprocess_pipeline():
    df = load_data()
    df = rename_kolom(df)
    df = pilih_kolom(df)
    df = validasi_tipe(df)
    df = handle_missing(df)
    df = remove_outlier(df)
    df = normalisasi_kota(df)
    df = df.reset_index(drop=True)
    simpan_data(df)
    print(f"\n[SELESAI] Total data bersih: {len(df)} rumah.")
    return df

if __name__ == "__main__":
    df = preprocess_pipeline()
    print(df.head(10))