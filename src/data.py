"""Các hàm xử lý dữ liệu dùng chung cho đồ án gợi ý sản phẩm thời trang H&M.

Luồng chính:
    build_customers_parquet()     customers.csv  -> customers_raw.parquet (thêm customer_idx)
    build_transactions_parquet()  transactions_train.csv -> transactions_full.parquet (đọc theo chunk)
    sample_transactions()         lọc theo thời gian + ngưỡng hoạt động
    clean_customers(), clean_articles()
    time_split()                  chia train / validation theo thời gian
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- tiện ích
def mem_mb(df: pd.DataFrame) -> float:
    """Dung lượng bộ nhớ (MB) của DataFrame, tính cả chuỗi."""
    return df.memory_usage(deep=True).sum() / 1024 ** 2


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    """Bảng số lượng và tỷ lệ giá trị thiếu của các cột có thiếu."""
    n = df.isna().sum()
    out = pd.DataFrame({"so_dong_thieu": n, "ty_le_%": (n / len(df) * 100).round(2)})
    return out[out.so_dong_thieu > 0].sort_values("so_dong_thieu", ascending=False)


# ---------------------------------------------------------------- đọc dữ liệu gốc
def read_articles_raw() -> pd.DataFrame:
    return pd.read_csv(RAW / "articles.csv", dtype={"article_id": str, "product_code": str})


def read_customers_raw() -> pd.DataFrame:
    return pd.read_csv(RAW / "customers.csv")


def build_customers_parquet(force: bool = False) -> Path:
    """Gán customer_idx (int32) cho mỗi customer_id (chuỗi hash 64 ký tự) và lưu parquet."""
    out = PROCESSED / "customers_raw.parquet"
    if out.exists() and not force:
        return out
    c = read_customers_raw()
    c.insert(0, "customer_idx", np.arange(len(c), dtype=np.int32))
    c.to_parquet(out, index=False)
    return out


def build_transactions_parquet(chunksize: int = 2_000_000, force: bool = False) -> Path:
    """Chuyển transactions_train.csv (~3,5 GB) sang parquet gọn nhẹ, đọc theo từng chunk.

    - customer_id (chuỗi 64 ký tự) -> customer_idx int32 (theo bảng customers)
    - article_id -> int32 (khi hiển thị dùng str(x).zfill(10))
    - t_dat -> date, price -> float32, sales_channel_id -> int8
    """
    out = PROCESSED / "transactions_full.parquet"
    if out.exists() and not force:
        return out
    cust = pd.read_parquet(build_customers_parquet(), columns=["customer_id"])
    cust_cat = pd.CategoricalDtype(cust.customer_id.values)
    schema = pa.schema([("t_dat", pa.date32()), ("customer_idx", pa.int32()), ("article_id", pa.int32()),
                        ("price", pa.float32()), ("sales_channel_id", pa.int8())])
    writer = pq.ParquetWriter(out, schema)
    try:
        for chunk in pd.read_csv(RAW / "transactions_train.csv", chunksize=chunksize,
                                 dtype={"article_id": np.int32, "price": np.float32, "sales_channel_id": np.int8}):
            codes = chunk.customer_id.astype(cust_cat).cat.codes.astype(np.int32)
            if (codes < 0).any():
                raise ValueError("Có customer_id trong giao dịch không tồn tại trong customers.csv")
            df = pd.DataFrame({"t_dat": pd.to_datetime(chunk.t_dat).dt.date, "customer_idx": codes.values,
                               "article_id": chunk.article_id.values, "price": chunk.price.values,
                               "sales_channel_id": chunk.sales_channel_id.values})
            writer.write_table(pa.Table.from_pandas(df, schema=schema, preserve_index=False))
    finally:
        writer.close()
    return out


def load_transactions(start: str | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    """Đọc transactions_full.parquet, có thể lọc từ ngày `start` ngay khi đọc (tiết kiệm RAM)."""
    filters = [("t_dat", ">=", pd.Timestamp(start).date())] if start else None
    df = pd.read_parquet(build_transactions_parquet(), columns=columns, filters=filters)
    if "t_dat" in df:
        df["t_dat"] = pd.to_datetime(df["t_dat"])
    return df


# ---------------------------------------------------------------- lấy mẫu
def sample_transactions(tx: pd.DataFrame, min_cust_tx: int = 5, min_article_tx: int = 10,
                        n_iter: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Giữ khách có >= min_cust_tx giao dịch và sản phẩm có >= min_article_tx lượt bán.

    Lọc lặp n_iter lần vì lọc sản phẩm có thể làm khách rơi xuống dưới ngưỡng.
    Trả về (dữ liệu đã lọc, bảng log số lượng sau mỗi bước).
    """
    log = [("Sau lọc thời gian", len(tx), tx.customer_idx.nunique(), tx.article_id.nunique())]
    for i in range(n_iter):
        cc = tx.customer_idx.value_counts()
        tx = tx[tx.customer_idx.isin(cc[cc >= min_cust_tx].index)]
        log.append((f"Vòng {i + 1}: KH >= {min_cust_tx} giao dịch", len(tx), tx.customer_idx.nunique(), tx.article_id.nunique()))
        ac = tx.article_id.value_counts()
        tx = tx[tx.article_id.isin(ac[ac >= min_article_tx].index)]
        log.append((f"Vòng {i + 1}: SP >= {min_article_tx} lượt bán", len(tx), tx.customer_idx.nunique(), tx.article_id.nunique()))
    log = pd.DataFrame(log, columns=["buoc", "so_giao_dich", "so_khach_hang", "so_san_pham"])
    return tx.reset_index(drop=True), log


# ---------------------------------------------------------------- làm sạch
AGE_BINS = [0, 24, 34, 44, 54, 120]
AGE_LABELS = ["16-24", "25-34", "35-44", "45-54", "55+"]


def clean_customers(c: pd.DataFrame) -> pd.DataFrame:
    c = c.copy()
    c["FN"] = c["FN"].fillna(0).astype(np.int8)
    c["Active"] = c["Active"].fillna(0).astype(np.int8)
    # "None" và "NONE" cùng nghĩa; thiếu -> NONE
    c["fashion_news_frequency"] = (c["fashion_news_frequency"].replace({"None": "NONE"}).fillna("NONE"))
    c["club_member_status"] = c["club_member_status"].fillna("UNKNOWN")
    c["age_missing"] = c["age"].isna().astype(np.int8)
    med = c.groupby("club_member_status")["age"].transform("median")
    c["age"] = c["age"].fillna(med).fillna(c["age"].median()).astype(np.int16)
    c["age_group"] = pd.cut(c["age"], bins=AGE_BINS, labels=AGE_LABELS)
    for col in ["club_member_status", "fashion_news_frequency"]:
        c[col] = c[col].astype("category")
    return c


def clean_articles(a: pd.DataFrame) -> pd.DataFrame:
    a = a.copy()
    a["article_id"] = a["article_id"].astype(np.int32)
    a["detail_desc"] = a["detail_desc"].fillna("")
    # văn bản tổng hợp dùng cho mô hình content-based
    a["text"] = (a["prod_name"] + " " + a["product_type_name"] + " " + a["product_group_name"] + " "
                 + a["colour_group_name"] + " " + a["graphical_appearance_name"] + " " + a["section_name"] + " "
                 + a["garment_group_name"] + " " + a["detail_desc"]).str.lower()
    cat_cols = [c for c in a.columns if c.endswith("_name") and c != "prod_name"] + ["index_code"]
    for col in cat_cols:
        a[col] = a[col].astype("category")
    return a


# ---------------------------------------------------------------- chia dữ liệu
def time_split(tx: pd.DataFrame, val_days: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Validation = `val_days` ngày cuối cùng; train = toàn bộ trước đó."""
    cutoff = tx.t_dat.max() - pd.Timedelta(days=val_days - 1)
    return tx[tx.t_dat < cutoff].reset_index(drop=True), tx[tx.t_dat >= cutoff].reset_index(drop=True), cutoff
