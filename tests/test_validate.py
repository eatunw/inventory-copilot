import pandas as pd
import pytest

from invcopilot.validate import DataValidationError, clean_sales


def _base() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Invoice": ["1", "2", "3"],
            "StockCode": ["10001", "10002", "10001"],
            "Quantity": [1, 2, 3],
            "InvoiceDate": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-08-01"]),
            "Price": [1.0, 2.0, 1.0],
        }
    )


def test_clean_passes_good_data_through():
    clean, report = clean_sales(_base())
    assert len(clean) == 3
    assert report["rows_in"] == 3 and report["rows_out"] == 3
    assert report["n_skus"] == 2


def test_missing_column_raises():
    with pytest.raises(DataValidationError, match="Missing required columns"):
        clean_sales(_base().drop(columns=["Price"]))


def test_empty_input_raises():
    with pytest.raises(DataValidationError):
        clean_sales(_base().iloc[0:0])


def test_old_column_names_are_accepted():
    df = _base().rename(columns={"Invoice": "InvoiceNo", "Price": "UnitPrice"})
    clean, _ = clean_sales(df)
    assert {"Invoice", "Price"} <= set(clean.columns)


def test_dirty_rows_are_removed_and_counted():
    extra = pd.DataFrame(
        {
            "Invoice": ["C9", "10", "11", "12"],
            "StockCode": ["10001", "POST", "10002", "10002"],
            "Quantity": [-1, 1, -5, 2],
            "InvoiceDate": pd.to_datetime(["2024-02-01"] * 4),
            "Price": [1.0, 5.0, 2.0, 0.0],
        }
    )
    clean, report = clean_sales(pd.concat([_base(), extra], ignore_index=True))
    assert len(clean) == 3
    assert report["cancellations"] == 1
    assert report["non_positive_quantity"] == 1
    assert report["non_positive_price"] == 1
    assert report["non_product_codes"] == 1


def test_exact_duplicates_are_removed():
    df = pd.concat([_base(), _base().iloc[[0]]], ignore_index=True)
    clean, report = clean_sales(df)
    assert report["exact_duplicates"] == 1
    assert len(clean) == 3


def test_too_many_bad_dates_raises():
    df = _base()
    df["InvoiceDate"] = df["InvoiceDate"].astype(object)
    df.loc[0, "InvoiceDate"] = "not a date"
    with pytest.raises(DataValidationError, match="could not be parsed"):
        clean_sales(df)


def test_short_history_raises():
    df = _base().iloc[:2]
    with pytest.raises(DataValidationError, match="weeks of history"):
        clean_sales(df)


def test_cancellation_lag_cap_nets_within_window_and_keeps_late_returns():
    df = pd.DataFrame(
        {
            "Invoice": ["099", "100", "C101", "200", "C201", "300"],
            "StockCode": ["10001", "23166", "23166", "10002", "10002", "10001"],
            "Quantity": [5, 74215, -74215, 20, -20, 1],
            "InvoiceDate": pd.to_datetime(
                [
                    "2024-01-01 09:00",
                    "2024-01-18 10:01",
                    "2024-01-18 10:17",  # 16 mins later -> netted
                    "2024-01-20 10:00",
                    "2024-08-01 10:00", "2024-08-05 10:00",
                ]
            ),
            "Price": [2.0, 1.04, 1.04, 3.0, 3.0, 2.0],
            "CustomerID": [11111.0, 12346.0, 12346.0, 22222.0, 22222.0, 11111.0],
        }
    )
    clean, report = clean_sales(df, max_cancel_lag_days=30)
    assert list(clean["Invoice"]) == ["099", "200", "300"]
    assert report["matched_cancellations"] == 1
    assert report["matched_cancellation_units"] == 74215
    assert report["unmatched_cancellations"] == 1
    assert report["unmatched_cancellation_units"] == 20


def test_unmatched_cancellations_reported():
    df = _base().assign(CustomerID=[11111.0, 11111.0, 11111.0])
    cancel = pd.DataFrame(
        {
            "Invoice": ["C55"],
            "StockCode": ["10001"],
            "Quantity": [-99],
            "InvoiceDate": pd.to_datetime(["2024-03-01"]),
            "Price": [1.0],
            "CustomerID": [99999.0],
        }
    )
    _, report = clean_sales(pd.concat([df, cancel], ignore_index=True))
    assert report["matched_cancellations"] == 0
    assert report["unmatched_cancellations"] == 1
    assert report["unmatched_cancellation_units"] == 99


def test_customer_id_float_formatted_to_clean_string():
    df = _base().assign(CustomerID=[13085.0, None, 12346.0])
    clean, _ = clean_sales(df)
    assert clean["CustomerID"].iloc[0] == "13085"
    assert pd.isna(clean["CustomerID"].iloc[1])
    assert clean["CustomerID"].iloc[2] == "12346"


def test_outliers_are_flagged_and_reported_not_dropped():
    df = pd.DataFrame(
        {
            "Invoice": ["1", "2", "3"],
            "StockCode": ["10001", "37410", "10001"],
            "Quantity": [5, 19152, 8],
            "InvoiceDate": pd.to_datetime(["2024-01-01", "2024-02-15", "2024-08-01"]),
            "Price": [1.0, 0.10, 1.0],
        }
    )
    clean, report = clean_sales(df, outlier_threshold=10_000)
    assert len(clean) == 3
    assert report["outlier_lines"] == 1
    assert report["outlier_units"] == 19152
    assert list(clean["is_outlier"]) == [False, True, False]
