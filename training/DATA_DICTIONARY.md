# Telco Customer Churn Data Dictionary

Source file: `training/WA_Fn-UseC_-Telco-Customer-Churn.csv`

| Source Column | Target Field / Role | Type & Rules |
|---|---|---|
| `tenure` | `tenure_months` | Numeric (`0.0` to `120.0`), finite; blanks/non-numeric/out-of-range rows dropped |
| `MonthlyCharges` | `monthly_charges_usd` | Numeric (`0.0` to `500.0`), finite; blanks/non-numeric/out-of-range rows dropped |
| `Churn` | `target` (`0` / `1`) | Mapped from `No`/`0` -> `0` and `Yes`/`1` -> `1` |
