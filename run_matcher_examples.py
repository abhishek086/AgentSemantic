"""
Example usage of column_matcher as a Python module.

Runs three examples:
  1. match_columns   -> returns a DataFrame
  2. match_and_save  -> matches and writes results to Excel
  3. match_and_save with ECF numeric profiling (only if both files
     contain a data sheet with actual values)
"""

import pandas as pd

from column_matcher import match_columns, match_and_save

SOURCE = "source_dcs.xlsx"
TARGET = "source_dha.xlsx"
DATA_SHEET = "data"


def has_sheet(path: str, sheet: str) -> bool:
    try:
        return sheet in pd.ExcelFile(path).sheet_names
    except Exception:
        return False


def main() -> None:
    # 1. Return a DataFrame
    print("=== Example 1: match_columns ===")
    df = match_columns(SOURCE, TARGET, top_n=5)
    print(df.to_string(index=False))

    # 2. Match and save to Excel in one call
    print("\n=== Example 2: match_and_save ===")
    df = match_and_save(
        SOURCE,
        TARGET,
        output_path="results.xlsx",
        name_weight=0.35,        # weight for fuzzy name similarity
        definition_weight=0.65,  # weight for TF-IDF definition score
        top_n=5,                 # top N matches per source column
    )
    print(df.head(10).to_string(index=False))

    # 3. With ECF numeric profiling (optional)
    print("\n=== Example 3: match_and_save with ECF numeric profiling ===")
    if has_sheet(SOURCE, DATA_SHEET) and has_sheet(TARGET, DATA_SHEET):
        df = match_and_save(
            SOURCE,
            TARGET,
            output_path="results_ecf.xlsx",
            name_weight=0.30,
            definition_weight=0.55,
            # remaining 0.15 is allocated to numeric ECF similarity
            data_sheet_a=DATA_SHEET,  # sheet name in source file
            data_sheet_b=DATA_SHEET,  # sheet name in target file
        )
        print(df.head(10).to_string(index=False))
    else:
        print(
            f"Skipped: add a '{DATA_SHEET}' sheet with actual data values "
            f"to both {SOURCE} and {TARGET} to enable ECF profiling."
        )


if __name__ == "__main__":
    main()
