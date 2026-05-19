import numpy as np
import datetime
import pandas as pd
import mysql.connector
from typing import Dict, List, Union
from functools import wraps
from src.utils.xml import (
    ECG_DEMOGRAPHICS_COLUMN_NAMES,
    ECG_MEASUREMENTS_COLUMN_NAMES,
    ECG_TEST_DEMOGRAPHICS_COLUMN_NAMES,
    ECG_DATA_COLUMN_NAMES,
)


def check_connection(func):
    """
    Decorator to check if the connection is None.
    If None, return None. Otherwise, call the function.
    """

    @wraps(func)
    def wrapper(connection, *args, **kwargs):
        if connection is None:
            print("No connection provided. Returning None.")
            return None
        return func(connection, *args, **kwargs)

    return wrapper


@check_connection
def show_tables(connection: mysql.connector.MySQLConnection) -> None:
    """
    Show all tables in the connected database.

    Args:
        connection (mysql.connector.MySQLConnection): The database connection object.
    """
    cursor = connection.cursor()
    cursor.execute("SHOW TABLES")
    tables = cursor.fetchall()
    print("Tables in the database:")
    for table in tables:
        print(table[0])


@check_connection
def table_info(
    connection: mysql.connector.MySQLConnection, table_name: str, verbose: bool = False
) -> Dict[str, List[str]]:
    """
    Show the structure of a table and return its column names and types.

    Args:
        connection (mysql.connector.MySQLConnection): The database connection object.
        table_name (str): The name of the table to describe.
        verbose (bool): If True, prints the structure of the table.

    Returns:
        Dict[str, List[str]]: A dictionary containing column names and types.
    """
    cursor = connection.cursor()
    cursor.execute(f"DESCRIBE {table_name}")
    columns = cursor.fetchall()
    if verbose:
        print(f"Structure of {table_name}:")
        for column in columns:
            print(column)
    # Extract column names and types
    column_names = [column[0] for column in columns]
    column_types = [column[1] for column in columns]
    return {"column_names": column_names, "column_types": column_types}


@check_connection
def show_databases(connection: mysql.connector.MySQLConnection) -> None:
    """
    Show all databases in the connected MySQL server.

    Args:
        connection (mysql.connector.MySQLConnection): The database connection object.
    """
    cursor = connection.cursor()
    cursor.execute("SHOW DATABASES")
    databases = cursor.fetchall()
    print("Databases:")
    for db in databases:
        print(db[0])


@check_connection
def show_table_data(
    connection: mysql.connector.MySQLConnection, table_name: str
) -> None:
    """
    Show all data in a
    table.
    Args:
        connection (mysql.connector.MySQLConnection): The database connection object.
        table_name (str): The name of the table to show data from.
    """
    cursor = connection.cursor()
    cursor.execute(f"SELECT * FROM {table_name}")
    rows = cursor.fetchall()
    print(f"Data in {table_name}:")
    for row in rows:
        print(row)


@check_connection
def create_database(connection: mysql.connector.MySQLConnection, db_name: str) -> None:
    """
    Create a database if it doesn't already exist.

    Args:
        connection (mysql.connector.MySQLConnection): The database connection object.
        db_name (str): The name of the database to create.
    """
    cursor = connection.cursor()
    cursor.execute(f"CREATE DATABASE IF NOT EXISTS {db_name}")
    print(f"Database {db_name} created or already exists.")


@check_connection
def clear_database(connection: mysql.connector.MySQLConnection, db_name: str) -> None:
    """
    Drop a database if it exists.

    Args:
        connection (mysql.connector.MySQLConnection): The database connection object.
        db_name (str): The name of the database to drop.
    """
    cursor = connection.cursor()
    cursor.execute(f"DROP DATABASE IF EXISTS {db_name}")
    print(f"Database {db_name} cleared.")


@check_connection
def clear_table(connection: mysql.connector.MySQLConnection, table_name: str) -> None:
    """
    Drop a table if it exists.

    Args:
        connection (mysql.connector.MySQLConnection): The database connection object.
        table_name (str): The name of the table to drop.
    """
    cursor = connection.cursor()
    cursor.execute(f"DROP TABLE IF EXISTS {table_name}")
    print(f"Table {table_name} cleared.")


@check_connection
def create_table_from_dict(
    connection: mysql.connector.MySQLConnection,
    table_name: str,
    data_dict: Dict[str, Union[str, int, float, bytes, datetime.datetime]],
) -> None:
    """
    Create a table from a dictionary and insert the data.

    Args:
        connection (mysql.connector.MySQLConnection): The database connection object.
        table_name (str): The name of the table to create.
        data_dict (Dict[str, Union[str, int, float, bytes, datetime.datetime]]): A dictionary where keys are column names and values are the data to insert.
    """
    add_dict_to_table(connection, table_name, data_dict)
    print(f"Table {table_name} created and data inserted.")


@check_connection
def add_dict_to_table(
    connection: mysql.connector.MySQLConnection,
    table_name: str,
    data_dict: Dict[str, Union[str, int, float, bytes, datetime.datetime]],
    allow_update: bool = False,
) -> None:
    """
    Add a dictionary to a table.

    Args:
        connection (mysql.connector.MySQLConnection): The database connection object.
        table_name (str): The name of the table to insert data into.
        data_dict (Dict[str, Union[str, int, float, bytes, datetime.datetime]]): A dictionary where keys are column names and values are the data to insert.
    """
    cursor = connection.cursor()
    columns = []
    for key, value in data_dict.items():
        if isinstance(value, bytes):
            columns.append(f"{key} MEDIUMBLOB")
        elif isinstance(value, str):
            columns.append(f"{key} VARCHAR(255)")
        elif isinstance(value, int):
            columns.append(f"{key} INT")
        elif isinstance(value, float):
            columns.append(f"{key} FLOAT")
        elif isinstance(value, datetime.datetime):
            columns.append(f"{key} DATETIME")
        else:
            raise ValueError(f"Unsupported data type: {type(value)}")
    columns = ", ".join(columns)
    # print(f"Adding data to table {table_name} with columns: {columns}")
    cursor.execute(f"CREATE TABLE IF NOT EXISTS {table_name} ({columns})")
    # Insert the data
    placeholders = ", ".join(["%s"] * len(data_dict))
    # Check if the record already exists
    cursor.execute(
        f"SELECT COUNT(*) FROM {table_name} WHERE PatientID = %s AND AcquisitionDate = %s",
        (data_dict["PatientID"], data_dict["AcquisitionDate"]),
    )
    count = cursor.fetchone()[0]
    if count > 0:
        if allow_update:
            # Update the existing record
            set_clause = ", ".join([f"{key} = %s" for key in data_dict.keys()])
            sql = f"UPDATE {table_name} SET {set_clause} WHERE PatientID = %s AND AcquisitionDate = %s"
            cursor.execute(
                sql,
                tuple(data_dict.values())
                + (data_dict["PatientID"], data_dict["AcquisitionDate"]),
            )
            print(f"Data updated in table {table_name}.")
        else:
            raise ValueError(
                f"Record with PatientID {data_dict['PatientID']} and AcquisitionDate {data_dict['AcquisitionDate']} already exists."
            )
    else:
        sql = f"INSERT INTO {table_name} ({', '.join(data_dict.keys())}) VALUES ({placeholders})"
        cursor.execute(sql, tuple(data_dict.values()))
    connection.commit()
    print(f"Data added to table {table_name}.")


@check_connection
def extract_dict_from_table(
    connection: mysql.connector.MySQLConnection,
    table_name: str,
    patientID: int,
    acquisition_date: str,
) -> Dict[str, Union[str, int, float, bytes, datetime.datetime]]:
    """
    Extract a dictionary from a table for a specific patient and acquisition date.

    Args:
        connection (mysql.connector.MySQLConnection): The database connection object.
        table_name (str): The name of the table to query.
        patientID (int): The patient ID to filter by.
        acquisition_date (str): The acquisition date to filter by.

    Returns:
        Dict[str, Union[str, int, float, bytes, datetime.datetime]]: A dictionary representing the row data.
    """
    cursor = connection.cursor()
    sql = f"SELECT * FROM {table_name} WHERE PatientID = %s AND AcquisitionDate = %s"
    cursor.execute(sql, (patientID, acquisition_date))
    rows = cursor.fetchall()
    if len(rows) > 1:
        raise ValueError(f"Expected 1 row, but got {len(rows)} rows.")
    elif len(rows) == 0:
        return None
    else:
        # Extract column names and values of the first row
        # Escape the table name to prevent SQL injection
        table_name = connection.converter.escape(table_name)
        column_names = table_info(connection, table_name)["column_names"]
        values = rows[0]
        return {column_names[i]: values[i] for i in range(len(column_names))}


@check_connection
def extract_ecg_dict_from_table(
    connection: mysql.connector.MySQLConnection,
    table_name: str,
    patientID: int,
    acquisition_date: str,
    split_dictionaries: bool = False,
) -> Dict[str, Union[np.ndarray, int]]:
    """
    Extract an ECG dictionary from a table for a specific patient and acquisition date.

    Args:
        connection (mysql.connector.MySQLConnection): The database connection object.
        table_name (str): The name of the table to query.
        patientID (int): The patient ID to filter by.
        acquisition_date (str): The acquisition date to filter by.
        split_dictionaries (bool): If True, splits the dictionary into separate dictionaries for data, demographics and measurements.

    Returns:
        Dict[str, Union[np.ndarray, int]]: A dictionary containing ECG data and metadata.
    """
    ecg_dict = extract_dict_from_table(
        connection, table_name, patientID, acquisition_date
    )
    if ecg_dict is None:
        return None
    # Convert the bytes back to numpy arrays
    ecg_dict["ecg_data"] = np.frombuffer(
        ecg_dict["ecg_data"], dtype=ecg_dict["ecg_data_dtype"]
    )
    ecg_dict["lead_names"] = np.frombuffer(
        ecg_dict["lead_names"], dtype=ecg_dict["lead_names_dtype"]
    )
    # Reshape the ECG data to its original shape
    ecg_dict["ecg_data"] = np.reshape(
        ecg_dict["ecg_data"], (ecg_dict["num_leads"], ecg_dict["num_samples"])
    )
    if split_dictionaries:
        # Split the dictionary into separate dictionaries
        patient_demographics_dict = {}
        ecg_measurements_dict = {}
        diagnosis_dict = {}
        test_demographics_dict = {}
        ecg_data_dict = {}
        for key in ecg_dict.keys():
            if key in ECG_DEMOGRAPHICS_COLUMN_NAMES:
                patient_demographics_dict[key] = ecg_dict[key]
            elif key in ECG_MEASUREMENTS_COLUMN_NAMES:
                ecg_measurements_dict[key] = ecg_dict[key]
            elif key in ECG_TEST_DEMOGRAPHICS_COLUMN_NAMES:
                test_demographics_dict[key] = ecg_dict[key]
            elif key in ECG_DATA_COLUMN_NAMES:
                ecg_data_dict[key] = ecg_dict[key]
            # Chek if the key is a diagnosis (D1, D2, ...)
            elif key.startswith("D") and key[1:].isdigit():
                diagnosis_dict[key] = ecg_dict[key]
        return {
            "patient_demographics": patient_demographics_dict,
            "ecg_measurements": ecg_measurements_dict,
            "test_demographics": test_demographics_dict,
            "diagnosis": diagnosis_dict,
            "ecg_data": ecg_data_dict,
        }
    return ecg_dict


@check_connection
def extract_ecg_identifiers_from_table(connection, table_name):
    cursor = connection.cursor()
    # Escape the table name to prevent SQL injection
    table_name = connection.converter.escape(table_name)
    # Execute the query to get the identifiers
    cursor.execute(
        f"SELECT PatientID, AcquisitionDate, PatientFirstName, PatientLastName FROM {table_name};"
    )
    identifiers = cursor.fetchall()
    columns = ["PatientID", "AcquisitionDate", "PatientFirstName", "PatientLastName"]
    # Create a DataFrame from the results
    df = pd.DataFrame(identifiers, columns=columns)
    # Convert the DataFrame to a dictionary
    identifiers_dict = df.to_dict(orient="records")
    return identifiers_dict


if __name__ == "__main__":
    pass
