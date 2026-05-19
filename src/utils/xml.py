import xml.etree.ElementTree as ET
import numpy as np
import base64
from bs4 import BeautifulSoup
import pandas as pd
from typing import List
import copy
import datetime
from .ecg import reconstruct_ecg


def is_mlxml_file(filename: str) -> bool:
    """
    Check if the file is a MLXML file based on its extension.

    Args:
        filename (str): The name of the file.

    Returns:
        bool: True if the file is a MLXML file, False otherwise.
    """
    # Check if the file has a .xml extension
    if filename.endswith(".xml"):
        # Read the file content
        with open(filename, "r", encoding="utf-8") as file:
            data = file.read()
        return is_mlxml_file_from_string(data)
    else:
        return False


def is_mlxml_file_from_string(file_string: str) -> bool:
    """
    Check if the file content is a MLXML file based on its content.

    Args:
        file_string (str): The content of the file as a string.

    Returns:
        bool: True if the file content is a MLXML file, False otherwise.
    """
    # Parse the string and check for the presence of <w:t> elements
    soup = BeautifulSoup(file_string, "lxml-xml")
    # Check if the string contains <w:t> elements
    return bool(soup.find_all("w:t"))


def load_input_ecg(filename: str) -> BeautifulSoup:
    # if filename is a .xml file
    if filename.endswith(".xml"):
        if is_mlxml_file(filename):
            # Load as MLXML
            soup = load_xml_from_mlxml_soup(filename)
        else:
            # Load as standard XML
            soup = load_xml_soup(filename)
    elif filename.endswith(".txt"):
        # Load as .txt file with XML content
        wrapped_content = ensure_root_element(filename)
        soup = BeautifulSoup(wrapped_content, "xml")
    else:
        raise ValueError(f"Unsupported file format: {filename}")
    return soup


def load_input_ecg_from_string(file_string: str, extension: str) -> BeautifulSoup:
    if extension == ".xml":
        is_mlxml = is_mlxml_file_from_string(file_string)
        if is_mlxml:
            # Load as MLXML
            soup = load_xml_from_mlxml_string(file_string)
        else:
            # Load as standard XML
            soup = BeautifulSoup(file_string, "xml")
    elif extension == ".txt":
        wrapped_content = ensure_root_element_string(file_string)
        soup = BeautifulSoup(wrapped_content, "xml")
    else:
        raise ValueError(f"Unsupported file format: {extension}")
    return soup


def ensure_root_element(file_path):
    """
    Check if the XML content in a .txt file has a single root element.
    If not, wrap it with <Root>...</Root> and return the corrected content.

    Args:
        file_path (str): Path to the .txt file containing XML content.

    Returns:
        str: The possibly corrected XML content.
    """
    with open(file_path, "r", encoding="utf-8") as file:
        file_content = file.read().strip()

    return ensure_root_element_string(file_content)


def ensure_root_element_string(file_string):
    """
    Check if the XML content in a string has a single root element.
    If not, wrap it with <Root>...</Root> and return the corrected content.

    Args:
        file_string (str): String containing XML content.

    Returns:
        str: The possibly corrected XML content.
    """
    try:
        # Try to parse the XML content
        ET.fromstring(file_string)
        return file_string  # Already well-formed, return as is
    except ET.ParseError:
        # If parsing fails, wrap content in a root tag and return
        wrapped_content = f"<Root>\n{file_string}\n</Root>"
        return wrapped_content


def extract_ecg_measurements(base64_string, num_leads=12, num_samples=53):
    """
    Extracts the header information, per-lead measurements, and ECG matrix from the MeasurementMatrix.

    Args:
        base64_string (str): Base64-encoded ECG MeasurementMatrix.
        num_leads (int): Number of ECG leads (default is 12).
        num_samples (int): Number of time samples per lead (default is 53).

    Returns:
        dict: Extracted header fields.
        dict: Per-lead measurement dictionary.
        np.ndarray: ECG matrix (samples x leads).
    """

    # Step 1: Clean Base64 string (remove newlines and spaces)
    base64_string = base64_string.replace("\n", "").replace(" ", "")

    # Step 2: Decode Base64 string to raw bytes
    raw_bytes = base64.b64decode(base64_string)

    # Step 3: Convert bytes to a NumPy array (uint16 format, since each word is 2 bytes)
    data_array = np.frombuffer(raw_bytes, dtype=np.uint16)

    # Step 4: Ensure at least 18 words (36 bytes) for the global header
    if len(data_array) < 18:
        raise ValueError("Measurement matrix is too short to contain a valid header.")

    # Step 5: Extract the first 18 values (header)
    header_values = data_array[:18]

    # Step 6: Store header fields in a dictionary
    header_dict = {
        "array_size": header_values[0],  # Should be 36
        "pon": header_values[1],
        "poff": header_values[2],
        "qon": header_values[3],
        "qoff": header_values[4],
        "ton": header_values[5],
        "toff": header_values[6],
        "nqrs": header_values[7],
        "qrsdur": header_values[8],
        "qt": header_values[9],
        "qtc": header_values[10],
        "pr_interval": header_values[11],
        "vrate": header_values[12],
        "avgrr": header_values[13],
        "pad_1": header_values[14],  # Always 0xFFFF
        "pad_2": header_values[15],  # Always 0xFFFF
        "pad_3": header_values[16],  # Always 0xFFFF
        "num_columns_x_leads": header_values[17],  # Should be samples × leads
    }

    # Step 7: Extract per-lead measurements (12 leads × 53 values per lead × 4 bytes per value)
    start_idx = 18  # After the header
    per_lead_measurements = {}

    lead_names = [
        "I",
        "II",
        "V1",
        "V2",
        "V3",
        "V4",
        "V5",
        "V6",
        "III",
        "AVR",
        "AVL",
        "AVF",
    ]
    measurement_names = [
        "PONA",
        "PAMP",
        "PDUR",
        "bmPAR",
        "bmPI",
        "P'AMP",
        "P'DUR",
        "bmPPAR",
        "bmPPI",
        "QAMP",
        "QDUR",
        "bmQAR",
        "bmQI",
        "RAMP",
        "RDUR",
        "bmRAR",
        "bmRI",
        "SAMP",
        "SDUR",
        "bmSAR",
        "bmSI",
        "R'AMP",
        "R'DUR",
        "bmRPAR",
        "bmRPI",
        "S'AMP",
        "S'DUR",
        "bmSPAR",
        "bmSPI",
        "STJ",
        "STM",
        "STE",
        "MXSTA",
        "MNSTA",
        "SPTA",
        "QRSA",
        "QRSDEF",
        "MAXRA",
        "MAXSA",
        "TAMP",
        "TDUR",
        "bmTAR",
        "bmTI",
        "T'AMP",
        "TPDUR",
        "bmTPAR",
        "bmTPI",
        "TEND",
        "PAREA",
        "QRSAR",
        "TAREA",
        "QRSINT",
        "BITFLG",
    ]

    for lead_idx, lead_name in enumerate(lead_names):
        per_lead_measurements[lead_name] = {}

        for measurement_idx, measurement_name in enumerate(measurement_names):
            entry_idx = (
                start_idx + (lead_idx * num_samples + measurement_idx) * 2
            )  # Each measurement is 4 bytes

            # Extract values: lead ID (1 byte), measurement ID (1 byte), measurement value (2 bytes)
            lead_id = data_array[entry_idx] & 0xFF  # First byte (lead ID)
            measurement_id = (
                data_array[entry_idx] >> 8
            ) & 0xFF  # Second byte (measurement ID)
            measurement_value = data_array[entry_idx + 1]  # Two-byte measurement value

            # Store in dictionary
            per_lead_measurements[lead_name][measurement_name] = {
                "lead_id": lead_id,
                "measurement_id": measurement_id,
                "value": measurement_value,
            }

    # Step 8: Extract ECG matrix data (remaining values)
    start_matrix_idx = start_idx + (
        num_leads * num_samples * 2
    )  # Move past lead measurements
    ecg_data = data_array[start_matrix_idx:]  # Remove processed data

    # Step 9: Verify if remaining data is a multiple of num_leads
    num_total_samples = len(ecg_data) // num_leads
    if len(ecg_data) % num_leads != 0:
        raise ValueError(
            f"ECG data size {len(ecg_data)} is not a multiple of {num_leads} leads."
        )

    # Step 10: Reshape into (samples, leads) format
    ecg_matrix = ecg_data.reshape((num_total_samples, num_leads))

    return header_dict, per_lead_measurements, ecg_matrix


def load_xml_from_mlxml_soup(filename):
    """
    Load and reconstruct XML content from an MLXML file using BeautifulSoup.

    Args:
        filename (str): Path to the MLXML file.

    Returns:
        BeautifulSoup: Parsed XML content as a BeautifulSoup object.
    """
    # Read the file content
    with open(filename, "r", encoding="utf-8") as file:
        data = file.read()

    return load_xml_from_mlxml_string(data)


def load_xml_from_mlxml_string(file_string):
    # Step 1: Parse the file content as XML and extract all text inside <w:t> elements
    soup = BeautifulSoup(file_string, "lxml-xml")
    text_fragments = [element.get_text() for element in soup.find_all("w:t")]

    # Step 2: Reconstruct the XML content by joining the extracted text fragments
    reconstructed_xml = "".join(text_fragments)

    # Step 3: Parse the reconstructed XML string
    try:
        parsed_inner_xml = BeautifulSoup(reconstructed_xml, "lxml-xml")
        return parsed_inner_xml
    except Exception as e:
        print("Error parsing reconstructed XML:", e)
        return None


def load_xml_soup(filename):
    """
    Load and parse an XML file using BeautifulSoup.

    Args:
        filename (str): Path to the XML file.

    Returns:
        BeautifulSoup: Parsed XML content as a BeautifulSoup object.
    """
    with open(filename, "r", encoding="utf-8") as file:
        data = file.read()
    soup = BeautifulSoup(data, "xml")
    return soup


def extract_waveform_diagnosis_from_soup(soup: BeautifulSoup) -> List[str]:
    """
    Extracts diagnosis statements from the provided BeautifulSoup object.

    Args:
        soup (BeautifulSoup): Parsed XML content as a BeautifulSoup object.

    Returns:
        List[str]: A list of diagnosis statements.
    """
    diagnosis_list = []

    # Extract diagnosis statements from <Diagnosis> elements
    for diagnosis in soup.find_all("Diagnosis"):
        for diagnosis_statement in diagnosis.find_all("DiagnosisStatement"):
            # Clean and append the diagnosis statement
            # Get StmtText and append to the list
            stmtText = diagnosis_statement.find("StmtText")
            # Check if StmtText is not None or OCH
            if stmtText is not None and stmtText.text.strip() != "OCH":
                diagnosis_list.append(stmtText.text.strip())
            # diagnosis_list.append(diagnosis_statement.text.strip())

    # # Extract original diagnosis statements from <OriginalDiagnosis> elements
    # for original_diagnosis in soup.find_all("OriginalDiagnosis"):
    #     for diagnosis_statement in original_diagnosis.find_all("DiagnosisStatement"):
    #         diagnosis_list.append(diagnosis_statement.text.strip())
    # TODO: Add OriginalDiagnosis extraction
    return_dict = {}
    for i, diagnosis_element in enumerate(diagnosis_list):
        return_dict[f"D{i+1}"] = diagnosis_element
    return return_dict


def extract_waveform_diagnosis(filename: str) -> List[str]:
    """
    Extracts diagnosis statements from an XML file.

    Args:
        filename (str): Path to the XML file.

    Returns:
        List[str]: A list of diagnosis statements.
    """
    # Ensure the XML content has a root element and parse it
    wrapped_content = ensure_root_element(filename)
    soup = BeautifulSoup(wrapped_content, "xml")

    # Extract diagnosis statements from the parsed XML
    return extract_waveform_diagnosis_from_soup(soup)


# Function to scale ECG values based on amplitude units
def scale_decoded_values(decoded_values, amplitude_units, units_per_bit):
    if amplitude_units == "MICROVOLTS":
        return (
            np.array(decoded_values).astype(float) * float(units_per_bit) * 10e-3
        )  # Convert to millivolts
    else:
        raise ValueError(f"Only MICROVOLTS is supported, received: {amplitude_units}")


def decode_waveform(waveform_data, sampling_rate):
    binary_data = base64.b64decode(waveform_data)
    data = np.frombuffer(binary_data, dtype=np.int16)
    # Generate a time array
    time = np.arange(0, len(data)) / sampling_rate
    return time, data


def extract_features_from_soup(soup: BeautifulSoup) -> List:
    # Extract lead and waveform data with all fields in LeadData. Each Waveform contains multiple LeadData
    lead_waveform_data = []
    for waveform in soup.find_all("Waveform"):
        waveform_dict = {
            field.name: field.text.strip() for field in waveform.find_all()
        }
        for lead in waveform.find_all("LeadData"):
            lead_dict_external = {
                field.name: field.text.strip() for field in lead.find_all()
            }
            lead_dict = copy.deepcopy(waveform_dict)
            lead_dict.update(lead_dict_external)
            lead_dict.pop("LeadData")  # Remove LeadData field
            sample_frequency_base = int(waveform_dict["SampleBase"])
            sample_frequency_exponent = int(waveform_dict["SampleExponent"])
            sample_frequency = sample_frequency_base * 10**sample_frequency_exponent
            # Add sample frequency to the dictionary
            lead_dict["SampleFrequency"] = sample_frequency
            # Decode waveform data before adding it to the dictionary
            lead_dict["DecodedValues"] = decode_waveform(
                lead_dict["WaveFormData"], sample_frequency
            )[1]
            # Scale decoded values to correct measurement unit
            lead_dict["ScaledDecodedValues"] = scale_decoded_values(
                lead_dict["DecodedValues"],
                lead_dict["LeadAmplitudeUnits"],
                lead_dict["LeadAmplitudeUnitsPerBit"],
            )
            lead_waveform_data.append(lead_dict)
    return lead_waveform_data


def extract_features_from_yml(filename: str) -> List:
    wrapped_content = ensure_root_element(filename)
    soup = BeautifulSoup(wrapped_content, "xml")

    # Extract lead and waveform data with all fields in LeadData. Each Waveform contains multiple LeadData
    lead_waveform_data = extract_features_from_soup(soup)

    # Extract ids and date from the txt file name
    ids = filename.split("_")[3]
    day = filename.split("_")[1]
    hour = filename.split("_")[2]
    # Convert date to datetime object
    date = pd.to_datetime(f"{day} {hour}", format="%Y%m%d %H%M%S")
    # Add ids and date to the extracted data
    for lead in lead_waveform_data:
        lead["ids"] = ids
        lead["date"] = date

    return lead_waveform_data


def extract_numpy_from_features(lead_waveform_data):
    lead_df = pd.DataFrame(lead_waveform_data)
    lead_df["Length"] = lead_df["DecodedValues"].apply(len)

    # Extend dataframe with augmented leads
    for leadlen in lead_df["Length"].unique():
        lead_df_tmp = lead_df[lead_df["Length"] == leadlen][["LeadID", "DecodedValues"]]
        # lead_I = lead_df_tmp[lead_df["LeadID"] == "I"]["DecodedValues"].to_numpy()
        # lead_II = lead_df_tmp[lead_df["LeadID"] == "II"]["DecodedValues"].to_numpy()
        # Get lead I and lead II by using loc
        lead_I = lead_df_tmp.loc[
            lead_df_tmp["LeadID"] == "I", "DecodedValues"
        ].to_numpy()
        lead_II = lead_df_tmp.loc[
            lead_df_tmp["LeadID"] == "II", "DecodedValues"
        ].to_numpy()
        augmented_leads = reconstruct_ecg(lead_I, lead_II)
        leads_to_add = []
        for lead_id, lead_values in augmented_leads.items():
            row_template = lead_df[lead_df["Length"] == leadlen].iloc[0].to_dict()
            row_template.update({"LeadID": lead_id, "DecodedValues": lead_values[0]})
            leads_to_add.append(row_template)
        lead_df = pd.concat([lead_df, pd.DataFrame(leads_to_add)], ignore_index=True)

    lead_df.sort_values(by=["Length", "LeadID"], inplace=True)
    # Drop duplicates
    lead_df.drop_duplicates(subset=["LeadID", "Length"], inplace=True)

    lead_order = [
        "I",
        "II",
        "III",
        "aVL",
        "aVR",
        "aVF",
        "V1",
        "V2",
        "V3",
        "V4",
        "V5",
        "V6",
    ]
    lead_df["LeadID"] = pd.Categorical(
        lead_df["LeadID"], categories=lead_order, ordered=True
    )
    lead_df.sort_values(by=["LeadID", "Length"], inplace=True)
    # Get unique lengths
    unique_lengths = lead_df["Length"].unique()
    if len(unique_lengths) == 0:
        print("No leads found in the data.")
        return None, None, None
    elif len(unique_lengths) > 1:
        # Get max length
        max_length = max(unique_lengths)

    # Extract names and values of the leads from the dataframe
    lead_ids, values = (
        lead_df[lead_df["Length"] == max_length][["LeadID", "ScaledDecodedValues"]]
        .to_numpy()
        .T
    )
    values = np.array([v for v in values])
    # Extract the sample frequency from the dataframe /TODO assert all frequencies are the same for each lead
    sample_frequency = lead_df.iloc[0]["SampleFrequency"]
    return values, lead_order, sample_frequency


def extract_numpy_from_soup_ecg(soup: BeautifulSoup):
    lead_waveform_data = extract_features_from_soup(soup)
    return extract_numpy_from_features(lead_waveform_data)


def extract_numpy_from_yml_ecg(filename):
    lead_waveform_data = extract_features_from_yml(filename)
    return extract_numpy_from_features(lead_waveform_data)


# FUnction to extract general data from the xml file
def extract_waveform_general_data(filename):
    # wrapped_content = ensure_root_element(filename)
    lead_waveform_data = extract_features_from_yml(filename)
    # Extract id, frequency and date from first lead
    id = lead_waveform_data[0]["ids"]
    frequency = lead_waveform_data[0]["SampleFrequency"]
    date = lead_waveform_data[0]["date"]
    # Extract HighPassFilter, LowPassFilter, ACFilter
    high_pass_filter = lead_waveform_data[0]["HighPassFilter"]
    low_pass_filter = lead_waveform_data[0]["LowPassFilter"]
    ac_filter = lead_waveform_data[0]["ACFilter"]
    # Store in dictionary
    general_data = {
        "id": id,
        "frequency": frequency,
        "date": date,
        "HighPassFilter": high_pass_filter,
        "LowPassFilter": low_pass_filter,
        "ACFilter": ac_filter,
    }
    return general_data


def get_muse_version(soup: BeautifulSoup):
    return soup.find("MuseVersion").text


def get_soup_section_dict(soup: BeautifulSoup, section_name: str):
    if not check_if_soup_has_field(soup, section_name):
        return None
    else:
        section = soup.find(section_name)
        return_dict = {child.name: child.text for child in section.children}
        # Remove None key values
        return_dict = {k: v for k, v in return_dict.items() if k is not None}
        return return_dict


def check_if_soup_has_field(soup: BeautifulSoup, field_name: str):
    return soup.find(field_name) is not None


def get_patient_demographics(soup: BeautifulSoup):
    return_dict = get_soup_section_dict(soup, "PatientDemographics")
    if return_dict is None:
        return None
    # return_dict["DateofBirth"] = pd.to_datetime(return_dict["DateofBirth"])
    # Convert date of birth to datetime object
    return_dict["DateofBirth"] = datetime.datetime.strptime(
        return_dict["DateofBirth"], "%m-%d-%Y"
    )
    patient_age = return_dict["PatientAge"]
    age_units = return_dict["AgeUnits"]
    return_dict["PatientAge"] = f"{patient_age} {age_units}"
    # Remove the age units key
    return_dict.pop("AgeUnits")
    return return_dict


def get_test_demographics(soup: BeautifulSoup):
    return_dict = get_soup_section_dict(soup, "TestDemographics")
    if return_dict is None:
        return None
    acquisition_time = return_dict["AcquisitionTime"]
    acquisition_date = return_dict["AcquisitionDate"]
    # Merge date and time into a single datetime object
    return_dict["AcquisitionDate"] = datetime.datetime.strptime(
        f"{acquisition_date} {acquisition_time}", "%m-%d-%Y %H:%M:%S"
    )
    # Remove the date and time keys
    return_dict.pop("AcquisitionTime")
    return return_dict

def get_qrs_section_dict(soup):
    section = soup.find("QRSTimesTypes")
    if section is None:
        return None
    numbers, types, times = [], [], []
    for child in section.children:
        if child.name is not None:
            num = child.find("Number")
            typ = child.find("Type")
            tme = child.find("Time")
            if num and typ and tme:
                numbers.append(int(num.text))
                types.append(typ.text)
                times.append(float(tme.text))
    return {
        "QRSNumbers": np.array(numbers),
        "QRSTypes": np.array(types),
        "QRSTimes": np.array(times)
    }

def get_ecg_measurement(soup: BeautifulSoup):
    return_dict = get_soup_section_dict(soup, "RestingECGMeasurements")
    # Convert QRSCount to int if it exists
    if return_dict is not None and "QRSCount" in return_dict:
        return_dict["QRSCount"] = int(return_dict["QRSCount"])
    return return_dict


# Function to extract dictionary from the XML
def extract_ecg_dict_from_soup(
    soup: BeautifulSoup, convert_np_fields_to_str=True,
    ignore_errors: bool = False
) -> dict:
    """
    Extracts ECG data from the XML soup and returns it as a dictionary.
    """
    # Extract the ECG data
    ecg_data, lead_names, freq = extract_numpy_from_soup_ecg(soup)
    ecg_data_dict = {}
    # try:
    ecg_data_dict["num_leads"] = ecg_data.shape[0]  # Store the number of leads
    ecg_data_dict["num_samples"] = ecg_data.shape[1]  # Store the number of timesteps
    # except:
    #     print(get_patient_demographics(soup))
    #     print(get_test_demographics(soup))
    #     raise ValueError(f"ECG data shape is invalid: {ecg_data.shape}")
    if convert_np_fields_to_str:
        # Convert numpy array to bytes and store the data type
        ecg_data_dict["ecg_data"] = ecg_data.tobytes()  # Convert numpy array to bytes
        ecg_data_dict["ecg_data_dtype"] = str(
            ecg_data.dtype
        )  # Store the data type of the numpy array
        ecg_data_dict["lead_names"] = np.array(
            lead_names
        ).tobytes()  # Convert numpy array to bytes
        ecg_data_dict["lead_names_dtype"] = str(
            np.array(lead_names).dtype
        )  # Store the data type of the numpy array
        # INFO: np.reshape(np.frombuffer(ecg_dict['ecg_data'], dtype=ecg_dict['ecg_data_dtype']), (ecg_dict['num_leads'], ecg_dict['num_samples'])) to convert bytes back to numpy array
        # INFO: np.frombuffer(ecg_dict['lead_names'], dtype=ecg_data_dict['lead_names_dtype']) to convert bytes back to numpy array
    else:
        # Store the numpy array as is
        ecg_data_dict["ecg_data"] = ecg_data
        ecg_data_dict["lead_names"] = lead_names
    # Convert the frequency to float
    ecg_data_dict["frequency"] = float(freq)
    # Extract diagnosis
    diagnosis = extract_waveform_diagnosis_from_soup(soup)
    # Extract patient demographics
    patient_demographics = get_patient_demographics(soup)
    # Extract acquisition information
    test_demographics = get_test_demographics(soup)
    # Extract ECG measurements
    ecg_measurements = get_ecg_measurement(soup)
    # Extract QRS section
    qrs = get_qrs_section_dict(soup)

    # Check that QRSCount in ecg_measurements matches the number of QRS in the QRS section
    if ecg_measurements is not None and qrs is not None:
        if "QRSCount" in ecg_measurements:
            # If QRSCount is present, check if it matches the length of the QRS section
            qrs_count = int(ecg_measurements["QRSCount"])
            if qrs_count != len(qrs["QRSNumbers"]):
                if(ignore_errors):
                    print(f"Warning: QRSCount in ecg_measurements ({qrs_count}) does not match the length of the QRS section ({len(qrs['QRSNumbers'])}), ignoring error as per settings.")
                    ecg_measurements["QRSCountFromSection"] = len(qrs["QRSNumbers"])
                else:
                    raise ValueError(f"QRSCount in ecg_measurements ({qrs_count}) does not match the length of the QRS section ({len(qrs['QRSNumbers'])})")
        else:
            # If QRSCount is not present, use the length of the QRS section
            qrs_count = len(qrs["QRSNumbers"])
            print(f"QRSCount not found in ecg_measurements, using length of QRS section: {qrs_count}")
            ecg_measurements["QRSCount"] = qrs_count  # Add QRSCount to ecg_measurements
    if(ignore_errors):
        ecg_measurements["QRSCountFromSection"] = len(qrs["QRSNumbers"])
    # Check for duplicate keys
    duplicate_keys = {}
    for my_dict in [
        patient_demographics,
        test_demographics,
        ecg_measurements,
        diagnosis,
        ecg_data_dict,
        qrs
    ]:
        if my_dict is None:
            # Skip None dictionaries, which may happen if some sections are not present in the XML
            continue
        for key in my_dict.keys():
            if key in duplicate_keys:
                # We do not allow duplicate keys in the final dictionary:
                # some keys will be overwritten, and some will be ignored
                raise ValueError(f"Duplicate key found: {key}")
            else:
                duplicate_keys[key] = 1
    # Join the dictionaries
    ecg_dict = {}
    for my_dict in [
        ecg_data_dict,
        patient_demographics,
        test_demographics,
        ecg_measurements,
        diagnosis,
        qrs,
    ]:
        if my_dict is None:
            # Skip None dictionaries, which may happen if some sections are not present in the XML
            continue
        ecg_dict.update(my_dict)
    return {
        "ecg_dict": ecg_dict,  # The final dictionary with all the information
        "ecg_data": ecg_data_dict,  # The dictionary with the ECG data
        "test_demographics": test_demographics,  # The dictionary with the acquisition information
        "patient_demographics": patient_demographics,  # The dictionary with the patient information
        "ecg_measurements": ecg_measurements,  # The dictionary with the ECG measurements
        "diagnosis": diagnosis,  # The dictionary with the diagnosis
        "qrs": qrs  # The dictionary with the QRS information
    }


ECG_DATA_COLUMN_NAMES = [
    "ecg_data",
    "ecg_data_dtype",
    "lead_names",
    "lead_names_dtype",
    "frequency",
    "num_leads",
    "num_samples",
]

ECG_DEMOGRAPHICS_COLUMN_NAMES = [
    "PatientID",
    "PatientAge",
    "DateofBirth",
    "Gender",
    "PatientLastName",
    "PatientFirstName",
]

ECG_TEST_DEMOGRAPHICS_COLUMN_NAMES = [
    "DataType",
    "Site",
    "SiteName",
    "AcquisitionDevice",
    "Status",
    "EditListStatus",
    "Priority",
    "Location",
    "LocationName",
    "AcquisitionDate",
    "CartNumber",
    "AcquisitionSoftwareVersion",
    "AnalysisSoftwareVersion",
    "SecondaryID",
    "HISStatus",
]

ECG_MEASUREMENTS_COLUMN_NAMES = [
    "VentricularRate",
    "AtrialRate",
    "QRSDuration",
    "QTInterval",
    "QTCorrected",
    "PAxis",
    "RAxis",
    "TAxis",
    "QRSCount",
    "QOnset",
    "QOffset",
    "TOffset",
    "ECGSampleBase",
    "ECGSampleExponent",
]

if __name__ == "__main__":
    pass
