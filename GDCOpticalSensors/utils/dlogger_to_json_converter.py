"""
MessagePack to JSON converter for sensor data.
"""

import json
from pathlib import Path
from typing import Dict, Optional, Union

import msgpack

from GDCOpticalSensors.core.logger import get_logger


class MessagePackToJsonConverter:
    """Converter from MessagePack format to JSON."""

    def __init__(self):
        """Initialize converter."""
        self.logger = get_logger("MessagePackToJsonConverter")

    def convert_file(
        self,
        input_file: Union[str, Path],
        output_file: Union[str, Path],
        max_records: Optional[int] = None,
    ) -> Dict[str, Union[int, str]]:
        """Convert MessagePack file to JSON.

        Args:
            input_file: Path to input MessagePack file.
            output_file: Path to output JSON file.
            max_records: Maximum number of records to convert (None for all).

        Returns:
            Dictionary with conversion statistics.
        """
        input_path = Path(input_file)
        output_path = Path(output_file)

        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        self.logger.info(f"Converting {input_path} to {output_path}")

        records = []
        records_processed = 0

        with open(input_path, "rb") as f:
            unpacker = msgpack.Unpacker(f, raw=False)

            for record in unpacker:
                if (
                    max_records is not None
                    and records_processed >= max_records
                ):
                    break

                records.append(record)
                records_processed += 1

                if records_processed % 1000 == 0:
                    self.logger.info(f"Processed {records_processed} records")

        # Create output data structure
        output_data = {
            "records": records,
            "conversion_info": {
                "total_records": len(records),
                "input_file": str(input_path),
                "output_file": str(output_path),
            },
        }

        # Write JSON file
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        self.logger.info(
            "Conversion completed: {0} records written to {1}".format(
                len(records), output_path
            )
        )

        return {
            "records_processed": len(records),
            "input_file": str(input_path),
            "output_file": str(output_path),
        }

    def convert_to_arrays(
        self, input_file: Union[str, Path], output_file: Union[str, Path]
    ) -> Dict[str, Union[int, str]]:
        """Convert MessagePack file to JSON with numpy arrays for better
        performance.

        Args:
            input_file: Path to input MessagePack file.
            output_file: Path to output JSON file.

        Returns:
            Dictionary with conversion statistics.
        """
        input_path = Path(input_file)
        output_path = Path(output_file)

        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        self.logger.info(
            f"Converting {input_path} to arrays format: {output_path}"
        )

        # Collect all data in lists
        timestamps = []
        imu_data = []
        gps_data = []
        pressure_data = []
        optical_flow_data = []
        optical_flow_data_upixel = []

        with open(input_path, "rb") as f:
            unpacker = msgpack.Unpacker(f, raw=False)

            for record in unpacker:
                timestamps.append(record["timestamp"])

                if record["data_present"]["imu"] and "imu" in record:
                    imu_data.append(record["imu"])

                if record["data_present"]["gps"] and "gps" in record:
                    gps_data.append(record["gps"])

                if record["data_present"]["pressure"] and "pressure" in record:
                    pressure_data.append(record["pressure"])

                if (
                    record["data_present"]["optical_flow"]
                    and "optical_flow" in record
                ):
                    optical_flow_data.append(record["optical_flow"])

                if (
                    record["data_present"]["optical_flow_upixel"]
                    and "optical_flow_upixel" in record
                ):
                    optical_flow_data_upixel.append(
                        record["optical_flow_upixel"]
                    )

        # Create output data structure
        output_data = {
            "timestamps": timestamps,
            "imu_data": imu_data,
            "gps_data": gps_data,
            "pressure_data": pressure_data,
            "optical_flow_data": optical_flow_data,
            "conversion_info": {
                "total_records": len(timestamps),
                "input_file": str(input_path),
                "output_file": str(output_path),
            },
        }

        # Write JSON file
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        self.logger.info(
            "Array conversion completed: {0} records written to {1}".format(
                len(timestamps),
                output_path,
            )
        )

        return {
            "records_processed": len(timestamps),
            "input_file": str(input_path),
            "output_file": str(output_path),
        }

    def get_file_info(
        self, input_file: Union[str, Path]
    ) -> Dict[str, Union[int, str]]:
        """Get information about MessagePack file without full conversion.

        Args:
            input_file: Path to input MessagePack file.

        Returns:
            Dictionary with file information.
        """
        input_path = Path(input_file)

        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        record_count = 0
        start_timestamp = None
        end_timestamp = None

        with open(input_path, "rb") as f:
            unpacker = msgpack.Unpacker(f, raw=False)

            for record in unpacker:
                record_count += 1
                if start_timestamp is None:
                    start_timestamp = record["timestamp"]
                end_timestamp = record["timestamp"]

        return {
            "record_count": record_count,
            "start_timestamp": start_timestamp,
            "end_timestamp": end_timestamp,
            "file_size_bytes": input_path.stat().st_size,
        }


def main():
    """Command line interface for MessagePack to JSON conversion."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert MessagePack sensor data to JSON"
    )
    parser.add_argument("input", help="Input MessagePack file")
    parser.add_argument("output", help="Output JSON file")
    parser.add_argument(
        "--max-records", type=int, help="Maximum records to convert"
    )
    parser.add_argument(
        "--arrays", action="store_true", help="Use arrays format"
    )
    parser.add_argument(
        "--info", action="store_true", help="Show file info only"
    )

    args = parser.parse_args()

    converter = MessagePackToJsonConverter()

    try:
        if args.info:
            info = converter.get_file_info(args.input)
            print(json.dumps(info, indent=2))
        elif args.arrays:
            result = converter.convert_to_arrays(args.input, args.output)
            print(f"Conversion completed: {result}")
        else:
            result = converter.convert_file(
                args.input, args.output, args.max_records
            )
            print(f"Conversion completed: {result}")
    except Exception as e:
        print(f"Error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
