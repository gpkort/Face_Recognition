from os import path, walk,mkdir
from shutil import copyfile, rmtree
import argparse


DEFAULT_FACE_DIR:str = "faces"


if __name__ == "__main__":
    parser:argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument(
        "--remove_data",
        help="remove existing data in faces directory",
        default=False,
        type=bool,
    )

    if parser.parse_args().remove_data:
        if path.exists(DEFAULT_FACE_DIR):
            try:
                rmtree(DEFAULT_FACE_DIR)
            except OSError as e:
                print(f"Error: {DEFAULT_FACE_DIR} : {e.strerror}")

    if not path.exists(DEFAULT_FACE_DIR):
        try:
            mkdir(DEFAULT_FACE_DIR)
        except OSError as e:
            print(f"Error: {DEFAULT_FACE_DIR} : {e.strerror}")

    