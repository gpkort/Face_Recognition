# Original code
# https://github.com/ZhaoJ9014/face.evoLVe.PyTorch/blob/master/align/face_align.py

import argparse
import numpy as np
from shutil import rmtree
from os import (path, 
                walk,
                mkdir,)
from PIL import Image

from align.align_trans import (
    get_reference_facial_points,
    warp_and_crop_face,
)
from align.detector import detect_faces
# from PIL import Image
# from tqdm import tqdm

#https://github.com/ZhaoJ9014/face.evoLVe
DEFAULT_FACE_DIR:str = "./faces"
ALIGNED_DIR_SUFFIX:str = "_aligned"

DEFAULT_SCALE:int = 112
DEFAULT_CROP_SIZE:int = 112


if __name__ == "__main__":
        
    scale:float = DEFAULT_CROP_SIZE / DEFAULT_SCALE
    reference:np.ndarray = get_reference_facial_points(default_square=True) * scale

    for root, dirs, _ in walk(DEFAULT_FACE_DIR):
        for dir in dirs:
            if dir.endswith(ALIGNED_DIR_SUFFIX):
                rmtree(path.join(root, dir))
        

    for root, dirs, _ in walk(DEFAULT_FACE_DIR):
        for dir in dirs:
            if not dir.endswith(ALIGNED_DIR_SUFFIX):
                print(f"Processing {root}/{dir}...")
                source_root = path.join(root, dir)
                dest_root = source_root + "_aligned"
                mkdir(dest_root)

                for subroot, _, files in walk(source_root):
                    for file in files:
                        impath:str = path.join(subroot, file)
                        try:
                            img:Image.Image = Image.open(impath)
                            if img is not None:
                                _, landmarks = detect_faces(img)
                                
                                if landmarks is None or  len(landmarks) == 0:
                                    print(f"{impath} is discarded due to non-detected landmarks!")
                                    continue

                                facial5points = [[landmarks[0][j], landmarks[0][j + 5]] for j in range(5)]
                                warped_face = warp_and_crop_face(
                                    np.array(img),
                                    facial5points,
                                    reference,
                                    crop_size=(crop_size, crop_size),
                                )
                        except Exception as e:
                            print(f"{impath} is discarded due to exception! {e}")
                            continue
                        
                        
                

                

       