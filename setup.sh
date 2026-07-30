pip install -r requirement.txt



# Sam2 install
git clone https://github.com/facebookresearch/sam2.git && cd sam2

pip install -e .

## Sam 2 checkpoint
cd checkpoints && curl -L -O "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt"