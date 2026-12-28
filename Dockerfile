# SDF-Pack (IROS 2023): heuristic bin packing by signed-distance-field minimisation, headless, CPU only.
#
#   docker build -t osrr/kwpoon__sdf-pack:demo .
#   docker run --rm --init osrr/kwpoon__sdf-pack:demo                 # demo: 2 cases, 3 methods, about 17 min
#   docker run --rm --init -v "$PWD/out:/out" -u "$(id -u)" osrr/kwpoon__sdf-pack:demo \
#       python docker/run_cases.py --setting fixed --method sdf --start 0 --end 200 --out /out
#   python docker/analyse.py out                                      # tables with standard errors
#
# The repository lacks geo_model_v10.py, the ravens package and the packing sequences. The first two are fetched
# at build time from the authors' follow-up repository PPN-Pack (pinned); its test sequences stand in for the
# unpublished ones. Neither repository has a licence: do not redistribute the built image.
FROM python:3.7-slim-bookworm

ARG PPN_COMMIT=e482cb1560d9a799da5ff757c7ee93d26698f227
ARG DATA_ID=1i2iPqhWSmGWMJC3wa9Y_fVD3HyuklFAO
ARG DATA_SHA256=78facf433e5592c0d5e94c4c8182dc21ba285e67d528dcd72bda98caa260df6f

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl gcc g++ git libgl1 libglib2.0-0 libglu1-mesa unzip \
 && rm -rf /var/lib/apt/lists/*

# Versions of environment.yml; CPU build of the same PyTorch release.
RUN pip install --no-cache-dir numpy==1.21.6 \
 && pip install --no-cache-dir torch==1.7.1+cpu -f https://download.pytorch.org/whl/torch_stable.html \
 && pip install --no-cache-dir scipy==1.4.1 pybullet==3.2.5 trimesh==3.18.2 networkx==2.6.3 matplotlib==3.5.3 \
      pillow==9.4.0 pyglet==1.5.0 opencv-python-headless==4.7.0.68 transformations==2021.6.6 meshcat==0.3.2

RUN git init -q /opt/ppn && cd /opt/ppn \
 && git fetch -q --depth 1 https://github.com/kwpoon/PPN-Pack "$PPN_COMMIT" && git checkout -q FETCH_HEAD

WORKDIR /opt/sdfpack
COPY . .
RUN curl -fsSL -o /tmp/d.zip "https://drive.google.com/uc?export=download&id=${DATA_ID}" \
 && echo "${DATA_SHA256}  /tmp/d.zip" | sha256sum -c - && unzip -q /tmp/d.zip -d dataset && rm /tmp/d.zip \
 && cp -rn /opt/ppn/ravens/. ravens/ && cp /opt/ppn/geo_model.py geo_model_v10.py && cp -r /opt/ppn/box_models . \
 && cp /opt/ppn/sequential_testing_shape_codes_96_type_2000_80_num_rand.npy ppn_sequences.npy \
 && python docker/prepare.py /opt/ppn/ppn_heuristic_packing.py \
 && useradd -m demo && mkdir -p /out && chmod -R a+rwX /opt/sdfpack /out

# geo_model imports pyglet.gl; no window is wanted.
ENV PYGLET_SHADOW_WINDOW=0 OMP_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp PYTHONPATH=/opt/sdfpack PYTHONUNBUFFERED=1
USER demo
CMD ["bash", "docker/run_demo.sh"]
