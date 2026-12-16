#!/usr/bin/env bash
set -e

IMAGE_NAME="monster_truck_ros:v1"
CONTAINER_NAME="monster_truck_ros"
DOCKERFILE="monster_truck_jetson.Dockerfile"

FORCE_BUILD=false

# Optional: pass --build to force rebuild.
if [[ "${1:-}" == "--build" ]]; then
  FORCE_BUILD=true
fi

if $FORCE_BUILD || ! docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1; then
  echo "[*] Building image ${IMAGE_NAME}..."
  docker build -t "${IMAGE_NAME}" -f "${DOCKERFILE}" .
else
  echo "[*] Image ${IMAGE_NAME} already exists, skipping build."
fi

# Pass the current desktop/SSH display's authentication to the container.
# Keep this before container removal so missing authentication stops safely.
PLOT_XAUTH="$(mktemp /tmp/monster_truck_xauth.XXXXXX)"
trap 'rm -f "${PLOT_XAUTH}"' EXIT

if [[ -z "${DISPLAY:-}" ]]; then
  echo "[!] DISPLAY is empty! Make sure you connected with 'ssh -Y' and did NOT run this script with 'sudo'."
  exit 1
fi

xauth nlist "${DISPLAY}" | sed 's/^..../ffff/' | xauth -f "${PLOT_XAUTH}" nmerge -
if [[ ! -s "${PLOT_XAUTH}" ]]; then
  echo "[!] No Xauthority entry for ${DISPLAY}."
  exit 1
fi


# Preserve the original launcher's remove-and-recreate behavior.
if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}\$"; then
  echo "[*] Removing existing container ${CONTAINER_NAME}..."
  docker rm -f "${CONTAINER_NAME}"
fi

PROJECT_ROOT="$(cd .. && pwd)"

sudo jetson_clocks

echo "[*] Starting container ${CONTAINER_NAME} from image ${IMAGE_NAME}..."
docker run -it \
  --gpus all \
  --privileged \
  --runtime=nvidia \
  --name "${CONTAINER_NAME}" \
  --network host \
  -v /dev:/dev \
  -v "${PROJECT_ROOT}:/ros_ws" \
  -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
  -v "${PLOT_XAUTH}:/tmp/monster_truck.xauth:ro" \
  -e DISPLAY="${DISPLAY:-}" \
  -e XAUTHORITY=/tmp/monster_truck.xauth \
  -e OMP_WAIT_POLICY=PASSIVE \
  -e NUMBA_NUM_THREADS=4 \
  -w /ros_ws/src \
  "${IMAGE_NAME}" \
  bash