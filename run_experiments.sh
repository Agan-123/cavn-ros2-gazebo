#!/bin/bash
# CAVN experiments on ROS 2 Jazzy + Gazebo Harmonic + TurtleBot3 Waffle.
#   bash run_experiments.sh smoke   -> 1 trial with the Gazebo window open (check everything works)
#   bash run_experiments.sh full    -> smoke + 4 configurations x N seeds (parallel, headless)
#   bash run_experiments.sh ml      -> CAVN-ML trials (needs results/model/cavn_ml.json)
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
STAGE=${1:-full}; N=${N:-10}; WORKERS=${WORKERS:-3}
set +u
source /opt/ros/jazzy/setup.bash
export TURTLEBOT3_MODEL=waffle
OUT=$HERE/results; mkdir -p $OUT/trials
LOG=$OUT/run_log.txt
echo "=== $(date) stage=$STAGE N=$N WORKERS=$WORKERS" | tee -a $LOG
bash $HERE/scripts/diag.sh > $OUT/diag.txt 2>&1

kill_all_sims() {   # stop every simulation started by this script (including leftovers from earlier runs)
  for sig in INT KILL; do
    pkill -$sig -f "cavn_sim.launch.py" 2>/dev/null; pkill -$sig -f "cavn_controller.py" 2>/dev/null
    pkill -$sig -f "gz sim" 2>/dev/null; pkill -$sig -f "/tmp/cavn_w" 2>/dev/null
    pkill -$sig -f "ros_gz_bridge" 2>/dev/null; pkill -$sig -f "ros_gz_image" 2>/dev/null; pkill -$sig -f "ros_gz_sim" 2>/dev/null
    sleep 3
  done; true
}
echo "stopping any old simulations..."; kill_all_sims
trap 'echo "interrupted - stopping simulations"; kill_all_sims; exit 1' INT TERM
rm -rf /tmp/cavn_w*   # regenerate worlds with the current generator

cleanup_worker() {  # $1 = worker id
  pkill -INT -f "cavn_w$1/world.sdf" 2>/dev/null; sleep 2
  pkill -KILL -f "cavn_w$1/" 2>/dev/null
  pkill -KILL -f "__ns:=/cavnw$1" 2>/dev/null; true
}

run_trial() {  # worker mode seed gui showcase
  local w=$1 mode=$2 seed=$3 gui=$4 show=$5
  local W=/tmp/cavn_w$w TD=$OUT/trials/${mode}_s$(printf %02d $seed)
  rm -rf $TD; mkdir -p $TD
  export ROS_DOMAIN_ID=$((60+w)) GZ_PARTITION=cavn_w$w
  [ -f $W/world.sdf ] || python3 $HERE/scripts/gen_world.py --out $W --observer $show > $W.gen.txt 2>&1
  cp $W/meta.json $TD/ 2>/dev/null
  setsid ros2 launch $HERE/launch/cavn_sim.launch.py wdir:=$W gui:=$gui > $TD/launch.log 2>&1 &
  local LP=$!
  local extra=""; [ "$mode" = "cavn_ml" ] && extra="--model $OUT/model/cavn_ml.json"
  timeout 1600 python3 $HERE/scripts/cavn_controller.py --mode $mode --seed $seed --out $TD \
      --obstacles $W/obstacles.json --save_frames $(( seed < 2 ? 1 : 0 )) --showcase $show --timeout 180 --wall_timeout 1200 $extra > $TD/controller.log 2>&1
  kill -INT -- -$LP 2>/dev/null; sleep 4; kill -KILL -- -$LP 2>/dev/null
  cleanup_worker $w; sleep 2
  local st=$(python3 -c "import json;d=json.load(open('$TD/summary.json'));print(d['status'],'t=%.1f'%d.get('t_end',-1),'contacts=',d.get('contacts'),'min_gap=%.3f'%d.get('min_gap',-1),'img=',d['n_img'],'gt=',d['gt'])" 2>/dev/null || echo "NO SUMMARY")
  echo "[w$w] $mode seed=$seed -> $st" | tee -a $LOG
}

worker_loop() {  # worker id, then list of "mode:seed"
  local w=$1; shift
  for job in "$@"; do run_trial $w ${job%%:*} ${job##*:} false 0; done
}

if [ "$STAGE" = "smoke" ] || [ "$STAGE" = "full" ]; then
  echo "--- smoke/showcase trial (headless; set GUI=true to watch) ---" | tee -a $LOG
  run_trial 0 cavn 0 ${GUI:-false} 1
  rm -rf $OUT/showcase; mkdir -p $OUT/showcase; mv $OUT/trials/cavn_s00 $OUT/showcase/cavn_s00
  python3 - "$OUT/showcase/cavn_s00/summary.json" <<'PY' || { echo "SMOKE TEST FAILED - send results/ folder to Claude" | tee -a $LOG; exit 1; }
import json,sys
d=json.load(open(sys.argv[1]))
ok = d['status'] in ('goal','timeout') and d['n_scan']>0 and d['n_img']>0 and d['n_rows']>50
print('smoke', 'OK' if ok else 'FAILED', d); sys.exit(0 if ok else 1)
PY
fi

if [ "$STAGE" = "full" ] || [ "$STAGE" = "batch" ]; then
  JOBS=()
  for s in $(seq 1 $N); do for m in fixed stopcap cavn explore; do JOBS+=("$m:$s"); done; done
elif [ "$STAGE" = "ml" ]; then
  JOBS=(); for s in $(seq 1 $N); do JOBS+=("cavn_ml:$s"); done
else
  JOBS=()
fi
if [ ${#JOBS[@]} -gt 0 ]; then
  echo "--- ${#JOBS[@]} trials on $WORKERS parallel headless workers ---" | tee -a $LOG
  for w in $(seq 1 $WORKERS); do
    MY=(); i=0
    for j in "${JOBS[@]}"; do [ $((i % WORKERS + 1)) -eq $w ] && MY+=("$j"); i=$((i+1)); done
    worker_loop $w "${MY[@]}" &
    sleep 20
  done
  wait
fi
echo "=== finished $(date)" | tee -a $LOG
echo "ALL DONE. Tell Claude: done"
