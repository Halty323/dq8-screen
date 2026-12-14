#!/bin/bash
cd /home/user/repo/campaigns/dq8-boltz2-congeneric
BOLTZ=/home/user/fe/.venv/bin/boltz
mapfile -t ALL < /tmp/todo.txt
PEND=()
for n in "${ALL[@]}"; do
  [ -f "run19/out/boltz_results_${n}/predictions/${n}/affinity_${n}.json" ] || PEND+=("$n")
done
i=0
while [ $i -lt ${#PEND[@]} ]; do
  batch=("${PEND[@]:$i:3}")
  rm -rf run19/batch && mkdir -p run19/batch
  for n in "${batch[@]}"; do cp "inputs19/${n}.yaml" run19/batch/; done
  echo "=== START ${batch[*]} $(date -u +%H:%M:%S)" >> run19/progress.txt
  $BOLTZ predict run19/batch --out_dir run19/out --accelerator cpu \
     --diffusion_samples 1 --output_format pdb --num_workers 1 > "run19/batch_$i.log" 2>&1
  for n in "${batch[@]}"; do
    if [ -f "run19/out/boltz_results_batch/predictions/${n}/affinity_${n}.json" ]; then
      mkdir -p "run19/out/boltz_results_${n}/predictions/${n}"
      cp run19/out/boltz_results_batch/predictions/${n}/* "run19/out/boltz_results_${n}/predictions/${n}/"
      echo "=== DONE  ${n} $(date -u +%H:%M:%S)" >> run19/progress.txt
    else
      echo "=== FAIL  ${n} $(date -u +%H:%M:%S)" >> run19/progress.txt
    fi
  done
  rm -rf run19/out/boltz_results_batch
  i=$((i+3))
done
echo "=== ALL FINISHED $(date -u +%H:%M:%S)" >> run19/progress.txt
