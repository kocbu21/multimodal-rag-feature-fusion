#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

if [ -z "${PY:-}" ]; then
  if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
  elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
  else PY=python; fi
fi
export HF_HUB_DISABLE_XET=1
DATASETS=${DATASETS:-"flickr1k coco5k"}
ENCODERS=${ENCODERS:-"openai/clip-vit-base-patch32 openai/clip-vit-large-patch14 google/siglip-base-patch16-224 google/siglip2-so400m-patch14-384"}
LIVE_ENC=${LIVE_ENC:-google/siglip2-so400m-patch14-384}
SLEEP=${SLEEP:-0}
COCO_KS=${COCO_KS:-16,32}
COCO_VLM_M=${COCO_VLM_M:-4}
VLM=${VLM:-Qwen/Qwen2.5-VL-7B-Instruct}
EXTRA=${EXTRA:-Salesforce/blip-itm-large-coco}
FT=${FT:-Salesforce/blip-itm-large-flickr}
CFG=${CFG:-}
CAPTION_BATCH=${CAPTION_BATCH:-8}
ITM_BATCH=${ITM_BATCH:-32}
VLM_BATCH=${VLM_BATCH:-16}
LIVE_N=${LIVE_N:-1000}
I2T=${I2T:-1}
mkdir -p logs
LOG=logs/run_v4_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1
step() { echo; echo "== $(date +%T) $*"; }
slug() { echo "${1##*/}" | sed 's/[^a-zA-Z0-9]\+/-/g'; }
ENC_CSV=$(echo $ENCODERS | tr ' ' ',')

step "python: $PY"; $PY -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"
step "unit tests"; $PY tests/test_v2.py

for DS in $DATASETS; do
  for ENC in $ENCODERS; do
    OUT=indexes/${DS}_multi_$(slug "$ENC")
    if [ ! -f "$OUT/store.json" ]; then
      step "build $OUT"
      $PY scripts/build_index.py ${CFG:+--config "$CFG"} --source "$DS" --encoder "$ENC" --text-embedder --out "$OUT" \
          --caption-batch-size "$CAPTION_BATCH"
    fi
  done

  if [ "$DS" = flickr1k ]; then
    COMMON=(--rerank-ks 16,32,64 --native-k 128 --vlm-m 4,8)
  else
    COMMON=(--rerank-ks "$COCO_KS" --native-k 0 --no-region-ablation --vlm-m "$COCO_VLM_M")
  fi
  COMMON+=(${CFG:+--config "$CFG"} --dataset "$DS" --encoders "$ENC_CSV" --sleep "$SLEEP" --itm-batch "$ITM_BATCH"
           --tag _v4 --adaptive --extra-rerankers "$EXTRA" --vlm "$VLM" --vlm-batch "$VLM_BATCH")

  FTARG=()
  if [ "$DS" = flickr1k ] && [ -n "$FT" ]; then FTARG=(--ft-rerankers "$FT"); fi
  step "experiments v4 $DS text -> image (adaptive + static v3 chain, 2-fold CV)"
  $PY scripts/experiments_v2.py "${COMMON[@]}" "${FTARG[@]}"
  if [ "$I2T" = "1" ]; then
    step "experiments v4 $DS image -> text (dual view, adaptive, 2-fold CV)"
    $PY scripts/experiments_v2.py "${COMMON[@]}" --direction i2t
  fi
  $PY scripts/v2_live_config.py --dataset "$DS" --tag _v4

  if [ "$DS" = flickr1k ]; then
    OUT=indexes/${DS}_multi_$(slug "$LIVE_ENC")
    grep -q '"region"' "$OUT/store.json" || { step "add v2 vectors to $OUT"; $PY scripts/build_index.py ${CFG:+--config "$CFG"} --upgrade "$OUT"; }
    step "live eval $OUT (v4: adaptive stage 1 + v3 stage-2 cascade)"
    $PY scripts/eval_online.py --store "$OUT" --config "configs/v4_${DS}_$(slug "$LIVE_ENC").yaml" --n "$LIVE_N" \
        --sleep "$SLEEP" --strategies hybrid,full --rerank-strategy full --suffix _v4
  fi
done

step "figures"; $PY scripts/make_figures.py || true
step "V4-DONE. Results: results/tables/*_v2_v4*.md, results/json/*_v2_v4*.json. Log: $LOG"
