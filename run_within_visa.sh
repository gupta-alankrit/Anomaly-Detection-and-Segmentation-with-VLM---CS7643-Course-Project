#!/usr/bin/env bash
# Within VisA: train on 8 categories, test on cashew and pcb1 (capsules and pcb3 were the validation categories).
# Every stage continues where it stopped if the script is started again.
set -eo pipefail
cd "$(dirname "$0")"
NAME=within_visa

python train_vlm.py  --name $NAME --train visa --test visa --test-references 5 \
    --train-categories candle chewinggum fryum macaroni1 macaroni2 pcb2 pcb4 pipe_fryum \
    --test-categories cashew pcb1
python run_vlm.py    --name $NAME      # Yes/No results, text check, <SEG> states
python train_mask.py --name $NAME      # mask head, three seeds
python evaluate.py   --name $NAME      # I-AUROC, P-AUPR, P-AUROC, Dice, label balanced accuracy
python evaluate_text.py --name $NAME   # label accuracy / F1 and ROUGE-L of the defect type
