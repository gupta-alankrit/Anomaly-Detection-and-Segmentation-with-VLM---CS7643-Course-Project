#!/usr/bin/env bash
# Train on all 15 MVTec AD categories, test on the 12 VisA categories.
# Every stage continues where it stopped if the script is started again.
set -eo pipefail
cd "$(dirname "$0")"
NAME=mvtec_to_visa

python train_vlm.py  --name $NAME --train mvtec
python run_vlm.py    --name $NAME      # Yes/No results, text check, <SEG> states
python train_mask.py --name $NAME      # mask head, three seeds
python evaluate.py   --name $NAME      # I-AUROC, P-AUPR, P-AUROC, Dice, label balanced accuracy
python evaluate_text.py --name $NAME   # label accuracy / F1 and ROUGE-L of the defect type
