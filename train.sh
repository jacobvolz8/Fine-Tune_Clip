python -m open_clip_train.main \
    --train-data="/home/vikax460/tdde70-project/split_B_train.csv"  \
    --val-data="/home/vikax460/tdde70-project/split_B_validation.csv"  \
    --csv-img-key filepath \
    --csv-caption-key caption \
    --csv-separator="," \
    --warmup 10000 \
    --batch-size=128 \
    --lr=5e-5 \
    --wd=0.2 \
    --epochs=50 \
    --workers=8 \
    --save-frequency 0 \
    --zeroshot-frequency 1 \
    --model ViT-B-32

    # --zeroshot-frequency 1 \
    # --report-to tensorboard \
    # --imagenet-val=/path/to/imagenet/root/val/ \
    # --save-frequency 1 \
    # --logs="/home/vikax460/tdde70-project/logs" \
