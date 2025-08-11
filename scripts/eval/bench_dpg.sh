CKPT_PATH=simpar_0.5B_rl # DPG-Bench score: 79.6609256969302
SAVE_FOLDER=$CKPT_PATH
CFG_SCALE=6.0

gpu_list="${CUDA_VISIBLE_DEVICES:-0}"
IFS=',' read -ra GPULIST <<< "$gpu_list"

CHUNKS=${#GPULIST[@]}

for IDX in $(seq 0 $((CHUNKS-1))); do
    CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m simpar.eval.model_t2i_sjd \
    --model-path ./checkpoints/${CKPT_PATH} \
    --save_dir "./visualize/${SAVE_FOLDER}_sjd_1gpu" \
    --ann_path "./eval/ELLA/dpg_bench/prompts" \
    --vq-model "cosmos" \
    --vq-model-ckpt "./checkpoints/Cosmos-1.0-Tokenizer-DV8x16x16" \
    --image-size 1024 \
    --batch-size 1 \
    --top_k 64000 \
    --top_p 1.0 \
    --temperature 1.0 \
    --benchmark "dpg" \
    --num-images-per-prompt 4 \
    --num-chunks $CHUNKS \
    --chunk-idx $IDX \
    --cfg-scale $CFG_SCALE &
done
wait

#CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/eval/bench_dpg.sh --reuse_sjd 